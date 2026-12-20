"""125 --param lora: LoRA steering restricted to components.

For each component c, add a change Delta y = m * s_y * B A (x / s_x) from the input x (per token) to the output y at the
injection site (r = rank, B initialized to 0).

    input (--lora-input)   head (joint-attention img / txt paths, attn2)                    MLP
    residual               normalized residual of each key token -> that key's V_h (64)     ff input -> fc1 output (before GELU)
    inner                  that key's V_h -> V_h                                            MLP hidden (fc2 input) -> ff output

- Head changes are mixed by head h's attention for image queries only (Delta z_h,i = sum_{j in path keys} a^h_ij
  Delta V_h,j; W_O^(h) Delta z_h is added to the image-side attention output, before the gate). Attention weights are
  recomputed from the original q, k (including the qk RMSNorm). Text-token outputs are unchanged.
- Conditional CFG branch only (same convention as `ComponentSteerer`: if the batch is twice the rows, the second half
  is conditional).
- Scale: s_y = per-dimension std of the output at the injection site, s_x = per-dimension RMS of the input (training
  texts, step 6, conditional branch; `lora_stats`). The bound is E||B A x_hat||^2 <= 1 over tokens (RMS norm of
  Delta y <= s_y; same unit as ||delta_c|| <= s_c for delta).
"""
from __future__ import annotations

import math
import zlib
from functools import partial

import torch
import torch.nn.functional as F

from ...minimal_pairs.swap import parse_component

INPUTS = ("residual", "inner")


def _cond_offset(n: int, r: int) -> int:
    """Batch n, rows r -> start of the conditional branch (second half with CFG)."""
    if n == 2 * r:
        return r
    if n == r:
        return 0
    raise ValueError(f"batch {n} does not match the number of rows {r} (or twice that with CFG)")


def _head_linear(lin, x: torch.Tensor, head: int, dh: int) -> torch.Tensor:
    """Only the dh dimensions of head from a Linear output ([..., dh])."""
    sl = slice(head * dh, (head + 1) * dh)
    return F.linear(x, lin.weight[sl], None if lin.bias is None else lin.bias[sl])


def site_of(transformer, name: str, inp: str) -> dict:
    """Component -> injection site {"block", "kind", "head", "path", "module" (name of the module to hook), "linear"
    (Linear used for statistics), "d_in", "d_out", "dh"}."""
    if inp not in INPUTS:
        raise ValueError(f"--lora-input must be one of {INPUTS}: {inp!r}")
    block, kind, head = parse_component(name)
    blk = transformer.transformer_blocks[block]
    if kind == "mlp":
        fc1, fc2 = blk.ff.net[0].proj, blk.ff.net[2]
        lin = fc1 if inp == "residual" else fc2
        return {"block": block, "kind": kind, "head": None, "path": None, "module": "fc1" if inp == "residual" else "fc2",
                "linear": lin, "d_in": lin.in_features, "d_out": lin.out_features, "dh": None}
    if kind not in ("attn.img", "attn.txt", "attn2"):
        raise ValueError(f"component cannot be steered: {name}")
    attn = blk.attn2 if kind == "attn2" else blk.attn
    if attn is None:
        raise ValueError(f"block {block} has no {kind}")
    lin = attn.add_v_proj if kind == "attn.txt" else attn.to_v
    dh = lin.out_features // attn.heads
    return {"block": block, "kind": kind, "head": int(head), "path": "txt" if kind == "attn.txt" else "img",
            "module": "attn2" if kind == "attn2" else "attn", "linear": lin,
            "d_in": dh if inp == "inner" else lin.in_features, "d_out": dh, "dh": dh}


class ComponentLora:
    """Per-component (A, B), s_x and s_y (and M_hat for the training projection). Same interface as `ComponentDelta`
    (parameters, steerer, project, norm, state, load)."""

    def __init__(self, transformer, comps: list[str], stats: dict[str, dict], inp: str, rank: int, device,
                 seed_key: str = "") -> None:
        self.comps = list(comps)
        self.inp = inp
        self.rank = int(rank)
        self.sites = {c: site_of(transformer, c, inp) for c in self.comps}
        self.s_x = {c: float(stats[c]["s_x"]) for c in self.comps}
        self.s_y = {c: float(stats[c]["s_y"]) for c in self.comps}
        self.m_hat = {c: stats[c]["M"].to(device=device, dtype=torch.float32) for c in self.comps if stats[c].get("M") is not None}
        self.A, self.B = {}, {}
        for c in self.comps:
            st = self.sites[c]
            g = torch.Generator().manual_seed(zlib.crc32(f"{seed_key}/{c}".encode("utf-8")))
            a = torch.randn(self.rank, st["d_in"], generator=g) / math.sqrt(st["d_in"])
            self.A[c] = a.to(device).requires_grad_(True)
            self.B[c] = torch.zeros(st["d_out"], self.rank, device=device, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        return [p for c in self.comps for p in (self.A[c], self.B[c])]

    def delta(self, c: str, x: torch.Tensor) -> torch.Tensor:
        """Input x [..., d_in] -> Delta y [..., d_out] (multiplier 1, fp32)."""
        a, b = self.A[c], self.B[c]
        return (x.to(a.dtype) / self.s_x[c]) @ a.t() @ b.t() * self.s_y[c]

    def steerer(self, transformer, mult: float = 1.0) -> "LoraSteerer":
        return LoraSteerer(transformer, [(self, float(mult))])

    @torch.no_grad()
    def sq_ratio(self, c: str) -> float:
        """E||B A x_hat||^2 (over step-6 tokens of the training texts; bound 1)."""
        ab = self.B[c] @ self.A[c]
        return float(torch.trace(ab @ self.m_hat[c] @ ab.t()))

    @torch.no_grad()
    def project(self, rho: float = 1.0) -> None:
        for c in self.comps:
            q = self.sq_ratio(c)
            if q > rho ** 2:
                self.B[c].mul_(rho / math.sqrt(q))

    def norm(self) -> float:
        return math.sqrt(sum(self.sq_ratio(c) for c in self.comps))

    def state(self) -> dict:
        return {"param": "lora", "comps": self.comps, "input": self.inp, "rank": self.rank, "s_x": self.s_x, "s_y": self.s_y,
                "A": {c: self.A[c].detach().cpu() for c in self.comps}, "B": {c: self.B[c].detach().cpu() for c in self.comps},
                "sq_ratio": {c: self.sq_ratio(c) for c in self.comps} if self.m_hat else {}}

    def load(self, state: dict) -> None:
        if state.get("input") != self.inp or int(state.get("rank", -1)) != self.rank:
            raise ValueError(f"saved LoRA settings ({state.get('input')}, rank {state.get('rank')}) do not match")
        with torch.no_grad():
            for c in self.comps:
                self.A[c].copy_(state["A"][c].to(self.A[c].device))
                self.B[c].copy_(state["B"][c].to(self.B[c].device))

    @classmethod
    def from_state(cls, transformer, state: dict, device) -> "ComponentLora":
        stats = {c: {"s_x": state["s_x"][c], "s_y": state["s_y"][c]} for c in state["comps"]}
        obj = cls(transformer, state["comps"], stats, state["input"], state["rank"], device)
        obj.load(state)
        return obj


class LoraSteerer:
    """Adds per-row (ComponentLora, multiplier) (None = no change) via Linear forward hooks for MLP and attention forward
    hooks for heads. Remove with `close()`."""

    def __init__(self, transformer, rows: list[tuple[ComponentLora, float] | None]) -> None:
        self.rows = len(rows)
        self.calls = 0
        self._handles = []
        groups: dict[tuple[int, str], list[tuple[ComponentLora, str, torch.Tensor]]] = {}
        objs: list[ComponentLora] = []
        for row in rows:
            if row is not None and all(row[0] is not o for o in objs):
                objs.append(row[0])
        for obj in objs:
            mv = torch.tensor([float(r[1]) if r is not None and r[0] is obj else 0.0 for r in rows])
            for c in obj.comps:
                st = obj.sites[c]
                groups.setdefault((st["block"], st["module"]), []).append((obj, c, mv))
        for (block, mod), items in sorted(groups.items()):
            blk = transformer.transformer_blocks[block]
            if mod in ("fc1", "fc2"):
                m = blk.ff.net[0].proj if mod == "fc1" else blk.ff.net[2]
                self._handles.append(m.register_forward_hook(partial(self._linear_hook, items)))
            else:
                m = blk.attn2 if mod == "attn2" else blk.attn
                self._handles.append(m.register_forward_hook(partial(self._attn_hook, items, mod == "attn"), with_kwargs=True))

    def _linear_hook(self, items, module, args, output):
        x = args[0]
        off = _cond_offset(x.shape[0], self.rows)
        out = output
        for obj, c, mv in items:
            idx = torch.nonzero(mv, as_tuple=True)[0]
            if not len(idx):
                continue
            d = obj.delta(c, x[off + idx.to(x.device)]) * mv[idx].to(x.device)[:, None, None]
            out = out.index_add(0, (off + idx).to(x.device), d.to(out.dtype))
        self.calls += 1
        return out

    def _attn_hook(self, items, joint: bool, module, args, kwargs, output):
        x = kwargs.get("hidden_states", args[0] if args else None)
        ctx = kwargs.get("encoder_hidden_states") if joint else None
        img = output[0] if joint else output
        off = _cond_offset(x.shape[0], self.rows)
        w_o = module.to_out[0].weight
        for obj, c, mv in items:
            idx = torch.nonzero(mv, as_tuple=True)[0]
            if not len(idx):
                continue
            st = obj.sites[c]
            h, dh, path = st["head"], st["dh"], st["path"]
            rows = (off + idx).to(x.device)
            xr = x[rows]
            q = _head_linear(module.to_q, xr, h, dh)
            k = _head_linear(module.to_k, xr, h, dh)
            if module.norm_q is not None:
                q = module.norm_q(q)
            if module.norm_k is not None:
                k = module.norm_k(k)
            src = xr
            if joint:
                cr = ctx[rows]
                kc = _head_linear(module.add_k_proj, cr, h, dh)
                if module.norm_added_k is not None:
                    kc = module.norm_added_k(kc)
                k = torch.cat([k, kc], dim=1)
                if path == "txt":
                    src = cr
            if obj.inp == "inner":
                src = _head_linear(st["linear"], src, h, dh)
            dv = obj.delta(c, src)                                       # [R', N_path, dh]
            if joint:
                pad = torch.zeros(dv.shape[0], k.shape[1] - dv.shape[1], dh, device=dv.device, dtype=dv.dtype)
                dv = torch.cat([dv, pad] if path == "img" else [pad, dv], dim=1)
            dz = F.scaled_dot_product_attention(q.float()[:, None], k.float()[:, None], dv[:, None])[:, 0]
            d = dz @ w_o[:, h * dh:(h + 1) * dh].float().t() * mv[idx].to(x.device)[:, None, None]
            img = img.index_add(0, rows, d.to(img.dtype))
        self.calls += 1
        return (img, *output[1:]) if joint else img

    def close(self) -> None:
        for hd in self._handles:
            hd.remove()
        self._handles = []


class LoraStatCollector:
    """At step `step` on the conditional branch, accumulate per component the second moment of the LoRA input
    (M = sum x x^T) and the first / second moments of the output at the injection site (sum y, sum ||y||^2). Also serves
    as the `denoise` controller; set the number of rows `rows` before generating."""

    def __init__(self, transformer, comps: list[str], inp: str, step: int) -> None:
        self.step = int(step)
        self.cur: int | None = None
        self.rows = 0
        self.sites = {c: site_of(transformer, c, inp) for c in comps}
        self.inp = inp
        self.m: dict[str, torch.Tensor] = {}
        self.sy: dict[str, torch.Tensor] = {}
        self.syy: dict[str, float] = {}
        self.n: dict[str, int] = {}
        self._handles = []
        by_lin: dict[int, tuple[object, list[str]]] = {}
        for c, st in self.sites.items():
            by_lin.setdefault(id(st["linear"]), (st["linear"], []))[1].append(c)
        for lin, cs in by_lin.values():
            self._handles.append(lin.register_forward_hook(partial(self._hook, cs)))

    def before_step(self, step: int | None) -> None:
        self.cur = step

    @torch.no_grad()
    def _hook(self, comps, module, args, output):
        if self.cur != self.step:
            return None
        off = _cond_offset(args[0].shape[0], self.rows)
        x = args[0][off:].float().reshape(-1, args[0].shape[-1])
        y_all = output[off:].float().reshape(-1, output.shape[-1])
        shared = None
        for c in comps:
            st = self.sites[c]
            y = y_all if st["head"] is None else y_all[:, st["head"] * st["dh"]:(st["head"] + 1) * st["dh"]]
            if self.inp == "inner" and st["head"] is not None:
                xin = y
            else:
                xin = x
            if xin is x:
                shared = x.t() @ x if shared is None else shared
                mm = shared
            else:
                mm = xin.t() @ xin
            self.m[c] = mm.clone() if c not in self.m else self.m[c] + mm
            self.sy[c] = y.sum(0) if c not in self.sy else self.sy[c] + y.sum(0)
            self.syy[c] = self.syy.get(c, 0.0) + float((y * y).sum())
            self.n[c] = self.n.get(c, 0) + y.shape[0]
        return None

    def result(self) -> dict[str, dict]:
        """Component -> {"s_x", "s_y", "M" (M_hat = E[x_hat x_hat^T], x_hat = x / s_x)}."""
        out = {}
        for c, st in self.sites.items():
            if c not in self.n:
                raise RuntimeError(f"{c}: no statistics collected at step {self.step}")
            n = self.n[c]
            m = self.m[c] / n
            s_x = math.sqrt(float(torch.trace(m)) / m.shape[0])
            mu = self.sy[c] / n
            var = (self.syy[c] / n - float(mu @ mu)) / mu.shape[0]
            out[c] = {"s_x": s_x, "s_y": math.sqrt(max(var, 0.0)), "M": m / (s_x * s_x)}
        return out

    def close(self) -> None:
        for hd in self._handles:
            hd.remove()
        self._handles = []


@torch.no_grad()
def lora_stats(backend, items: list[dict], comps: list[str], inp: str, step: int, batch: int = 8) -> dict[str, dict]:
    """items are {text, seed}. Run the training texts from step 0 to `step` (with CFG, `denoise`) and collect statistics at step `step`."""
    from ..forward import denoise

    tr = backend.transformer
    dt = tr.dtype
    coll = LoraStatCollector(tr, comps, inp, step)
    try:
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            coll.rows = len(chunk)
            emb = tuple(t.to(dt) for t in backend.embeds_for([x["text"] for x in chunk]))
            x0 = torch.cat([backend.initial([int(x["seed"])]) for x in chunk]).to(dt)
            denoise(backend.pipe, x0, backend.sigmas, emb, backend.guidance_scale, 0, step + 1, controller=coll)
    finally:
        coll.close()
    return coll.result()


__all__ = ["INPUTS", "ComponentLora", "LoraStatCollector", "LoraSteerer", "lora_stats", "site_of"]
