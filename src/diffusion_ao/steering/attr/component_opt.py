"""125: optimize steering directions on components with the AO loss.

- Per direction (attribute, v_a -> v_b), pairs are made by an LLM: a text whose attribute phrase is v_a and the same
  text with only that phrase changed to v_b (`pair_requests`, `parse_pairs`).
- Add delta_c = s_c * u_c to the output of component c (head: z before the out-proj; MLP: the ff output)
  (`ComponentDelta`). s_c is the per-dimension std over tokens of the output on the conditional branch at step 6 of
  the training texts (sqrt(tr Cov / d), `component_scales`; same magnitude as the sigma of `component`, the std of the
  projection onto the direction), and u_c is projected to ||u_c|| <= 1. Injection is `component.ComponentSteerer`
  (head: W_O[:, head columns] delta_c added to the image-side attention output; MLP: delta_c added to the ff output).
- Training (`train_component_delta`): precomputed x_6 (no delta) -> step-6 forward (with delta, up to block
  read_layer) -> AO softplus(l(v_a) - l(v_b)) + a retention term (NLL of the AO answers without delta).
"""
from __future__ import annotations

import logging
import math
import random
import re
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from ...block_roles.components import _out_weight
from ...minimal_pairs.swap import parse_component
from .component import ComponentSteerer, DirectionCollector

logger = logging.getLogger(__name__)

#: directions (attribute -> list of (v_a, v_b)); 4 attributes x 2 directions
DIRECTIONS: dict[str, list[tuple[str, str]]] = {
    "door_color": [("blue door", "red door"), ("red door", "blue door")],
    "wetness": [("dry", "wet"), ("wet", "dry")],
    "saturation": [("vivid, saturated colors", "grayscale"), ("grayscale", "vivid, saturated colors")],
    "render_style": [("photograph", "oil painting"), ("oil painting", "photograph")],
}
#: per value: the word(s) that must appear in the phrase (lowercase) and an example phrase shown to the LLM
VALUE_WORDS: dict[tuple[str, str], tuple[str, str]] = {
    ("door_color", "blue door"): ("blue door", "a cottage with a blue door"),
    ("door_color", "red door"): ("red door", "a cottage with a red door"),
    ("wetness", "wet"): ("wet", "a soaking wet dog"),
    ("wetness", "dry"): ("dry", "a dry dog"),
    ("saturation", "vivid, saturated colors"): ("vivid", "in vivid, saturated colors"),
    ("saturation", "grayscale"): ("grayscale", "in grayscale"),
    ("render_style", "photograph"): ("photograph", "a photograph of"),
    ("render_style", "oil painting"): ("oil painting", "an oil painting of"),
}
#: themes for text diversity (one per request)
THEMES = ("everyday indoor scenes", "city streets and buildings", "nature and landscapes", "animals", "people and portraits",
          "vehicles and machines", "food and kitchens", "fantasy and fairy tales", "historical scenes", "sports and leisure",
          "sea and coast", "farms and villages", "science fiction", "workshops and tools", "gardens and parks", "night scenes")
PAIR_SCHEMA = {"type": "object",
               "properties": {"pairs": {"type": "array", "items": {
                   "type": "object", "properties": {"prompt": {"type": "string"}, "phrase_a": {"type": "string"},
                                                    "phrase_b": {"type": "string"}},
                   "required": ["prompt", "phrase_a", "phrase_b"]}}},
               "required": ["pairs"]}


def slug(value: str) -> str:
    return re.sub(r"[^a-z]+", "", value.lower().split(",")[0])[:12]


def direction_key(attr: str, va: str, vb: str) -> str:
    """Direction name (e.g. door_color:blue2red)."""
    return f"{attr}:{slug(va.replace(' door', ''))}2{slug(vb.replace(' door', ''))}"


def all_directions(attrs: list[str] | None = None) -> list[tuple[str, str, str]]:
    return [(a, va, vb) for a, ds in DIRECTIONS.items() if attrs is None or a in attrs for va, vb in ds]


def pair_requests(attr: str, description: str, va: str, vb: str, n_requests: int, per_request: int,
                  offset: int = 0) -> list[dict]:
    """Requests for pairs of one direction (format for `generate_many`). Each request varies the theme and the batch
    number (to avoid cache collisions)."""
    wa, ex_a = VALUE_WORDS[(attr, va)]
    wb, ex_b = VALUE_WORDS[(attr, vb)]
    system = ("You write prompts for a text-to-image model. Each prompt is one sentence of 12 to 40 words describing a "
              "concrete, visually rich scene. Vary subjects, settings, lighting and composition across prompts.")
    out = []
    for i in range(offset, offset + n_requests):
        theme = THEMES[i % len(THEMES)]
        user = (f"Write {per_request} different prompts on the theme \"{theme}\" (batch {i + 1}). In each prompt, {description} "
                f"must be \"{va}\", expressed by a short phrase that contains the exact words \"{wa}\" (for example \"{ex_a}\"). "
                f"Also give the replacement phrase that makes it \"{vb}\" instead and contains the exact words \"{wb}\" "
                f"(for example \"{ex_b}\"), changing nothing else. Return JSON {{\"pairs\": [{{\"prompt\", \"phrase_a\", "
                f"\"phrase_b\"}}]}} where phrase_a appears exactly once in prompt, and replacing phrase_a with phrase_b must "
                f"give a fluent prompt. Do not mention {wb} anywhere else in the prompt. The scene must make {description} "
                f"clearly visible and prominent in the image.")
        out.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "schema": PAIR_SCHEMA})
    return out


def check_pair(attr: str, va: str, vb: str, prompt: str, phrase_a: str, phrase_b: str) -> str | None:
    """Check a pair. Returns None if it passes, otherwise the rejection reason."""
    wa, wb = VALUE_WORDS[(attr, va)][0], VALUE_WORDS[(attr, vb)][0]
    p, a, b = prompt.strip(), phrase_a.strip(), phrase_b.strip()
    if not p or not a or not b or a == b:
        return "empty"
    if p.count(a) != 1:
        return "phrase_a_count"
    if wa not in a.lower() or wb not in b.lower():
        return "value_word"
    text_b = p.replace(a, b, 1)
    if wb in p.lower().replace(a.lower(), "") or wa in text_b.lower().replace(b.lower(), ""):
        return "value_elsewhere"
    n = len(p.split())
    if not 8 <= n <= 60:
        return "length"
    return None


def parse_pairs(attr: str, va: str, vb: str, responses, tier: str, group: str, question_id: str,
                start_rank: int = 0, seen: set[str] | None = None) -> tuple[list[dict], dict[str, int]]:
    """Responses -> pair rows (pairs.jsonl format; rank starts at start_rank) and counts of rejection reasons."""
    from ...t3.label import coerce_parsed

    seen = set() if seen is None else seen
    out, reasons = [], {}
    key = direction_key(attr, va, vb)
    for resp in responses:
        resp = coerce_parsed(resp)
        items = (resp.parsed or {}).get("pairs", []) if resp is not None and isinstance(resp.parsed, dict) else []
        for it in items:
            if not isinstance(it, dict):
                continue
            p, a, b = str(it.get("prompt", "")), str(it.get("phrase_a", "")), str(it.get("phrase_b", ""))
            why = check_pair(attr, va, vb, p, a, b)
            if why is None and p.strip().lower() in seen:
                why = "duplicate"
            if why:
                reasons[why] = reasons.get(why, 0) + 1
                continue
            seen.add(p.strip().lower())
            rank = start_rank + len(out)
            pid = f"{attr}-{key.split(':')[1]}-{rank:04d}"
            text_a = p.strip()
            out.append({"pair_id": pid, "attribute": attr, "tier": tier, "group": group, "method": "direction",
                        "rank": rank, "seed": zlib.crc32(pid.encode("utf-8")) & 0x7FFFFFFF, "text_a": text_a,
                        "text_b": text_a.replace(a.strip(), b.strip(), 1), "value_a": va, "value_b": vb,
                        "phrase_a": a.strip(), "phrase_b": b.strip(), "question_id": question_id, "direction": key})
    return out, reasons


# ---- delta added to component outputs ---------------------------------------------------------


def _site(transformer, name: str):
    """Component -> ((block, module), output dim, write map [D, d] or None (identity for MLP))."""
    block, kind, head = parse_component(name)
    blk = transformer.transformer_blocks[block]
    if kind == "mlp":
        return (block, "ff"), blk.attn.to_out[0].out_features, None   # ff output has the residual dimension
    if kind not in ("attn.img", "attn.txt", "attn2"):
        raise ValueError(f"component cannot be steered: {name}")
    attn = blk.attn2 if kind == "attn2" else blk.attn
    w, _ = _out_weight(attn)
    dh = w.shape[1] // attn.heads
    return (block, "attn2" if kind == "attn2" else "attn"), dh, w[:, head * dh:(head + 1) * dh]


class ComponentDelta:
    """Builds deltas {(block, module): [1, D]} for `ComponentSteerer` from per-component u_c (||u_c|| <= 1) and s_c."""

    def __init__(self, transformer, comps: list[str], scales: dict[str, float], device) -> None:
        self.comps = list(comps)
        self.scales = {c: float(scales[c]) for c in self.comps}
        self.sites, self.maps, self.u = {}, {}, {}
        for c in self.comps:
            key, dim, m = _site(transformer, c)
            self.sites[c] = key
            self.maps[c] = None if m is None else m.to(device=device, dtype=torch.float32)
            self.u[c] = torch.zeros(dim, device=device, dtype=torch.float32, requires_grad=True)

    def parameters(self) -> list[torch.Tensor]:
        return [self.u[c] for c in self.comps]

    def steerer(self, transformer, mult: float = 1.0) -> ComponentSteerer:
        return ComponentSteerer(transformer, self.deltas(mult))

    def norm(self) -> float:
        return float(torch.sqrt(sum((u.detach() ** 2).sum() for u in self.u.values())))

    def deltas(self, mult: float = 1.0) -> dict[tuple[int, str], torch.Tensor]:
        acc: dict[tuple[int, str], torch.Tensor] = {}
        for c in self.comps:
            v = self.u[c] * (self.scales[c] * float(mult))
            d = v if self.maps[c] is None else self.maps[c] @ v
            acc[self.sites[c]] = d if self.sites[c] not in acc else acc[self.sites[c]] + d
        return {k: v.reshape(1, -1) for k, v in acc.items()}

    @torch.no_grad()
    def project(self, rho: float = 1.0) -> None:
        for u in self.u.values():
            n = float(u.norm())
            if n > rho:
                u.mul_(rho / n)

    def state(self) -> dict:
        return {"comps": self.comps, "scales": self.scales, "u": {c: self.u[c].detach().cpu() for c in self.comps}}

    def load(self, state: dict) -> None:
        with torch.no_grad():
            for c in self.comps:
                self.u[c].copy_(state["u"][c].to(self.u[c].device))


def row_deltas_from(deltas_rows: list[dict[tuple[int, str], torch.Tensor] | None]) -> dict[tuple[int, str], torch.Tensor]:
    """Per-row deltas (None = no change) -> {(block, module): [R, D]} (missing rows are 0; no gradient)."""
    keys = sorted({k for d in deltas_rows if d for k in d})
    out = {}
    for k in keys:
        dim = next(d[k].shape[-1] for d in deltas_rows if d and k in d)
        t = torch.zeros(len(deltas_rows), dim)
        for r, d in enumerate(deltas_rows):
            if d and k in d:
                t[r] = d[k].detach().float().reshape(-1).cpu()
        out[k] = t
    return out


@torch.no_grad()
def component_scales(backend, items: list[dict], comps: list[str], step: int, batch: int = 8) -> dict[str, float]:
    """s_c = per-dimension std over tokens of the component output on the conditional branch at step `step`
    (sqrt(tr Cov / d)). items are {text, seed}. Using sqrt(tr Cov) would make delta sqrt(d) times larger than the
    projection sigma and break images even at x1 when added at every step."""
    from ...minimal_pairs.data_mean import needed_parts
    from ..forward import denoise

    tr = backend.transformer
    dt = tr.dtype
    coll = DirectionCollector(tr, needed_parts([comps]), step)
    try:
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            coll.signs = torch.ones(len(chunk))
            emb = tuple(t.to(dt) for t in backend.embeds_for([x["text"] for x in chunk]))
            x0 = torch.cat([backend.initial([int(x["seed"])]) for x in chunk]).to(dt)
            denoise(backend.pipe, x0, backend.sigmas, emb, backend.guidance_scale, 0, step + 1, controller=coll)
    finally:
        coll.close()
    out = {}
    for c in comps:
        n = coll.n[c]
        mu = coll.s1[c] / n
        var = float(torch.trace(coll.s2[c] / n) - mu @ mu) / mu.shape[0]
        out[c] = math.sqrt(max(var, 0.0))
    return out


def train_component_delta(backend, reader, delta: ComponentDelta, items: list[dict], question: str, pos: str, neg: str,
                          keep_questions: list[str], *, step: int, read_layer: int, steps: int, lr: float,
                          micro_batch: int = 2, keep_weight: float = 1.0, keep_per_step: int = 2, warmup_ratio: float = 0.1,
                          seed_key: str = "", log_every: int = 25, tag: str = "") -> tuple[list[dict], dict]:
    """Training loop. items are {text, seed, x_t (x_step without delta), emb, keep_answers, keep_lp} (`prepare_items`).
    delta is a `ComponentDelta` or `component_lora.ComponentLora` (anything with parameters, steerer, project, norm)."""
    from ..forward import read_activations

    params = delta.parameters()
    opt = torch.optim.Adam(params, lr=lr)
    warm = max(1, int(steps * warmup_ratio))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    rng = random.Random(f"comp-opt/{seed_key}")
    sigma = backend.sigmas[step]
    rows, t0 = [], time.time()
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = [items[rng.randrange(len(items))] for _ in range(micro_batch)]
        stats = {"loss": 0.0, "p": 0.0, "keep_drop": 0.0}
        for x in batch:
            qi = sorted(rng.sample(range(len(keep_questions)), min(keep_per_step, len(keep_questions)))) if keep_questions else []
            # gradient checkpointing reruns the forward in backward, so keep the hooks until backward finishes
            steer = delta.steerer(backend.transformer)
            try:
                acts = read_activations(backend.pipe, x["x_t"], sigma, x["emb"], [read_layer], mode="lora",
                                        use_checkpoint=True)[read_layer]["img"]
                lp = reader.logprob(acts.expand(2, -1, -1), [read_layer] * 2, [question] * 2, [pos, neg])
                diff = lp[0] - lp[1]
                loss = F.softplus(-diff)
                if qi and keep_weight > 0:
                    klp = reader.logprob(acts.expand(len(qi), -1, -1), [read_layer] * len(qi),
                                         [keep_questions[j] for j in qi], [x["keep_answers"][j] for j in qi])
                    loss = loss - keep_weight * klp.mean()
                    stats["keep_drop"] += float(sum(x["keep_lp"][j] for j in qi) / len(qi) - klp.detach().mean()) / micro_batch
                (loss / micro_batch).backward()
            finally:
                steer.close()
            stats["loss"] += float(F.softplus(-diff).detach()) / micro_batch
            stats["p"] += float(torch.sigmoid(diff.detach())) / micro_batch
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in params):
            raise FloatingPointError(f"step {it + 1}: gradient of u is missing or non-finite")
        gnorm = float(torch.sqrt(sum((p.grad ** 2).sum() for p in params)))
        opt.step()
        sched.step()
        delta.project(1.0)
        unorm = delta.norm()
        rows.append({"step": it + 1, "loss": round(stats["loss"], 5), "p_target": round(stats["p"], 5),
                     "keep_drop": round(stats["keep_drop"], 5), "u_norm": round(unorm, 5), "grad_norm": round(gnorm, 6),
                     "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)})
        if (it + 1) % log_every == 0 or it + 1 == steps:
            r = rows[-1]
            logger.info("[125 opt %s] step %d/%d loss %.4f p %.3f keep_drop %.4f |u| %.3f (%.0f s)", tag, it + 1, steps,
                        r["loss"], r["p_target"], r["keep_drop"], r["u_norm"], r["seconds"])
    k = max(1, len(rows) // 10)
    mean = lambda rs, key: round(float(np.mean([r[key] for r in rs])), 4)
    info = {"steps": steps, "loss_first": mean(rows[:k], "loss"), "loss_last": mean(rows[-k:], "loss"),
            "p_first": mean(rows[:k], "p_target"), "p_last": mean(rows[-k:], "p_target"),
            "keep_drop_last": mean(rows[-k:], "keep_drop"), "u_norm": rows[-1]["u_norm"],
            "seconds": round(time.time() - t0, 1)}
    return rows, info


def choose_mult(dev: list[dict]) -> float:
    """dev rows (mult, success) -> multiplier with the highest success rate (ties: smaller multiplier)."""
    by: dict[float, list[float]] = {}
    for r in dev:
        by.setdefault(float(r["mult"]), []).append(float(r["success"]))
    return min(by, key=lambda m: (-np.mean(by[m]), m))


__all__ = ["DIRECTIONS", "VALUE_WORDS", "ComponentDelta", "all_directions", "check_pair", "choose_mult",
           "component_scales", "direction_key", "pair_requests", "parse_pairs", "row_deltas_from",
           "train_component_delta"]
