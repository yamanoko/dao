"""DiffusionOracle: Llama-3.1-8B-Instruct + LoRA + adapter + AO-style injection.

- The adapter (activation -> decoder hidden dim) is selected by `training.adapter.type`
  (`model/adapter.py`). With `param_budget`, `build()` solves for the hidden width h or LoRA r
  so that the total trainable parameters (adapter + LoRA) match across types.

- The prompt contains K placeholder tokens " ?", preceded by one line giving block, timestep and
  stream (corresponds to the AO implementation's "Layer: {N}\n" + placeholders + " \n" + question).
  `PromptStyle` (config `training.prompt_style`) toggles the system prompt and the header
  independently. With both off, the input is just "activations + question" like plain VQA; the
  extent of the activations is marked by the newline before the question.
- Injection is enabled during forward and **not cleared afterwards** (gradient checkpointing
  needs the same injection on recomputation; the next forward's set() overwrites it).
  Call clear_injection() explicitly for a no-activation control in evaluation.
- If `training.token_mask` is enabled, some adapter output tokens are replaced by a learnable
  vector right before injection (`model/token_mask.py`; training only, applied diagnostically
  in eval via `set_eval_mask`).
- **Two-image input (multi activation)**: if an example has `n_images: 2` and `acts` holds the full
  grids of A and B stacked vertically ([2N, d_act]), the collator puts two slots "Image A:" /
  "Image B:" (M tokens each) in one input sequence, and `_vectors` runs both grids through the
  **same adapter** and fills the slots. Examples without `n_images` use a single slot.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .adapter import (
    AdapterSpec,
    BaseAdapter,
    adapter_param_count,
    build_adapter,
)
from .budget import (
    CapacityReport,
    check_residual,
    lora_param_count,
    lora_params_per_r,
    plan_capacity,
    solve_hidden,
    solve_lora_r,
)
from .injection import Injector, norm_matched, resolve_decoder_layer
from .token_mask import TokenMasker
from ..io_retry import retry_mkdir, retry_write

#: modes injected via a decoder-layer hook (Injector)
HOOK_INJECTION_MODES = ("add_norm_matched", "replace")
#: mode that replaces placeholders at the input embedding layer (norm_matched "replace" on embeddings)
EMBED_INJECTION_MODE = "embed_replace"

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an interpreter of diffusion model activations. Activation vectors from a "
    "text-to-image diffusion model are injected at the placeholder positions. Use them to "
    "answer the question concisely."
)

# Temporary marker for an activation slot, expanded to placeholder IDs after applying the chat template.
# Building token IDs directly, instead of writing placeholders as text and counting them, avoids
# tokenizer-induced losses such as (1) the chat template stripping leading whitespace so " ?"
# becomes "?", and (2) merging with adjacent characters into one token.
ACT_SLOT = "\x00"

#: slot labels for multi-image input (the i-th grid follows the line "Image {LABEL}:")
IMAGE_LABELS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class PromptStyle:
    """Whether the input prompt describes where the activations come from (config `training.prompt_style`).

    The default follows the AO implementation: no system prompt, one condition header line. With
    both False, the input is just "activation placeholders + newline + question". Used for ablations
    checking whether reliance on the description hurts training.
    """

    system_prompt: bool = False     # system prompt explaining the model reads activations
    activation_header: bool = True  # the line "Block: N, Timestep: T, Stream: S"

    @classmethod
    def from_dict(cls, data: dict | None) -> "PromptStyle":
        # legacy checkpoints without prompt_style were trained with
        # system prompt + header
        return cls(**(data if data is not None else {"system_prompt": True}))

    def as_dict(self) -> dict:
        return asdict(self)


def _split_adapter_config(data: dict | None) -> tuple[AdapterSpec, dict]:
    """Split a `training.adapter`-like dict into (spec, budget settings).

    Configs / legacy checkpoints without an `adapter` section are read as linear without a budget.
    """
    data = dict(data or {})
    budget = data.pop("param_budget", None) or {}
    return AdapterSpec.from_dict(data), budget


def _placeholder_id(tokenizer, placeholder_token: str) -> int:
    ids = tokenizer.encode(placeholder_token, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"placeholder {placeholder_token!r} is not a single token: {ids}"
        )
    return ids[0]


class OracleCollator:
    """Convert a list of QA examples into a model input batch (usable as a DataLoader collate_fn).

    Training: right padding, labels on answer tokens only.
    Generation: left padding, no labels.
    """

    def __init__(
        self,
        tokenizer,
        placeholder_token: str = " ?",
        for_training: bool = True,
        prompt_style: PromptStyle | None = None,
        output_tokens_fn=None,
        system_prompt_text: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.placeholder_token = placeholder_token
        self.placeholder_id = _placeholder_id(tokenizer, placeholder_token)
        self.for_training = for_training
        self.prompt_style = prompt_style or PromptStyle()
        # optional system prompt injected at evaluation (None = follow prompt_style;
        # the input then differs from training, so for experiments only)
        self.system_prompt_text = system_prompt_text
        # input tokens K -> placeholders M (adapter output_tokens; identity by default)
        self.output_tokens_fn = output_tokens_fn or (lambda n: n)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if self.eot_id is None or self.eot_id < 0:
            self.eot_id = tokenizer.eos_token_id

    def _rendered_text(self, user_text: str) -> str:
        """String after applying the chat template (activation slots remain as ACT_SLOT)."""
        sys_text = (self.system_prompt_text if self.system_prompt_text is not None
                    else (SYSTEM_PROMPT if self.prompt_style.system_prompt else None))
        if getattr(self.tokenizer, "chat_template", None):
            messages = []
            if sys_text is not None:
                messages.append({"role": "system", "content": sys_text})
            messages.append({"role": "user", "content": user_text})
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        # fallback for tokenizers without a chat template (small test models, etc.)
        head = f"{sys_text}\n\n" if sys_text is not None else ""
        return f"{head}{user_text}\n\nAnswer:"

    def _prompt_ids(self, ex: dict) -> tuple[list[int], list[int]]:
        """(prompt token IDs, local placeholder positions).

        Only the segments between ACT_SLOTs are tokenized and placeholder IDs are inserted directly
        between them. Placeholders are never re-counted from text, so token merging or chat-template
        trimming cannot break K."""
        rendered = self._rendered_text(self._slot_text(ex))
        parts = rendered.split(ACT_SLOT)
        slots = self._slot_sizes(ex)
        if len(parts) != len(slots) + 1:
            raise RuntimeError(
                f"activation slot count mismatch: expected {len(slots)}, got {len(parts) - 1}"
                " (check whether the chat template dropped ACT_SLOT)"
            )
        ids: list[int] = []
        positions: list[int] = []
        for i, part in enumerate(parts):
            ids.extend(self.tokenizer.encode(part, add_special_tokens=False))
            if i < len(slots):
                positions.extend(range(len(ids), len(ids) + slots[i]))
                ids.extend([self.placeholder_id] * slots[i])
        return ids, positions

    @staticmethod
    def n_images(ex: dict) -> int:
        """Number of images (activation grids) in the example. 1 if it has no `n_images`."""
        return int(ex.get("n_images", 1) or 1)

    def _slot_sizes(self, ex: dict) -> list[int]:
        """**Number of placeholders** per activation slot (both: two slots in img->txt order, else one;
        two-image input (`n_images: 2`): two slots, Image A / Image B).

        For grid adapters the input token count K differs from the placeholder count M, so it is
        converted via `output_tokens_fn` (identity for point-wise types)."""
        n = self.n_images(ex)
        if n > 1:
            if ex["stream"] != "img":
                raise ValueError(f"multi-image input supports the img stream only (stream={ex['stream']!r})")
            k_total = ex["acts"].shape[0]
            if k_total % n != 0:
                raise RuntimeError(
                    f"activation rows {k_total} not divisible by the number of images {n}"
                    " (stack the A/B grids vertically with equal length)")
            return [self.output_tokens_fn(k_total // n)] * n
        if ex["stream"] == "both":
            return [self.output_tokens_fn(ex["k_img"]), self.output_tokens_fn(ex["k_txt"])]
        return [self.output_tokens_fn(ex["acts"].shape[0])]

    def _compose(self, ex: dict, slots: list[str]) -> str:
        """Build the user message with the activation slot strings `slots` embedded."""
        if self.n_images(ex) > 1:
            # two-image input: put a label line "Image A:" / "Image B:" before each slot (the
            # question names Image A / Image B, so the input states which slot is which).
            # The only difference from the single-image format is this line
            labeled = "".join(
                f"Image {IMAGE_LABELS[i]}:\n{slot} \n" for i, slot in enumerate(slots)
            )
            if self.prompt_style.activation_header:
                base = f"Block: {ex['layer']}, Timestep: {ex['sigma'] * 1000.0:.0f}, Stream: img\n"
                return f"{base}{labeled}{ex['question']}"
            return f"{labeled}{ex['question']}"
        if self.prompt_style.activation_header:
            # following AO's "Layer: {N}\n", put only the condition on the line before the activations.
            # timestep is sigma x 1000 (the diffusion model's time scale).
            base = f"Block: {ex['layer']}, Timestep: {ex['sigma'] * 1000.0:.0f}, Stream: "
            if ex["stream"] == "both":
                # acts are concatenated img->txt (same order as the dataset).
                # A "\n" right after a placeholder merges into " ?\n" in the Llama-3 vocabulary,
                # so always put a space before the newline (" ? \n" does not merge; verified).
                body = f"{base}img\n{slots[0]} \nStream: txt\n{slots[1]}"
            else:
                body = f"{base}{ex['stream']}\n{slots[0]}"
        else:
            # no description (plain-VQA-like). Keep the newline before the question (and between
            # streams for both) so the extent of the activations is visible.
            body = " \n".join(slots)
        return f"{body} \n{ex['question']}"

    def _slot_text(self, ex: dict) -> str:
        """User message for tokenization (each activation slot is the single character ACT_SLOT)."""
        return self._compose(ex, [ACT_SLOT] * len(self._slot_sizes(ex)))

    def user_text(self, ex: dict) -> str:
        """User message passed to the model (text including activation placeholders).

        Also recorded by qualitative evaluation (eval/qualitative.py) as the input the model saw."""
        return self._compose(
            ex, [self.placeholder_token * k for k in self._slot_sizes(ex)]
        )

    def __call__(self, examples: list[dict]) -> dict:
        tok = self.tokenizer
        seqs, labels_list, ph_local = [], [], []
        n_images = {self.n_images(ex) for ex in examples}
        if len(n_images) > 1:
            # do not mix examples with different image counts in one micro batch (the adapter processes
            # B x n rows at once; mixed training splits them before the collator)
            raise RuntimeError(
                f"examples with different image counts in one batch: {sorted(n_images)}"
                " (put single and multi in separate micro batches)")
        n_img = n_images.pop() if n_images else 1
        for ex in examples:
            # input consistency: for both, k_img + k_txt must equal the activation length
            # (grid adapters have M != K placeholders, so check the input itself here)
            if ex["stream"] == "both" and ex["k_img"] + ex["k_txt"] != ex["acts"].shape[0]:
                raise RuntimeError(
                    f"placeholder count mismatch: k_img+k_txt={ex['k_img'] + ex['k_txt']} "
                    f"but activations have {ex['acts'].shape[0]} rows"
                    " (check k_img/k_txt against the activation length)"
                )
            prompt_ids, positions = self._prompt_ids(ex)
            expected = sum(self._slot_sizes(ex))
            if len(positions) != expected:
                raise RuntimeError(
                    f"placeholder count mismatch: expected {expected}, got {len(positions)}"
                    " (check whether the chat template dropped ACT_SLOT)"
                )
            ph_local.append(positions)
            if self.for_training:
                ans_ids = tok.encode(ex["answer"], add_special_tokens=False) + [self.eot_id]
                seqs.append(prompt_ids + ans_ids)
                labels_list.append([-100] * len(prompt_ids) + ans_ids)
            else:
                seqs.append(prompt_ids)

        max_len = max(len(s) for s in seqs)
        pad_id = tok.pad_token_id
        b = len(examples)
        input_ids = torch.full((b, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((b, max_len), dtype=torch.long)
        labels = torch.full((b, max_len), -100, dtype=torch.long) if self.for_training else None
        offsets = []
        for i, s in enumerate(seqs):
            if self.for_training:  # right padding
                input_ids[i, : len(s)] = torch.tensor(s)
                attention_mask[i, : len(s)] = 1
                labels[i, : len(s)] = torch.tensor(labels_list[i])
                offsets.append(0)
            else:  # left padding (generation)
                input_ids[i, max_len - len(s):] = torch.tensor(s)
                attention_mask[i, max_len - len(s):] = 1
                offsets.append(max_len - len(s))

        # placeholder positions (fixed at prompt construction; shifted by the padding).
        # For grid adapters the input token count K (len of acts) differs from the placeholder count M
        m_list = [len(positions) for positions in ph_local]
        m_max = max(m_list)
        ph_positions = torch.full((b, m_max), -1, dtype=torch.long)
        for i, positions in enumerate(ph_local):
            ph_positions[i, : m_list[i]] = torch.tensor(positions) + offsets[i]

        k_list = [ex["acts"].shape[0] for ex in examples]
        k_max = max(k_list)
        d_act = examples[0]["acts"].shape[-1]
        acts = torch.zeros((b, k_max, d_act), dtype=torch.float32)
        act_mask = torch.zeros((b, k_max), dtype=torch.bool)
        for i, ex in enumerate(examples):
            k = k_list[i]
            acts[i, :k] = ex["acts"].to(torch.float32)
            act_mask[i, :k] = True

        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "acts": acts,
            "act_mask": act_mask,
            "ph_positions": ph_positions,
            # images per example (1 = single / 2 = A and B grids stacked). Same within a batch
            "n_images": torch.full((b,), n_img, dtype=torch.long),
            # for the adapter's FiLM conditioning (unused by point-wise types; defaults are allowed
            # so synthetic examples without header / condition do not fail)
            "layer_idx": torch.tensor(
                [ex.get("layer", 0) for ex in examples], dtype=torch.long
            ),
            "sigma": torch.tensor(
                [ex.get("sigma", 0.0) for ex in examples], dtype=torch.float32
            ),
            "qa_ids": [ex["qa_id"] for ex in examples],
            "tasks": [ex["task"] for ex in examples],
            # template vs specific QA (to break down the validation loss by method)
            "methods": [ex.get("method", "specific") for ex in examples],
            # eval-set tag (to break down the validation loss by set; None for training examples)
            "val_groups": [ex.get("val_group") for ex in examples],
            # aggregation key for mixed SFT (None for single examples)
            "pair_types": [ex.get("pair_type") for ex in examples],
            "targets": [ex.get("target") for ex in examples],
        }
        if labels is not None:
            batch["labels"] = labels
        return batch


class DiffusionOracle(nn.Module):
    BATCH_TENSOR_KEYS = (
        "input_ids", "attention_mask", "labels", "acts", "act_mask", "ph_positions",
        "layer_idx", "sigma", "n_images",
    )

    def __init__(
        self,
        decoder,
        tokenizer,
        adapter: BaseAdapter,
        injection_layer: int = 1,
        injection_mode: str = "add_norm_matched",
        placeholder_token: str = " ?",
        prompt_style: PromptStyle | None = None,
        capacity: CapacityReport | None = None,
        token_mask: dict | None = None,
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.adapter = adapter
        # budget resolution result (only via build; shown in logs / summary)
        self.capacity = capacity
        self.injection_layer = injection_layer
        self.injection_mode = injection_mode
        self.placeholder_token = placeholder_token
        self.prompt_style = prompt_style or PromptStyle()
        # adapter output token masking (dict like config training.token_mask;
        # None unless enabled). The mask vector is saved in the checkpoint
        self.token_mask_config = (dict(token_mask)
                                  if token_mask and token_mask.get("enabled") else None)
        self.masker = None
        if self.token_mask_config is not None:
            site = self.token_mask_config.get("site", "output")
            self.masker = TokenMasker(
                adapter.d_act if site == "input" else adapter.d_model,
                site=site, block_size=int(self.token_mask_config.get("block_size", 4)),
            )
        if injection_mode == EMBED_INJECTION_MODE:
            # replacement at the input embedding happens inside forward/generate (no hook)
            self.injector = None
        elif injection_mode in HOOK_INJECTION_MODES:
            self.injector = Injector(
                resolve_decoder_layer(decoder, injection_layer), mode=injection_mode
            )
        else:
            raise ValueError(
                f"unknown injection mode: {injection_mode!r}"
                f" (choices: {', '.join((*HOOK_INJECTION_MODES, EMBED_INJECTION_MODE))})"
            )

    # ---- construction ---------------------------------------------------------

    @classmethod
    def build(
        cls,
        decoder_model_id: str,
        lora: dict | None = None,
        injection_layer: int = 1,
        injection_mode: str = "add_norm_matched",
        placeholder_token: str = " ?",
        prompt_style: PromptStyle | None = None,
        adapter_config: dict | None = None,
        d_act: int = 1536,
        torch_dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = True,
        lora_checkpoint: str | Path | None = None,
        adapter_checkpoint: str | Path | None = None,
        token_mask: dict | None = None,
        token_mask_checkpoint: str | Path | None = None,
        lora_trainable: bool = False,
    ) -> "DiffusionOracle":
        """Assemble the decoder, LoRA and adapter.

        Loading from `lora_checkpoint` is inference-only by default (LoRA frozen). Set
        `lora_trainable=True` to continue training, e.g. few-shot finetuning (`train/finetune.py`).

        `adapter_config` is a `training.adapter`-like dict (may include `param_budget`).
        When a budget is active, either the adapter hidden width h or the LoRA r is solved here
        so that the adapter + LoRA total matches the target
        (which one depends on whether `adapter.hidden` is set; see `model/budget.py`).
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        spec, budget = _split_adapter_config(adapter_config)

        tokenizer = AutoTokenizer.from_pretrained(decoder_model_id)
        decoder = AutoModelForCausalLM.from_pretrained(
            decoder_model_id, torch_dtype=torch_dtype
        )
        decoder.config.use_cache = False
        d_model = decoder.config.hidden_size
        if gradient_checkpointing:
            decoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            decoder.enable_input_require_grads()

        # budget matching (training only; checkpoints use their resolved configuration as-is)
        plan = None
        if lora is not None and lora_checkpoint is None:
            per_r = lora_params_per_r(decoder)
            plan = plan_capacity(budget, spec, d_act, d_model, per_r, lora.get("r"))
            if plan is not None and plan.solve == "lora_r":
                r, alpha = solve_lora_r(
                    plan.target_total, adapter_param_count(spec, d_act, d_model),
                    per_r, lora.get("r"), lora.get("alpha"),
                )
                logger.info(
                    "Parameter budget: LoRA r=%s->%s, alpha=%s->%s (%s)",
                    lora.get("r"), r, lora.get("alpha"), alpha, plan.reference,
                )
                lora = {**lora, "r": r, "alpha": alpha}

        lora_r = lora["r"] if lora is not None else None
        lora_alpha = lora["alpha"] if lora is not None else None
        if lora_checkpoint is not None:
            from peft import PeftModel

            decoder = PeftModel.from_pretrained(decoder, str(lora_checkpoint),
                                                is_trainable=lora_trainable)
            peft_config = next(iter(decoder.peft_config.values()))
            lora_r, lora_alpha = peft_config.r, peft_config.lora_alpha
        elif lora is not None:
            from peft import LoraConfig, get_peft_model

            lc = LoraConfig(
                r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                target_modules="all-linear", task_type="CAUSAL_LM",
            )
            decoder = get_peft_model(decoder, lc)
        n_lora = lora_param_count(decoder) if lora_r is not None else 0

        if plan is not None and plan.solve == "hidden":
            spec = spec.with_hidden(
                solve_hidden(spec, d_act, d_model, plan.target_total - n_lora)
            )
        adapter = build_adapter(spec, d_act, d_model)
        if adapter_checkpoint is not None:
            adapter.load_state_dict(torch.load(adapter_checkpoint, map_location="cpu"))

        capacity = CapacityReport(
            spec=spec, lora_r=lora_r, lora_alpha=lora_alpha,
            module_params=sum(p.numel() for p in adapter.parameters()),
            lora_params=n_lora,
            target_total=plan.target_total if plan else None,
            solve=plan.solve if plan else None,
            reference=plan.reference if plan else "",
        )
        if plan is not None:
            check_residual(capacity, plan.tol)
        logger.info("Trainable parameter configuration: %s", capacity.describe())

        oracle = cls(decoder, tokenizer, adapter,
                     injection_layer=injection_layer, injection_mode=injection_mode,
                     placeholder_token=placeholder_token, prompt_style=prompt_style,
                     capacity=capacity, token_mask=token_mask)
        if token_mask_checkpoint is not None and oracle.masker is not None:
            oracle.masker.load_state_dict(
                torch.load(token_mask_checkpoint, map_location="cpu"))
        return oracle

    @property
    def capacity_report(self) -> CapacityReport:
        """Trainable parameter configuration. Measured here if the model was built without `build`."""
        if self.capacity is None:
            peft_cfg = next(iter(getattr(self.decoder, "peft_config", {}).values()), None)
            self.capacity = CapacityReport(
                spec=self.adapter.spec,
                lora_r=getattr(peft_cfg, "r", None),
                lora_alpha=getattr(peft_cfg, "lora_alpha", None),
                module_params=sum(p.numel() for p in self.adapter.parameters()),
                lora_params=lora_param_count(self.decoder) if peft_cfg is not None else 0,
            )
        return self.capacity

    def make_collator(self, for_training: bool = True,
                      system_prompt: str | None = None) -> OracleCollator:
        return OracleCollator(
            self.tokenizer, self.placeholder_token, for_training,
            prompt_style=self.prompt_style,
            # passing the bound method (self.adapter.output_tokens) pickles the whole adapter and
            # DataLoader workers rebuild CUDA tensors (forkserver). Pass a picklable function
            # closing over settings only
            output_tokens_fn=self.adapter.output_tokens_fn(),
            system_prompt_text=system_prompt,
        )

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ---- forward / generate --------------------------------------------------

    @staticmethod
    def _cond(batch: dict) -> dict | None:
        """Adapter conditioning inputs (always present via the collator; may be None for synthetic batches)."""
        if "layer_idx" not in batch or "sigma" not in batch:
            return None
        return {"layer": batch["layer_idx"], "sigma": batch["sigma"]}

    @staticmethod
    def _images_per_example(batch: dict) -> int:
        """Images per example in the batch (`n_images` set by the collator; 1 if absent)."""
        n = batch.get("n_images")
        if n is None:
            return 1
        n_min, n_max = int(n.min()), int(n.max())
        if n_min != n_max:
            raise RuntimeError(f"image counts differ within the batch: {n.tolist()}")
        return n_max

    def _vectors(self, batch: dict) -> torch.Tensor:
        acts = batch["acts"]
        act_mask = batch["act_mask"]
        keys = batch.get("qa_ids")
        cond = self._cond(batch)
        n_img = self._images_per_example(batch)
        ph_valid = batch["ph_positions"] >= 0
        if n_img > 1:
            # two-image input: reshape [B, n*N, d] to [B*n, N, d] and run A and B through the **same adapter**
            # (condition (layer, sigma) is shared by both images; mask keys are per image)
            b, k_total, d = acts.shape
            if k_total % n_img != 0:
                raise RuntimeError(f"activation rows {k_total} not divisible by the number of images {n_img}")
            acts = acts.reshape(b * n_img, k_total // n_img, d)
            act_mask = act_mask.reshape(b * n_img, k_total // n_img)
            if cond is not None:
                cond = {k: v.repeat_interleave(n_img, dim=0) for k, v in cond.items()}
            if keys is not None:
                keys = [f"{k}#{IMAGE_LABELS[i]}" for k in keys for i in range(n_img)]
            if ph_valid.shape[1] % n_img != 0:
                raise RuntimeError(
                    f"placeholder count {ph_valid.shape[1]} not divisible by the number of images {n_img}")
            ph_valid = ph_valid.reshape(b * n_img, ph_valid.shape[1] // n_img)
        if self.masker is not None and self.masker.site == "input":
            # mask the adapter-input activations (training mode only; eval applies them via set_eval_mask)
            acts = self.masker.mask_input(acts, act_mask, grid=self.adapter.grid_input, keys=keys)
        v = self.adapter(acts, act_mask, cond=cond)
        if self.masker is not None and self.masker.site == "output":
            # mask the adapter output tokens right before injection
            v = self.masker(v, ph_valid, keys=keys)
        if n_img > 1:
            # [B*n, M, d_model] -> [B, n*M, d_model] (A's M tokens then B's M tokens = slot order)
            v = v.reshape(batch["acts"].shape[0], n_img * v.shape[1], v.shape[2])
        return v

    # ---- token mask (training curriculum / eval diagnostics) ------------------

    @property
    def mask_ratio(self) -> float:
        """Mask ratio currently applied in training (0 if disabled)."""
        return float(self.masker.ratio) if self.masker is not None else 0.0

    def set_mask_ratio(self, ratio: float) -> None:
        """Set a fixed training mask ratio. Ignored if masking is disabled."""
        if self.masker is not None:
            self.masker.ratio = float(ratio)

    def set_mask_schedule(self, schedule) -> None:
        """Set the training mask-ratio schedule (`MaskSchedule`; the trainer calls it every step)."""
        if self.masker is not None:
            self.masker.schedule = schedule

    def set_eval_mask(self, ratio: float | None, seed: int = 0) -> None:
        """Diagnostic setting that applies the mask in eval mode too. None / 0 disables it.

        The mask is derived deterministically from the example id and seed. Not applicable to
        checkpoints trained without token masking (no mask vector).
        """
        if not ratio:
            if self.masker is not None:
                self.masker.eval_ratio = None
            return
        if self.masker is None:
            raise ValueError(
                "this checkpoint was trained without token masking; masking at evaluation"
                " (--mask-ratio) is not available"
            )
        self.masker.eval_ratio = float(ratio)
        self.masker.eval_seed = int(seed)

    def _inject_from_batch(self, batch: dict, enable: bool = True) -> None:
        if not enable:
            self.injector.clear()
            return
        self.injector.set(batch["ph_positions"], self._vectors(batch))

    def _embeds_with_acts(self, batch: dict) -> torch.Tensor:
        """Replace placeholder positions in the input embeddings with adapter outputs (embed_replace).

        Uses the norm_matched replace (`h' = ||h|| * v / (||v|| + eps)`) with h the placeholder token
        embedding. The scale matches the embedding norm automatically, keeping the hook-injection
        properties "only direction matters, no zero init".
        """
        vectors = self._vectors(batch)
        embeds = self.decoder.get_input_embeddings()(batch["input_ids"])
        new_embeds = embeds.clone()
        for b in range(embeds.shape[0]):
            pos = batch["ph_positions"][b]
            valid = pos >= 0
            if not bool(valid.any()):
                continue
            p = pos[valid]
            v = vectors[b, valid.nonzero(as_tuple=True)[0]]
            new_embeds[b, p] = norm_matched(embeds[b, p], v, "replace")
        return new_embeds

    @property
    def _embed_mode(self) -> bool:
        return self.injection_mode == EMBED_INJECTION_MODE

    def forward(self, batch: dict, inject: bool = True):
        """Training forward. The hook injection state persists after forward
        (for gradient checkpointing; irrelevant for embed_replace, which builds embeddings every forward)."""
        if self._embed_mode:
            if inject:
                return self.decoder(
                    inputs_embeds=self._embeds_with_acts(batch),
                    attention_mask=batch["attention_mask"],
                    labels=batch.get("labels"),
                )
        else:
            self._inject_from_batch(batch, enable=inject)
        return self.decoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch.get("labels"),
        )

    @torch.no_grad()
    def generate(self, batch: dict, max_new_tokens: int = 64, inject: bool = True) -> list[str]:
        embed_inject = self._embed_mode and inject
        if not self._embed_mode:
            self._inject_from_batch(batch, enable=inject)
        prev_use_cache = self.decoder.config.use_cache
        self.decoder.config.use_cache = True
        try:
            if embed_inject:
                # generation from inputs_embeds returns only generated tokens (no prompt)
                gen = self.decoder.generate(
                    inputs_embeds=self._embeds_with_acts(batch),
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            else:
                out = self.decoder.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                gen = out[:, batch["input_ids"].shape[1]:]
        finally:
            self.decoder.config.use_cache = prev_use_cache
            self.clear_injection()
        return [self.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen]

    def clear_injection(self) -> None:
        if self.injector is not None:
            self.injector.clear()

    # ---- save / load ---------------------------------------------------------

    def save_checkpoint(self, ckpt_dir: str | Path, extra_config: dict | None = None) -> None:
        ckpt_dir = Path(ckpt_dir)
        # creating directories on network storage (e.g. FUSE mounts) can fail transiently; wrap each
        # write in retries so a transient error at checkpoint save does not lose hours of training.
        retry_mkdir(ckpt_dir)
        retry_write(lambda: self.decoder.save_pretrained(ckpt_dir / "lora"),
                    ckpt_dir / "lora")
        retry_write(lambda: torch.save(self.adapter.state_dict(), ckpt_dir / "adapter.pt"),
                    ckpt_dir / "adapter.pt")
        if self.masker is not None:
            retry_write(lambda: torch.save(self.masker.state_dict(), ckpt_dir / "token_mask.pt"),
                        ckpt_dir / "token_mask.pt")
        config = {
            "injection_layer": self.injection_layer,
            "injection_mode": self.injection_mode,
            "placeholder_token": self.placeholder_token,
            # always saved so evaluation reproduces the training input format
            "prompt_style": self.prompt_style.as_dict(),
            # final configuration after budget resolution (used as-is at evaluation, not re-solved)
            "adapter": self.adapter.spec.as_dict(),
            "d_act": self.adapter.d_act,
            # token-mask training settings (None if disabled; used by the --mask-ratio diagnostic)
            "token_mask": self.token_mask_config,
            **(extra_config or {}),
        }
        cfg_path = ckpt_dir / "oracle_config.json"

        def _write_config() -> None:
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)

        retry_write(_write_config, cfg_path)

    @classmethod
    def load_checkpoint(
        cls,
        ckpt_dir: str | Path,
        decoder_model_id: str,
        torch_dtype: torch.dtype = torch.bfloat16,
        trainable: bool = False,
        gradient_checkpointing: bool = False,
    ) -> "DiffusionOracle":
        """Build from a checkpoint. Defaults to evaluation (LoRA frozen, no gradient checkpointing).

        `trainable=True` is for few-shot finetuning: LoRA is loaded trainable, and the adapter and
        mask vector are trained as well (`gradient_checkpointing` reduces training memory)."""
        ckpt_dir = Path(ckpt_dir)
        with open(ckpt_dir / "oracle_config.json", encoding="utf-8") as f:
            config = json.load(f)
        return cls.build(
            decoder_model_id,
            lora=None,
            injection_layer=config["injection_layer"],
            injection_mode=config["injection_mode"],
            placeholder_token=config["placeholder_token"],
            # legacy checkpoints without prompt_style use the default with description
            prompt_style=PromptStyle.from_dict(config.get("prompt_style")),
            # legacy checkpoints without adapter are linear
            adapter_config=config.get("adapter"),
            d_act=config.get("d_act", 1536),
            gradient_checkpointing=gradient_checkpointing,
            lora_checkpoint=ckpt_dir / "lora",
            lora_trainable=trainable,
            adapter_checkpoint=ckpt_dir / "adapter.pt",
            # legacy checkpoints without token_mask have no masking
            token_mask=config.get("token_mask"),
            token_mask_checkpoint=(ckpt_dir / "token_mask.pt"
                                   if (ckpt_dir / "token_mask.pt").exists() else None),
        )

    def move_batch(self, batch: dict, device) -> dict:
        out = dict(batch)
        for k in self.BATCH_TENSOR_KEYS:
            if k in out:
                out[k] = out[k].to(device)
        return out
