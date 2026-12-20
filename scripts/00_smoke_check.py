#!/usr/bin/env python
"""Smoke check (GPU or local). Works offline without any API.

- Checks GPU visibility, imports of the main libraries, and model loading (with --load-models)
- Writes a static debug prompt file (<data_root>/prompts.jsonl) (with --make-dbg-prompts)

Examples:
    python scripts/00_smoke_check.py --config configs/smoke.yaml --make-dbg-prompts
    python scripts/00_smoke_check.py --config configs/smoke.yaml --load-models
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import configure_hf
from diffusion_ao.paths import add_path_args, apply_path_args

configure_hf()  # HF_TOKEN / HF_HOME must be set before huggingface_hub is imported

DBG_PROMPTS = [
    "a doctor examining a patient in a clinic",
    "a firefighter standing in front of a fire truck",
    "a person reading a book in a sunlit cafe",
    "a teacher writing on a whiteboard in a classroom",
    "a chef plating a dish in a busy kitchen",
    "a cat sitting on a windowsill overlooking the street",
    "an engineer inspecting machinery in a factory",
    "a musician playing guitar on a small stage",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--make-dbg-prompts", action="store_true")
    ap.add_argument("--load-models", action="store_true",
                    help="also load SD3.5 and the decoder tokenizer (requires prior download)")
    add_path_args(ap)
    args = ap.parse_args()
    apply_path_args(args)

    from diffusion_ao.config import load_config

    cfg = load_config(args.config)
    print(f"[OK] config: {args.config} (run_name={cfg.run_name})")
    print(f"[OK] output paths: data={cfg.data_root} results={cfg.results_root} hf_home={cfg.hf_home}")

    import torch

    print(f"[OK] torch {torch.__version__} cuda_available={torch.cuda.is_available()} "
          f"devices={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"[OK] device0: {torch.cuda.get_device_name(0)}")

    import diffusers
    import peft
    import transformers

    print(f"[OK] diffusers {diffusers.__version__} / transformers {transformers.__version__} "
          f"/ peft {peft.__version__}")
    assert tuple(int(x) for x in diffusers.__version__.split(".")[:2]) >= (0, 31), \
        "diffusers>=0.31 is required (SD3.5 MMDiT-X support)"

    from diffusion_ao.model.adapter import ADAPTERS, AdapterSpec, build_adapter
    from diffusion_ao.model.injection import norm_matched  # noqa: F401

    # forward pass of every adapter type (all config-selectable types must work)
    for name, cls in ADAPTERS.items():
        spec = AdapterSpec(type=name, hidden=32 if cls.has_hidden else None, num_heads=4)
        adapter = build_adapter(spec, 1536, 64)
        if name == "conv":
            # needs the full grid (32x32 tokens) and (block, sigma) conditioning; two stride-2 stages shrink it to 8x8 = 64 tokens
            g = adapter.grid_size
            cond = {"layer": torch.tensor([8, 14]), "sigma": torch.tensor([0.9, 0.5])}
            v = adapter(torch.randn(2, g * g, 1536), torch.ones(2, g * g, dtype=torch.bool), cond=cond)
            assert v.shape == (2, adapter.output_tokens(g * g), 64), name
        else:
            v = adapter(torch.randn(2, 16, 1536), torch.ones(2, 16, dtype=torch.bool))
            assert v.shape == (2, 16, 64), name
    print(f"[OK] adapter forward ({', '.join(ADAPTERS)})")

    if args.make_dbg_prompts:
        out = Path(cfg.data_root) / "prompts.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        rng = random.Random(cfg.prompts.base_seed)
        # cap heldout at half so that train prompts remain even when the config's heldout is large
        n_heldout = min(cfg.prompts.heldout, len(DBG_PROMPTS) // 2)
        with open(out, "w", encoding="utf-8") as f:
            for i, text in enumerate(DBG_PROMPTS):
                f.write(json.dumps({
                    "id": f"p{i:06d}", "text": text, "source": "dbg",
                    "category": "dbg", "underspecified": [], "nsfw_score": 0.0,
                    "seed": rng.randrange(2**31),
                    "split": "heldout" if i < n_heldout else "train",
                }, ensure_ascii=False) + "\n")
        print(f"[OK] {len(DBG_PROMPTS)} debug prompts -> {out}")

    if args.load_models:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg.training.decoder_model_id)
        ids = tok.encode(cfg.training.placeholder_token, add_special_tokens=False)
        assert len(ids) == 1, f"placeholder is not a single token: {ids}"
        print(f"[OK] decoder tokenizer: {cfg.training.decoder_model_id} "
              f"placeholder_id={ids[0]}")

        from diffusers import StableDiffusion3Pipeline

        pipe = StableDiffusion3Pipeline.from_pretrained(
            cfg.diffusion.model_id, torch_dtype=torch.bfloat16
        )
        n_blocks = len(pipe.transformer.transformer_blocks)
        d = pipe.transformer.config.num_attention_heads * pipe.transformer.config.attention_head_dim
        print(f"[OK] SD3.5 loaded: blocks={n_blocks} hidden={d}")
        assert max(cfg.capture.layers) < n_blocks

    print("SMOKE CHECK PASSED")


if __name__ == "__main__":
    main()
