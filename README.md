# Diffusion-specific Activation Oracle (DAO)

Code for the experiments in *Interpreting Diffusion Model Activations in Natural Language*:
a decoder LLM (Llama-3.1-8B-Instruct) that answers open-ended questions about the final image from the intermediate
activations of Stable Diffusion 3.5 Medium, and its use for (i) reading activations, (ii) steering generation and
(iii) attributing visual attributes to transformer components.

The package name in the code is `diffusion_ao`; "AO" and "oracle" in the code refer to DAO.

## Links

- Paper (arXiv): [Interpreting Diffusion Model Activations in Natural Language](https://arxiv.org/abs/2611.28621v2)
- Model: [yamanoko/Llama-3.1-8B-DAO-SD3.5-Medium](https://huggingface.co/yamanoko/Llama-3.1-8B-DAO-SD3.5-Medium)
- Data: [yamanoko/DAO-SD3.5-Medium-data](https://huggingface.co/datasets/yamanoko/DAO-SD3.5-Medium-data)

## Setup

```bash
uv sync                                   # creates .venv and installs the package in editable mode
cp configs/api_keys.example.json configs/api_keys.json   # fill in: openai (judge / QA generation), huggingface (gated models)
export DAO_ROOT=/path/to/output/root      # parent of all data / results / logs (overrides paths.root of the configs)
touch "$DAO_ROOT/.dao_root"               # marker checked before anything is written
export HF_HOME=/path/to/hf_cache          # optional; defaults to $DAO_ROOT/hf_home
```

Requirements: one NVIDIA A100 40GB (or larger) GPU, Python 3.14 (`.python-version`; the experiments were run with 3.14,
and `uv sync` installs it), access to the gated Hugging Face models
`stabilityai/stable-diffusion-3.5-medium`, `meta-llama/Llama-3.1-8B-Instruct` and
`meta-llama/Llama-3.2-11B-Vision-Instruct`, and an OpenAI API key (GPT-5.6 Luna is used for QA generation and as the
judge; `--judge-provider gemini` switches the judge to Gemini). API responses are cached under `<data_root>/api_cache`.

Every script takes `--config <yaml>` and writes a run directory `<results>/<YYYYMMDD-HHMMSS>_<name>/` containing the
resolved config, `metrics.csv`, plots and an auto-generated `summary.md`. Paths can be overridden with
`--root / --data-root / --derived-root / --results-root / --hf-home` (CLI > environment > config).

Smoke test without API calls (a few prompts, 20 training steps):

```bash
python scripts/00_smoke_check.py --config configs/smoke.yaml
python scripts/20_cache_activations.py --config configs/smoke.yaml
python scripts/50_train_oracle.py --config configs/smoke.yaml
python scripts/60_eval_oracle.py --config configs/smoke.yaml --checkpoint <train run>/checkpoints/final
pytest -q tests
```

## Layout

```
configs/      reading.yaml (data + DAO training + evaluation), steering.yaml, attribution_{v1,v2_obj,v3_hyp}.yaml,
              component_steering.yaml, component_steering_eval.yaml, smoke.yaml; configs/local/ for your copies
scripts/      numbered CLI entry points (see below)
src/diffusion_ao/
  prompts/      prompt sources (public prompt sets + LLM-generated prompts)
  activations/  SD3.5 activation capture, x̂0 prediction and decoding
  qa/           PromptQA / ImplicitQA generation, template questions and paraphrases, blind filter
  dataset/      activation cache I/O, dataset build and torch Dataset
  model/        projection module G_phi (GridConvAdapter), placeholder injection, decoder + LoRA
  train/        training loop (accelerate, bf16, epoch sampler, resume)
  eval/         DAO / baseline inference, LLM judge, local VLM baseline, plots
  steering/     differentiable SD3.5 forward, LoRA scopes, frozen-DAO objective; steering/attr/ = attribute steering,
                Concept Sliders, judge, DreamSim / LPIPS / CLIP metrics, FID / KID, component-restricted LoRA
  block_roles/  head / MLP decomposition of MM-DiT blocks, traced forward, AtP-IG core
  minimal_pairs/ prompt pairs, AtP-IG with DAO and with the VLM baseline, component swapping, step maps
tools/        select_map_pairs.py (map pairs for the swap experiment)
analysis/     steering_matched_budget.py (matched image-change budgets, Tab. steering)
tests/        offline unit tests (pytest)
```

## 1. Reading activations (Sec. 4.1, Appx. A.1–A.4, B.1–B.4)

`configs/reading.yaml` holds the data, training and evaluation settings (500k training prompts, 1,000 held-out
prompts, blocks 8 / 14 / 20, steps 6 / 13 / 21, G_phi with P = 64 tokens, LoRA r = 64, two epochs).

```bash
# [API]  prompts: public sets + LLM-generated prompts (append-only; re-running fills up to prompts.train / heldout)
python scripts/10_generate_prompts.py --config configs/reading.yaml
# [GPU]  one image per prompt, activations of blocks 8/14/20 at steps 6/13/21, x̂0 previews for held-out prompts
python scripts/20_cache_activations.py --config configs/reading.yaml          # --shard i/n to split across GPUs
# [API]  PromptQA / ImplicitQA (template + specific questions, blind filter, 3% absence questions), then the dataset
python scripts/30_generate_qa.py --config configs/reading.yaml
python scripts/40_build_dataset.py --config configs/reading.yaml
# [GPU]  one DAO per denoising step (training.selector.step_indices; ~9 days per DAO on one A100 40GB)
python scripts/50_train_oracle.py --config configs/reading.yaml --timesteps 6  --run-name dao_t6
python scripts/50_train_oracle.py --config configs/reading.yaml --timesteps 13 --run-name dao_t13
python scripts/50_train_oracle.py --config configs/reading.yaml --timesteps 21 --run-name dao_t21
# [GPU]  DAO, "No activation" and "Shuffled activation" on the held-out specific QA (3,000 PromptQA + 3,000 ImplicitQA)
python scripts/60_eval_oracle.py --config configs/reading.yaml --checkpoint <dao_t6 run>/checkpoints/final \
    --methods specific --splits heldout
# [GPU+API]  VLM baseline (x̂0 at the same step → Llama-3.2-11B-Vision-Instruct) + LLM judge for all variants
python scripts/61_eval_baseline_vlm.py --config configs/reading.yaml --eval-run <60 run>
# [GPU+API]  prompt-informed baselines (Appx. B.2): prompt + x̂0 → VLM, prompt only → LLM
python scripts/129_prompt_baselines.py --config configs/reading.yaml --eval-run <60 run> --baseline-run <61 run>
```

- Unseen timesteps (Appx. B.3): run 60 with `--timesteps 1,6,13,21,27` (any steps cached by 20) for each DAO.
- Alternative judge (Appx. B.4): `61 --judge-provider gemini` (`api.gemini_model`).
- Several checkpoints of one run (`save_every_epochs`) are compared with `62_compare_checkpoints.py`.
- `05_make_question_templates.py` regenerates the 50 paraphrases per template question
  (`src/diffusion_ao/qa/question_templates*.json` are shipped). `41`–`43` are helpers to subset QA, compose evaluation
  sets and merge several data roots into one training dataset.

The semantic-category assignment of ImplicitQA questions (Fig. 3, Appx. A.4) was done with the prompt printed in the
appendix outside this code base; no script is included for it.

## 2. Steering (Sec. 4.2, Appx. A.5, B.5)

`configs/steering.yaml`: set `steering_attr.checkpoint` to the step-6 DAO. The eight attributes are
`task_set: paper` (defined in `src/diffusion_ao/config.py`, `PAPER_ATTR_TASK_NAMES`; questions, answers, phrases and
judge questions as in the appendix tables). Methods: `ao_lora` (DAO), `vlm_lora` (same objective through the VLM),
`slider_all` (Concept Sliders applied at all steps).

Prompt selection in 101 excludes held-out prompts in which the LLM detected a related property; that detection is the
`detect.jsonl` written by `96_minimal_pairs.py` (`steering_attr.detect_file`, default `minimal_pairs/v1/detect.jsonl`
under the derived root), so run 96 (Sec. 3) on the same held-out prompts before 101.

```bash
T=style_watercolor,style_ink,style_anime,style_pencil,sepia,minimal,golden_hour,rain
# [GPU+API] prompts (50 train / 32 dev / 50 judge-check / 100 eval per attribute), reading AUC, judge validation images
python scripts/101_attr_steer_prepare.py --config configs/steering.yaml --tasks $T --vlm-auc
# [GPU] LoRA (rank 16, blocks 0-20, 200 steps) trained through DAO and through the VLM
python scripts/107_attr_steer_opt.py --config configs/steering.yaml --prepare-run <101> --tasks $T \
    --methods ao_lora,vlm_lora --directions add
# [GPU] dev generation over the strength sweep gamma in {0.5,1,1.5,2,3,4}, collapse / aliasing checks
python scripts/103_attr_steer_generate.py --config configs/steering.yaml --prepare-run <101> --vectors-run <107> \
    --set dev --tasks $T --directions add --methods ao_lora,vlm_lora
# [GPU] Concept Sliders: train (rank 4, 1,000 iterations, eta = 2) and generate with scale in {1,2,4,8} at all steps
python scripts/106_attr_steer_slider.py --config configs/steering.yaml --prepare-run <101> --gen-run <103 dev> \
    --set dev --tasks $T --directions add --mults 1,2,4,8
python scripts/106_attr_steer_slider.py --config configs/steering.yaml --prepare-run <101> --gen-run <103 dev> \
    --set dev --tasks $T --directions add --sliders-from <106 a> --mults 1,2,4,8 --start-sigma 1 --method-name slider_all
# [API] judge (yes / no on the attribute + four off-target attributes), LPIPS / DreamSim / CLIP to the unsteered image
python scripts/104_attr_steer_eval.py --config configs/steering.yaml --prepare-run <101> --gen-run <103 dev>,<106 a>,<106 b>
# matched image-change budgets tau in {0.3, 0.4, 0.5} (Tab. 1 / Tab. steering_per_attr)
python analysis/steering_matched_budget.py --eval-run <104 dev> --attributes $T --out <dir>
# optional: FID / KID against COCO val2017 and the dev success-DreamSim curves
python scripts/116_attr_steer_quality.py --config configs/steering.yaml --gen-run <103 eval>
```

## 3. Component attribution (Sec. 4.3, Appx. A.6, B.6–B.8)

Attributes and their pair sets: render style, saturation, main subject → `configs/attribution_v1.yaml`;
wetness → `configs/attribution_v2_obj.yaml`; door color → `configs/attribution_v3_hyp.yaml`
(`minimal_pairs.attributes` restricts a set to some of its attributes). Set `minimal_pairs.checkpoint` to the DAO of the
step being analysed (step 6 for the swap experiment; steps 13 / 21 for the step maps).

```bash
C=configs/attribution_v1.yaml; A=render_style,saturation,main_subject
# [API] prompt pairs that differ only in the attribute phrase (append-only)
python scripts/96_minimal_pairs.py --config $C --attributes $A
# [GPU] AtP-IG with DAO at the DAO's step (block 20, 32 adaptive integration points); per-pair results in per_pair/
python scripts/97_pair_attribution.py --config $C --attributes $A --n-per-attr 40 --phase ig --contrast-latent own
# [GPU] AtP-IG with the VLM baseline (x̂0 at step 6 → Llama-3.2-11B-Vision), same pairs and path
python scripts/109_x0_pair_attribution.py --config $C --step 6 --attributes $A --n-per-attr 40    # or --pair-plan plan.json
# [GPU] a / b images of every pair from step 0 with the same noise + local-VLM scores (candidates for evaluation pairs)
python scripts/108_neutral_pairs.py --config $C --attributes $A
# map pairs: 16 per attribute readable by both DAO and the VLM (tools/select_map_pairs.py writes map_pairs_<set>.json)
python tools/select_map_pairs.py --spec map_existing.json --x0-run v1=<109> --out maps/
# [API] evaluation pairs: 16 per attribute, disjoint from the map pairs, attribute difference confirmed by both VLMs
python scripts/124_eval_pairs.py --config $C --neutral-runs <108> --attributes $A --exclude maps/map_pairs_v1.json --n-per-attr 16
# [GPU] swap the top-k components (DAO map, VLM map, kind-matched random) at all 28 steps; LPIPS / DreamSim to a and b
python scripts/110_swap_success.py --config $C --design detect --step 6 --neutral-run <124> --ao-run <97> --x0-run <109> \
    --map-pairs maps/map_pairs_v1.json --ks 4,8,16,32,64 --max-k 64 --preserve
# [API] judge: broken-image verdict with a / b as references (123) and the two-option attribute judgement (126)
python scripts/123_vlm_broken_judge.py --config $C --runs <runs file>:SW_v1,SW_v2,SW_v3 --phase all
python scripts/126_api_choice_judge.py --config $C --runs <runs file>:SW_v1,SW_v2,SW_v3 --mode ab
# [CPU] maps across steps 6 / 13 / 21 (Fig. component_top / component_trends / component_block_share)
python scripts/128_step_map_compare.py --config $C --runs 6:v1=<97 t6>,13:v1=<97 t13>,21:v1=<97 t21>,... \
    --map-pairs v1=maps/map_pairs_v1.json,...
```

`<runs file>` is a text file with `KEY=<run dir>` lines (e.g. `SW_v1=<110 run for set v1>`). `98_pair_summary.py`
aggregates a 97 run into maps, head tables and figures.

Steering only the identified components (Appx. B.8): `configs/component_steering.yaml` (pairs for the four directions)
and `configs/component_steering_eval.yaml` (judge settings; `steering_attr.tasks` = the eight directions written by 127).

```bash
CS=configs/component_steering.yaml
python scripts/125_component_steer_opt.py --config $CS --phase pairs                          # [API] direction pairs
python scripts/108_neutral_pairs.py --config $CS; python scripts/124_eval_pairs.py --config $CS --by-direction ...
# [GPU] LoRA (rank 4) on the top-8 components of the target attribute / of main subject / kind-matched random, DAO loss
python scripts/125_component_steer_opt.py --config $CS --phase all --neutral-run <108> --eval-run <124> \
    --map-spec map_spec.json --k 8 --param lora --lora-input inner --lora-rank 4 --steps 150 --lr 0.01
# [API+GPU] neutral prompts (100 x 2 seeds per direction) and generation at strengths 0.25-4; judge and quality as in Sec. 2
python scripts/127_component_lora_attr_eval.py --config $CS --phase prompts --n-eval 100 --eval-seeds 2 --n-judge 50
python scripts/127_component_lora_attr_eval.py --config $CS --phase generate --prompts-run <127> --lora-run <125>
python scripts/104_attr_steer_eval.py --config configs/component_steering_eval.yaml --prepare-run <127 gen> --gen-run <127 gen>
python scripts/116_attr_steer_quality.py --config configs/component_steering_eval.yaml --gen-run <127 gen> --source llm
```

`map_spec.json` is `{attribute: {"ao_run": <97 run>, "pairs": [pair ids of the map]}}`; it needs at least two attributes
(the paper uses main subject as the "other" map). When restricting a run with `--attributes`, pass the same value to
125, 108, 124 and both 127 phases.

## 4. FLUX.2 [klein] as the target DM

The same scripts run with `black-forest-labs/FLUX.2-klein-base-4B` when `diffusion.family: flux2` is set (or the model
id contains "FLUX.2"); configs without the key stay SD3.5. `configs/flux2_klein_reading.yaml` is the reading config.

| | SD3.5 Medium | FLUX.2 [klein] base 4B |
|---|---|---|
| sampler | FlowMatchEuler, shift 3, 28 steps, CFG 4.5 | klein default FlowMatchEuler with dynamic shift, 26 steps, CFG 4.0 |
| DAO step | 6 (sigma 0.9134) | 10 (sigma 0.9124, the same SNR) |
| blocks | 24 joint blocks; 8 / 14 / 20 | 5 double-stream + 20 single-stream, one global index; 8 / 15 / 21 (same relative depth) |
| readout (steering, AtP-IG) | 20 | 21 |
| activation | [1024, 1536] | [1024, 3072] (`d_act` is read from the cache) |

- `src/diffusion_ao/dm/flux2.py`: batched-CFG sampler (latents kept spatial, [B, 128, 32, 32]), block-level forward,
  activation capture and VAE decoding (`batch_cfg=False` runs CFG as two calls, as `Flux2KleinPipeline` does).
  `dm/ops.py` dispatches the block-by-block code (steering, AtP-IG, swapping) on the transformer type.
- 20 generates with this sampler (`capture.compile_blocks: true` compiles each block with `torch.compile`).
- Prompt embeddings keep the SD3 4-tuple `(pe, npe, pooled, neg_pooled)`; FLUX.2 has no pooled embedding and holds
  zeros there.
- LoRA targets of a single-stream block are its fused projections `attn.to_qkv_mlp_proj` / `attn.to_out`
  (attention and MLP share them); double-stream blocks take the SD3 names.
- Components (`block_roles/flux_components.py`): per head and key path (txt / img) of the image-token attention write,
  and the MLP write; FLUX.2 has no Linear biases, so 22 blocks give 22 x (24 x 2 + 1) = 1,078 components. In a
  single-stream block attention and MLP write in parallel, so the "mid" and "out" gradient sites coincide.
  `FluxSwapBlock` swaps them (double: re-run with the same ops; single: original block plus the write difference).
- `tools/build_flux2_prompts.py` builds the prompt file from the SD3.5 data roots (same texts and seeds).

## Notes

- Data-generation steps (10 / 20 / 30 / 96 / 108) are append-only: re-running adds what is missing and never
  overwrites existing prompts, activations or QA pairs. Prompt ids are tied to activation file names.
- Long-running GPU scripts accept `--resume <run dir>` and `--emit-run-dir <file>` (writes the run dir path).
- `tests/` run offline with tiny fake models (`pytest -q tests`).
