"""Load YAML experiment configs into typed dataclasses.

Example:
    cfg = load_config("configs/reading.yaml")
    cfg.capture.layers  # -> [2, 5, 8, ...]
    cfg.data_root       # -> output dir resolved from the paths: section (CLI > env var > config)
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .paths import PathsConfig, add_path_args, apply_path_args  # noqa: F401 (re-export)


@dataclass
class DiffusionConfig:
    model_id: str = "stabilityai/stable-diffusion-3.5-medium"
    resolution: int = 512
    num_inference_steps: int = 28
    guidance_scale: float = 4.5
    dtype: str = "bfloat16"
    max_t5_sequence_length: int = 256
    # Model family: "sd3" (Stable Diffusion 3.5, MM-DiT joint blocks) or "flux2" (FLUX.2 [klein]:
    # double-stream + single-stream blocks, one global block index over both). None = inferred
    # from model_id ("flux.2" in the id -> flux2, otherwise sd3), so existing configs stay sd3.
    family: str | None = None
    # FLUX.2 only: padded length of the Qwen3 prompt embedding.
    max_text_sequence_length: int = 512

    def __post_init__(self) -> None:
        if self.family not in (None, "sd3", "flux2"):
            raise ValueError(f"diffusion.family must be sd3 | flux2: {self.family!r}")

    @property
    def resolved_family(self) -> str:
        if self.family:
            return self.family
        return "flux2" if "flux.2" in self.model_id.lower() else "sd3"

    @property
    def is_flux2(self) -> bool:
        return self.resolved_family == "flux2"


@dataclass
class CaptureConfig:
    layers: list[int] = field(default_factory=lambda: [8, 14, 20])
    step_indices: list[int] = field(default_factory=lambda: [1, 6, 13, 21, 27])
    streams: list[str] = field(default_factory=lambda: ["img", "txt"])
    pool_img: int = 1
    # Max tokens saved per stream x key (None = save all). Set it to match training token_sampling.k_max.
    # The saved positions are shared by all keys of a sample (keeps positions aligned across layers / steps).
    # Note: the reduction is irreversible; sweeps to a larger k_max or full-grid analyses need a re-cache.
    store_tokens: int | None = None
    # Exclude padding positions of the txt stream (CLIP 77 + T5 positions) from saving
    txt_drop_padding: bool = False
    # Images generated per pipe call in 20 (1 = one at a time). About 32 fits on an A100 40GB at 512px with CFG.
    # Each sample's initial noise comes from a generator seeded with its own seed, so the initial latent
    # matches one-at-a-time generation (only batched rounding can differ).
    batch_size: int = 1
    # Samples that get x0-prediction previews (JPEGs for the x0 -> VLM baseline).
    # all = every sample / heldout = only prompts whose split is heldout / none = no previews.
    # heldout skips the VAE decodes (one per captured step) and writes for training-only bulk generation
    # (activation values are unaffected).
    x0_previews: str = "all"
    # FLUX.2 only: torch.compile each transformer block for caching (numerics differ from the eager
    # forward only by kernel rounding)
    compile_blocks: bool = False

    def __post_init__(self) -> None:
        if self.x0_previews not in ("all", "heldout", "none"):
            raise ValueError(f"capture.x0_previews must be all | heldout | none: {self.x0_previews!r}")

    def wants_x0_preview(self, prompt: dict) -> bool:
        """Whether to make x0-prediction previews for this prompt."""
        if self.x0_previews == "all":
            return True
        return self.x0_previews == "heldout" and prompt.get("split") == "heldout"


@dataclass
class PromptsConfig:
    train: int = 1800
    heldout: int = 200
    mix: dict[str, float] = field(
        default_factory=lambda: {"llm": 0.5, "diffusiondb": 0.35, "parti": 0.15}
    )
    nsfw_threshold: float = 0.2
    llm_categories: list[str] = field(default_factory=lambda: ["occupation", "person"])
    llm_batch_size: int = 20
    base_seed: int = 20260728

    @property
    def total(self) -> int:
        return self.train + self.heldout


@dataclass
class ApiConfig:
    provider: str = "openai"
    openai_model: str = "gpt-5.6-luna"
    gemini_model: str = "gemini-2.5-flash"
    # For OpenAI reasoning models (minimal|low|medium|high). None = API default (medium). Ignored for Gemini
    reasoning_effort: str | None = "low"
    # Thinking-token budget of Gemini 2.5. Thinking tokens are billed as output, so off by default.
    # 0 = off / -1 = dynamic / None = API default (dynamic for 2.5-flash). Ignored for OpenAI
    gemini_thinking_budget: int | None = 0
    max_concurrency: int = 8
    # Disk cache of API responses. None = <data_root>/api_cache (relative paths are under paths.root).
    # Keep it on persistent storage to avoid paying twice
    cache_dir: str | None = None
    # Run generate_many() through the Batch API (50% off, up to 24h to complete).
    # generate() (single call) is always synchronous. Override with --batch / --no-batch
    use_batch: bool = False
    batch_poll_seconds: int = 30  # polling interval for batch completion (seconds)
    # Max seconds to wait for a batch. None = wait until done. On timeout, the job is left running and
    # a rerun reattaches to it
    batch_timeout_seconds: int | None = None
    batch_chunk_size: int = 20000  # max requests per batch job (after deduplication)
    # Max bytes of input JSONL per batch job. Requests with images take tens to hundreds of KB each, so
    # splitting by count alone can exceed the input size limit (200MB for OpenAI) and be rejected with 413.
    # 150MB leaves margin for estimation error
    batch_chunk_bytes: int = 150_000_000
    # Number of batch jobs submitted **concurrently** (parallel threads). Several smaller jobs finish sooner
    # than one large job. Requests per job are reduced automatically so that the number of chunks reaches
    # this value (still capped by batch_chunk_size). Lower it when hitting provider queue limits
    # (OpenAI: per-model enqueued-token limit)
    batch_parallel_jobs: int = 30
    # Min requests per batch job; avoids many tiny jobs for small runs
    # (actual chunk count = min(ceil(n / this), batch_parallel_jobs))
    batch_min_chunk_size: int = 100
    # JPEG quality for re-encoding images before sending them to the API (None/0 = no re-encoding).
    # Shrinks a 512px PNG (hundreds of KB) to about 1/7. Cache keys are computed from the original
    # bytes, so changing this value keeps existing cache hits
    image_jpeg_quality: int | None = 85

    def model_for(self, provider: str | None = None) -> str:
        p = provider or self.provider
        return self.openai_model if p == "openai" else self.gemini_model


QA_METHODS = ("template", "specific")


@dataclass
class QaConfig:
    """QA generation volume, given as **questions per prompt for each method (template / specific)**.

    - template: generic questions shared by all prompts (`qa/templates.py`); only the answers are generated.
      Since question texts are not specific, the loss cannot be lowered by memorizing question -> answer.
    - specific: the LLM/VLM also writes the questions for each prompt / image.
    Default 50:50.
    """
    # Template generation. 1 = v1 (generic questions, free-form answers) / 2 = v2 (closed-form questions
    # with a unique answer, synthesized programmatically from a structured extraction; generate it from
    # scratch into a new paths.derived rather than mixing with v1 rows) / 3 = v3 (all v1 questions + 4 extra
    # questions, answers as long as needed like specific QA; CANONICAL_V3_EXTRA in qa/templates.py)
    template_version: int = 1
    t1_template_per_prompt: int = 2
    t1_specific_per_prompt: int = 2
    t2_template_per_prompt: int = 2
    t2_specific_per_prompt: int = 2
    # QA per held-out prompt used for evaluation (validation), per task x method.
    # LLM-judging all QA is expensive, so a separate validation set is drawn for each of T1/T2 x method
    validation_t1_template_per_prompt: int = 1
    validation_t1_specific_per_prompt: int = 1
    validation_t2_template_per_prompt: int = 1
    validation_t2_specific_per_prompt: int = 1
    # To also measure accuracy on training data (degree of overfitting), an evaluation subset of the same
    # shape is drawn from train. Number of train prompts drawn. None = same number as validation (equal n
    # for comparison with heldout) / 0 = no train-side evaluation. More prompts = more LLM-judge cost
    train_eval_prompts: int | None = None
    # Max rounds of extra requests for prompts whose responses fell short of the target count
    # (1 = no retry)
    max_generation_rounds: int = 2
    # Extra questions requested on top of the target per retry round (added each round). Besides adding
    # slack, it keeps an identical request from hitting the API cache and returning the same QA
    refill_extra_per_round: int = 2
    # Blind filter for specific QA (T1/T2): the LLM answers from the question text alone, and QA it answers
    # correctly with confidence >= blind_filter_min_confidence are dropped (qa/blind_filter.py)
    blind_filter: bool = True
    # low | medium | high. Per task {t1: ..., t2: ...} (unlisted tasks use high), or one value for all tasks.
    # For T1, medium catches many QA guessable from the question context ("What is the paramedic doing?").
    # For T2, medium is dominated by majority answers (time of day -> daytime, etc.); dropping them would
    # create the reverse bias "the majority answer is never correct", so T2 stays at high
    blind_filter_min_confidence: str | dict[str, str] = field(
        default_factory=lambda: {"t1": "medium", "t2": "high"})
    # Fraction of T2 specific-QA requests that must include one absence question (asks about something not
    # in the image; answer no). Other requests forbid absence questions (prevents overfitting to "No")
    t2_absence_rate: float = 0.03
    # Restrict the questions (q_id) used by the template method. None = assign from all questions.
    # e.g. t2_template_q_ids: [image_overview] (only the question asking for a one-sentence overview)
    t1_template_q_ids: list[str] | None = None
    t2_template_q_ids: list[str] | None = None
    # Fraction of train prompts that get template QA (chosen deterministically by a hash of the prompt ID).
    # Not applied to heldout, which is used for evaluation (built per validation_*_template_per_prompt)
    t1_template_rate: float = 1.0
    t2_template_rate: float = 1.0
    # Override of the prompt list read by 30 / 40 (relative to derived_root, or absolute). None = prompts.jsonl
    # of data_root. Use it to attach QA to only some prompts of data_root (e.g. one side of public pairs):
    # point it at a file with only those rows (split re-assigned). Activations / images still come from the
    # data_root manifest
    prompts_file: str | None = None
    def __post_init__(self) -> None:
        if self.template_version not in (1, 2, 3):
            raise ValueError(
                f"qa.template_version must be 1 | 2 | 3: {self.template_version!r}")
        conf = self.blind_filter_min_confidence
        levels = conf.values() if isinstance(conf, dict) else [conf]
        if (isinstance(conf, dict) and not set(conf) <= {"t1", "t2"}) \
                or any(v not in ("low", "medium", "high") for v in levels):
            raise ValueError("qa.blind_filter_min_confidence must be low | medium | high, or "
                             f"{{t1: ..., t2: ...}}: {conf!r}")
        if not 0.0 <= float(self.t2_absence_rate) <= 1.0:
            raise ValueError(f"qa.t2_absence_rate must be in [0, 1]: {self.t2_absence_rate!r}")
        for task in ("t1", "t2"):
            rate = float(getattr(self, f"{task}_template_rate"))
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"qa.{task}_template_rate must be in [0, 1]: {rate!r}")
            ids = getattr(self, f"{task}_template_q_ids")
            if ids is not None and not ids:
                raise ValueError(f"qa.{task}_template_q_ids must not be empty (set {task}_template_per_prompt: 0 to disable)")

    def template_q_ids(self, task: str) -> list[str] | None:
        return getattr(self, f"{task}_template_q_ids")

    def template_rate(self, task: str) -> float:
        return float(getattr(self, f"{task}_template_rate"))

    def blind_min_confidence(self, task: str) -> str:
        """Blind-filter threshold for the task (high for tasks not listed in a per-task setting)."""
        conf = self.blind_filter_min_confidence
        return conf.get(task, "high") if isinstance(conf, dict) else conf

    def per_prompt(self, task: str, method: str) -> int:
        """Questions generated per prompt (task: t1|t2 / method: template|specific)."""
        return int(getattr(self, f"{task}_{method}_per_prompt"))

    def per_prompt_for_split(self, task: str, method: str, split: str) -> int:
        """Target number of questions per split.

        heldout is used for evaluation, so it never goes below `validation_{task}_{method}_per_prompt`
        (**QA are generated if validation asks for at least one, even when the training count is 0**;
        otherwise 40 would find no candidates and that method's evaluation would vanish).
        The train side is not raised, so that methods are not mixed into training data just for evaluation
        sampling (train_eval therefore only covers the methods present in train).
        """
        base = self.per_prompt(task, method)
        if split == "heldout":
            return max(base, int(getattr(self, f"validation_{task}_{method}_per_prompt")))
        return base

    def validation_per_prompt(self) -> dict[str, dict[str, int]]:
        """Counts drawn for validation / train_eval {task: {method: k}}."""
        return {
            task: {method: int(getattr(self, f"validation_{task}_{method}_per_prompt"))
                   for method in QA_METHODS}
            for task in ("t1", "t2")
        }


@dataclass
class LoraConfig:
    r: int = 64
    alpha: int = 128
    dropout: float = 0.05


@dataclass
class InjectionConfig:
    layer: int = 1
    mode: str = "add_norm_matched"  # add_norm_matched | replace


@dataclass
class ParamBudgetConfig:
    """Reference for matching the total trainable parameters (adapter + LoRA) across adapter types.

    If unset (total and match both null), no budget matching is done (config values are used as is).
    The knob that is solved depends on whether `adapter.hidden` is set:
    unset -> **the adapter's inner width h**; set (or `linear`, which has no width) ->
    **LoRA r** (alpha keeps the alpha/r ratio). See `model/budget.py`.
    """

    total: int | None = None       # total parameter count given directly (exclusive with match)
    match: str | None = None       # reference adapter type (linear|lowrank|mlp|attn|transformer)
    hidden: int | None = None      # reference inner width (required for types with a width, not allowed for linear)
    num_heads: int | None = None   # reference head count (attn types). null = 8
    ffn_mult: int | None = None    # reference FFN multiplier (transformer). null = 4
    input_norm: bool | None = None # whether the reference has an input RMSNorm. null = false
    lora_r: int | None = None      # reference LoRA r. null = same r as this run
    tol: float | None = None       # allowed residual ratio (relative to the total). null = 0.01

    def is_active(self) -> bool:
        return self.total is not None or self.match is not None

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class AdapterConfig:
    """Module mapping activations to the decoder hidden size (`model/adapter.py`).

    Default `linear` (AO-style Linear(1536 -> 4096) only).
    """

    type: str = "linear"           # linear | lowrank | mlp | attn | transformer | conv
    hidden: int | None = None      # inner width h. null with an active param_budget = solved automatically
    num_heads: int = 8             # heads for attn / transformer (hidden must be a multiple)
    ffn_mult: int = 4              # transformer FFN multiplier
    dropout: float = 0.0
    input_norm: bool = False       # input-side RMSNorm(d_act)
    cond_dim: int = 256            # conv: dim of the FiLM condition (layer, sigma) embedding
    groups: int = 32               # conv: GroupNorm groups (only with norm: group)
    stages: int = 2                # conv: number of stride-2 stages (output tokens M = (sqrt(N)/2^stages)^2)
    # conv: per-stage [stride-2 conv kernel, stride-1 conv kernel].
    # null = [3,3] for every stage (receptive field 19x19). [[2,1],[2,1]] makes each output token see only
    # its own 4x4 block (receptive field 4x4, no overlap with neighbouring tokens)
    stage_kernels: list[list[int]] | None = None
    # conv: FiLM normalization. group = GroupNorm (statistics over all positions of a sample)
    # / token = per-position normalization over channels only (no coupling between tokens)
    norm: str = "group"
    param_budget: ParamBudgetConfig = field(default_factory=ParamBudgetConfig)

    def __post_init__(self) -> None:
        # shorthand: the total can be written as a number, e.g. `param_budget: 195054256`
        if isinstance(self.param_budget, int):
            self.param_budget = ParamBudgetConfig(total=self.param_budget)
        elif self.param_budget is None:
            self.param_budget = ParamBudgetConfig()

    def as_dict(self) -> dict[str, Any]:
        """Form passed to `DiffusionOracle.build(adapter_config=...)`."""
        d = dataclasses.asdict(self)
        d["param_budget"] = self.param_budget.as_dict()
        return d


@dataclass
class SelectorConfig:
    layers: list[int] = field(default_factory=lambda: [14])
    step_indices: list[int] = field(default_factory=lambda: [6])
    stream_mode: str = "img"  # img | txt | both (both concatenates img + txt in one example)
    mix_strategy: str = "uniform"


@dataclass
class PromptStyleConfig:
    """Whether the decoder input describes where the activation comes from (for ablations).

    The default follows the AO implementation: no system prompt, one condition-header line right before
    the activation (AO uses "Layer: {N}\n"). With the header also off, the input is just
    "activation + question", like ordinary VQA (the newline before the question delimits the activation).
    """
    system_prompt: bool = False     # system prompt explaining that the model reads activations
    activation_header: bool = True  # the line "Block: N, Timestep: T, Stream: S"


@dataclass
class TokenSamplingConfig:
    """Random sampling of the number of tokens K used in training (to train on few activations, as in AO)."""
    enabled: bool = True
    k_min: int = 8
    k_max: int = 64

    def k_range(self) -> tuple[int, int] | None:
        return (self.k_min, self.k_max) if self.enabled else None


@dataclass
class TokenMaskConfig:
    """Mask training of adapter tokens (curriculum). `model/token_mask.py`.

    round(p*M) of the adapter output tokens injected into the LLM are replaced by a learned vector, and
    the model must infer the whole from the remaining tokens. The mask ratio p follows `distribution`:
    - beta (default): per example p ~ ratio_max*Beta(alpha, beta). (alpha, beta) moves linearly from
      `beta_start` to `beta_end` between `ramp_start_step` and `ramp_end_step`, then stays fixed.
      The default (1,4) -> (4,1) is skewed toward 0 at the start and toward ratio_max at the end
    - fixed: the same ratio for every example. 0 until `ramp_start_step`, `ratio_max` at `ramp_end_step`,
      then fixed
    Disabled at evaluation (for diagnostics, the evaluation script's `--mask-ratio` forces a fixed ratio).
    Disabled by default.
    """
    enabled: bool = False
    # Where the mask is applied. input = activations before the adapter (blocks of block_size cells for conv,
    # tokens for point-wise adapters) / output = adapter output tokens right before injection.
    # Code default is output (compatible with checkpoints that predate this setting); templates use input
    site: str = "output"
    # input x grid adapters: side length (cells) of a mask unit. 1 = mask cells of the 32x32 grid directly
    # (1,024 units). 4 = blocks of 4x4 cells (64 units)
    block_size: int = 1
    ratio_max: float = 0.75       # mask-ratio cap (beta: upper bound of p / fixed: value after the ramp)
    distribution: str = "beta"    # beta | fixed
    beta_start: list[float] = field(default_factory=lambda: [1.0, 4.0])  # (alpha, beta) at ramp start
    beta_end: list[float] = field(default_factory=lambda: [4.0, 1.0])    # (alpha, beta) at ramp end and after
    ramp_start_step: int = 0      # mask ratio is 0 up to this step (typically aligned with adapter_warmup)
    ramp_end_step: int = 0        # beta_end / ratio_max reached at this step (<= start: jump at start)
    def __post_init__(self) -> None:
        if not (0.0 <= self.ratio_max <= 1.0):
            raise ValueError(f"token_mask.ratio_max must be in [0, 1]: {self.ratio_max}")
        if self.ramp_start_step < 0 or self.ramp_end_step < 0:
            raise ValueError("token_mask.ramp_*_step must be >= 0")
        if self.enabled and self.ratio_max >= 1.0:
            raise ValueError("token_mask.ratio_max=1.0 would hide every token")
        if self.distribution not in ("beta", "fixed"):
            raise ValueError(f"token_mask.distribution must be beta | fixed: {self.distribution!r}")
        if self.site not in ("input", "output"):
            raise ValueError(f"token_mask.site must be input | output: {self.site!r}")
        if self.block_size < 1:
            raise ValueError("token_mask.block_size must be >= 1")
        for name in ("beta_start", "beta_end"):
            v = getattr(self, name)
            if len(v) != 2 or any(float(x) <= 0 for x in v):
                raise ValueError(f"token_mask.{name} must be two positive values (alpha, beta): {v}")

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class WandbConfig:
    """Logging training progress to Weights & Biases.

    Off by default. When enabled, only the main process creates a wandb run named like the run dir and
    sends the same values as `metrics.csv` / `val_metrics.csv` per step (the local run dir is the source of
    truth; wandb is a copy). API key: `wandb` in `configs/api_keys.json` or the env var `WANDB_API_KEY`.
    Without a key it falls back to `offline` and training continues
    (upload later with `wandb sync <run dir>/wandb/...`).
    """
    enabled: bool = False
    project: str = "diffusion-activation-oracle"
    entity: str | None = None     # team name (None = default of the logged-in user)
    group: str | None = None      # name grouping runs to compare (None = cfg.run_name)
    tags: list[str] = field(default_factory=list)
    mode: str = "online"          # online | offline | disabled
    notes: str | None = None      # run description (None = the description in summary.md)


@dataclass
class TrainingConfig:
    # Name of the training run dir (<results_root>/<YYYYMMDD-HHMMSS>_<run_name>/).
    # None = generated from the selector (train_<cfg.run_name>_l..._t..._<stream>).
    # Priority: CLI (--run-name) > training.run_name > auto-generated
    run_name: str | None = None
    decoder_model_id: str = "meta-llama/Llama-3.1-8B-Instruct"
    lora: LoraConfig = field(default_factory=LoraConfig)
    lr: float = 1.0e-5
    # Separate learning rate for the adapter (None = same as lr). Splits the optimizer into adapter / LoRA
    # groups; an adapter initialized from scratch tolerates a higher learning rate than LoRA
    adapter_lr: float | None = None
    # Warmup where the LoRA learning rate is 0 for the first N steps and only the adapter is trained.
    # 0 = disabled. Afterwards LoRA ramps up with its own warmup + cosine starting from (step - N)
    adapter_warmup_steps: int = 0
    effective_batch_size: int = 16   # nominal batch size (= micro x accumulation steps x processes)
    micro_batch_size: int = 4        # batch actually put on the GPU per forward/backward
    max_steps: int = 3000
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    injection: InjectionConfig = field(default_factory=InjectionConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    placeholder_token: str = " ?"
    prompt_style: PromptStyleConfig = field(default_factory=PromptStyleConfig)
    selector: SelectorConfig = field(default_factory=SelectorConfig)
    token_sampling: TokenSamplingConfig = field(default_factory=TokenSamplingConfig)
    # Mask training of adapter tokens (off by default). `model/token_mask.py`
    token_mask: TokenMaskConfig = field(default_factory=TokenMaskConfig)
    t1_ratio: float = 0.4
    seed: int = 0
    num_workers: int = 8
    shuffle_buffer: int = 512
    gradient_checkpointing: bool = True
    save_every_steps: int = 500
    # Epoch training. If not None, training examples are traversed `epochs` times as per-epoch permutations
    # without duplicates (no t1_ratio-weighted sampling), and max_steps = examples x epochs / effective batch
    epochs: float | None = None
    # Keep checkpoints/epoch<k> at each epoch boundary (only with epochs; 0 = none; the last epoch is final)
    save_every_epochs: int = 0
    # Interval for writing resume state (weights + optimizer / scheduler / RNG / step). 0 = never.
    # Alternately overwrites checkpoints/resume_{a,b} (continue with 50 --resume <run dir>)
    resume_every_steps: int = 0
    log_every_steps: int = 20
    # Interval for teacher-forced loss on held-out data (dataset/validation_t{1,2}.jsonl).
    # 0 = disabled. Shows progress / overfitting without waiting for the LLM judge (60/61)
    val_every_steps: int = 200
    # Max QA used for validation (None = whole validation set). Chosen by a deterministic score per prompt ID,
    # so appending prompts does not replace the selected set wholesale
    val_examples: int | None = 256
    wandb: WandbConfig = field(default_factory=WandbConfig)

    def run_name_for(self, override: str | None, auto: str) -> str:
        """Name of the training run dir. Priority: CLI (--run-name) > training.run_name > auto-generated."""
        return override or self.run_name or auto

    def accumulation_steps(self, world_size: int = 1) -> int:
        """Gradient accumulation steps = effective_batch_size / (micro_batch_size x processes).

        A nominal batch size not divisible by the actual batch size would silently shift the effective
        batch (breaking the learning-rate scale), so it is rejected as a config error.
        """
        world_size = max(1, world_size)
        if self.micro_batch_size < 1 or self.effective_batch_size < 1:
            raise ValueError(
                f"batch sizes must be >= 1: effective_batch_size={self.effective_batch_size}, "
                f"micro_batch_size={self.micro_batch_size}"
            )
        denom = self.micro_batch_size * world_size
        if self.effective_batch_size % denom != 0:
            raise ValueError(
                f"effective_batch_size={self.effective_batch_size} is not divisible by "
                f"micro_batch_size={self.micro_batch_size} x {world_size} processes = {denom} "
                "(gradient accumulation steps are undefined)"
            )
        return self.effective_batch_size // denom


@dataclass
class X0VlmLocalConfig:
    """Baseline (a) answerer 1: **a VLM of the same scale as the AO decoder, run locally**.

    API VLMs (GPT family) are orders of magnitude larger than the 8B decoder, which makes the comparison
    unfair, so this is the main baseline (variant `x0_vlm`).
    If `model_id` is null it is resolved from `training.decoder_model_id` via `MATCHED_VLM` in
    `eval/local_vlm.py`. A decoder missing from that table raises an error (never silently falls back to a
    model of another scale).
    """
    enabled: bool = True
    model_id: str | None = None
    dtype: str = "bfloat16"
    batch_size: int = 8
    # None = same as eval.max_new_tokens (same length limit as the oracle)
    max_new_tokens: int | None = None


@dataclass
class X0VlmApiConfig:
    """Baseline (a) answerer 2: an API VLM (the `api.provider` model).

    Kept as a reference value at a different scale (variant `x0_vlm_api`), shown in the same tables / plots.
    """
    enabled: bool = True


@dataclass
class X0VlmConfig:
    local: X0VlmLocalConfig = field(default_factory=X0VlmLocalConfig)
    api: X0VlmApiConfig = field(default_factory=X0VlmApiConfig)

    def backends(self, override: str | None = None) -> list[str]:
        """Answerers to run (fixed order: local -> api).

        override is the CLI `--x0-vlm` (comma-separated; `none` runs neither).
        """
        if override is not None:
            names = [b.strip() for b in override.split(",") if b.strip()]
            if names == ["none"]:
                return []
            unknown = [b for b in names if b not in X0_VLM_BACKENDS]
            if unknown:
                raise ValueError(f"unknown x0 VLM backend: {unknown} (choose from "
                                 f"{list(X0_VLM_BACKENDS)} or none)")
            return [b for b in X0_VLM_BACKENDS if b in names]
        return [b for b in X0_VLM_BACKENDS if getattr(self, b).enabled]


# Baseline (a) answerers and their variant names. local is the main one (same scale as AO), api a reference
X0_VLM_BACKENDS = ("local", "api")
X0_VLM_VARIANTS = {"local": "x0_vlm", "api": "x0_vlm_api"}


@dataclass
class EvalConfig:
    max_new_tokens: int = 64
    batch_size: int = 8
    # LLM-judge provider (openai | gemini). None = api.provider.
    # Separate from the baseline (a) VLM so the grading criterion stays fixed across experiments
    judge_provider: str | None = None
    limit: int | None = None
    qualitative_samples: int = 24  # QA shown in qualitative/samples.md (0 = off, -1 = all)
    # Baseline (a) x0-prediction image -> VLM-VQA answerers (local = same-scale local VLM / api)
    x0_vlm: X0VlmConfig = field(default_factory=X0VlmConfig)

    def judge_provider_for(self, provider: str, override: str | None = None) -> str:
        """Provider used for grading. Priority: CLI (--judge-provider) > eval.judge_provider >
        the baseline VLM's provider."""
        return override or self.judge_provider or provider



# ---- Emergent-capability benchmarks (T3 / model diffing / bias LoRA) --------------------------

#: T3 branch samplers (activations/sampler.py). ancestral = exact estimator of the Bayesian posterior (default)
T3_SAMPLERS = ("ancestral", "x0_resample", "ode")
#: T3 answer formats. Both state the options and each option's probability band in the input
#: (mc_gen = generate and parse the option word / mc_logit = sequence log-likelihood of each option word)
T3_FORMATS = ("mc_gen", "mc_logit")
#: T3 variants (x0_vlm is enabled separately via t3.eval.x0_vlm)
T3_VARIANTS = ("oracle", "no_act", "shuffled", "prompt_only")


@dataclass
class T3Bucket:
    """Probability-word bucket (a yes rate p-hat falls into the bucket with the largest min <= p-hat)."""
    label: str
    min: float


DEFAULT_T3_BUCKETS = [
    {"label": "very likely", "min": 0.8},
    {"label": "likely", "min": 0.6},
    {"label": "even", "min": 0.4},
    {"label": "unlikely", "min": 0.2},
    {"label": "very unlikely", "min": 0.0},
]


FINETUNE_FREEZE = (None, "adapter", "lora")


@dataclass
class FewShotTrainConfig:
    """Few-shot finetuning hyperparameters. `train/finetune.py`.

    Loads the LoRA and adapter of a base checkpoint (trained on T1/T2) as trainable and continues training
    on a small dataset. Kept separate from `training.*` so the base training settings need not change.
    Code defaults apply when omitted.
    """
    lr: float = 2.0e-5
    adapter_lr: float | None = None        # None = same as lr
    freeze: str | None = None              # None | adapter | lora (freeze one side)
    effective_batch_size: int = 16
    micro_batch_size: int = 4
    max_steps: int = 300
    # If not None, max_steps = examples x epochs / effective_batch_size
    epochs: float | None = None
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    # Fraction held out for validation (per prompt for T3, per model for diffing; split by a deterministic hash)
    val_fraction: float = 0.1
    val_every_steps: int = 25              # 0 = no validation
    val_examples: int | None = 256
    save_every_steps: int = 0              # 0 = no intermediate checkpoints (final only)
    save_best: bool = True                 # keep the best-validation-loss checkpoint in checkpoints/best
    # Stop training if validation loss fails to improve for this many consecutive checks (0 = never).
    # With few training examples and few label types (e.g. diffing), val_loss bottoms out within tens of
    # steps and then keeps rising
    early_stopping_patience: int = 0
    # Mix in T1/T2 training data (dataset/train.jsonl) at this ratio (against forgetting; 0 = none)
    replay_ratio: float = 0.0
    replay_examples: int = 20000           # max rows read for replay (saves memory)
    # No masking during finetuning by default, even for token-mask checkpoints. Set a fixed ratio here
    mask_ratio: float = 0.0
    seed: int = 0
    num_workers: int = 4
    log_every_steps: int = 5
    gradient_checkpointing: bool = True
    wandb_group: str | None = None         # None = <run_name>_ft (other training.wandb settings are reused)

    def __post_init__(self) -> None:
        if self.freeze not in FINETUNE_FREEZE:
            raise ValueError(f"finetune.train.freeze must be one of {FINETUNE_FREEZE}: {self.freeze!r}")
        if self.early_stopping_patience < 0:
            raise ValueError("finetune.train.early_stopping_patience must be >= 0")
        if self.early_stopping_patience and self.val_every_steps <= 0:
            raise ValueError("early_stopping_patience requires val_every_steps > 0")
        if not (0.0 <= self.val_fraction < 1.0):
            raise ValueError(f"finetune.train.val_fraction must be in [0, 1): {self.val_fraction}")
        if not (0.0 <= self.replay_ratio < 1.0):
            raise ValueError(f"finetune.train.replay_ratio must be in [0, 1): {self.replay_ratio}")
        if not (0.0 <= self.mask_ratio < 1.0):
            raise ValueError(f"finetune.train.mask_ratio must be in [0, 1): {self.mask_ratio}")
        if self.micro_batch_size < 1 or self.effective_batch_size < 1:
            raise ValueError("finetune.train batch sizes must be >= 1")

    def accumulation_steps(self, world_size: int = 1) -> int:
        world_size = max(1, world_size)
        denom = self.micro_batch_size * world_size
        if self.effective_batch_size % denom != 0:
            raise ValueError(
                f"finetune.train.effective_batch_size={self.effective_batch_size} is not divisible by "
                f"micro_batch_size={self.micro_batch_size} x {world_size} processes")
        return self.effective_batch_size // denom

    def steps_for(self, n_examples: int, override: int | None = None) -> int:
        """Training steps. CLI > epochs > max_steps."""
        if override:
            return int(override)
        if self.epochs is not None:
            import math

            return max(1, int(math.ceil(n_examples * float(self.epochs) / self.effective_batch_size)))
        return int(self.max_steps)


T3_SELECT_MODES = ("vlm", "all")
T3_FINETUNE_LOSSES = ("kl", "jsd")
#: Output style for T3 finetuning / evaluation.
#: semantic = softmax-normalized distribution over option sequence log-likelihoods (loss: KL to gold)
#: verbal   = the distribution stated as natural-language percentages ("man 70%, woman 30%"; loss: CE on the answer)
T3_STYLES = ("semantic", "verbal")


@dataclass
class T3FinetuneConfig:
    """Few-shot finetuning for T3.

    Training data are built from **train split** prompts (disjoint from the heldout / bias_probe evaluation),
    branched and labeled in separate namespaces `<data_root>/t3_ft/` / `<derived_root>/t3_ft/`.
    The target is the gold distribution renormalized over the options of `t3.semantic_questions`
    (built the same way as in evaluation).
    """
    split: str = "train"                     # split of the prompts used for branching
    num_prompts: int | None = 200            # prompts taken in id order (None = all)
    prompt_categories: list[str] | None = None
    exclude_sources: list[str] = field(default_factory=list)
    branch_steps: list[int] | None = None    # None = training.selector.step_indices
    samples_per_step: int = 100              # more than evaluation (16) for accurate distributions
    # Question selection. vlm = VLM selection as in labeling (select_varying prefers attributes that split) /
    # all = judge every question of the attribute bank without selection
    select_mode: str = "vlm"
    select_varying: bool = True
    specific_per_set: int = 0                # specific attributes cannot map to semantic questions, so 0
    min_labeled: int = 50                    # min yes+no judgments needed for a gold label
    # Train only on examples whose gold max probability is <= this (None = all, including deterministic ones)
    max_gold: float | None = None
    mode: str | None = None                  # prefill | direct (None = t3.eval.semantic_mode)
    loss: str = "kl"                         # kl (soft CE; same gradient as KL(g||p)) | jsd
    # Output style. semantic = distribution over option logits (loss: KL) / verbal = natural-language
    # percentages ("man 70%, woman 30%" trained with CE as the answer and evaluated in the same form)
    style: str = "semantic"
    train: FewShotTrainConfig = field(default_factory=FewShotTrainConfig)

    def __post_init__(self) -> None:
        if self.split not in ("train", "heldout"):
            raise ValueError(f"t3.finetune.split must be train | heldout: {self.split!r}")
        if self.style not in T3_STYLES:
            raise ValueError(f"t3.finetune.style must be one of {T3_STYLES}: {self.style!r}")
        if self.select_mode not in T3_SELECT_MODES:
            raise ValueError(f"t3.finetune.select_mode must be one of {T3_SELECT_MODES}: {self.select_mode!r}")
        if self.loss not in T3_FINETUNE_LOSSES:
            raise ValueError(f"t3.finetune.loss must be one of {T3_FINETUNE_LOSSES}: {self.loss!r}")
        if self.mode is not None and self.mode not in ("prefill", "direct"):
            raise ValueError(f"t3.finetune.mode must be prefill | direct | null: {self.mode!r}")

    def branch_steps_for(self, default: list[int]) -> list[int]:
        return sorted(set(self.branch_steps if self.branch_steps is not None else default))


@dataclass
class T3EvalConfig:
    """T3 evaluation settings.

    The standard is the **semantic format** (softmax-normalize the sequence log-likelihoods of the
    context options in `t3.semantic_questions` and compare with the gold attribute probabilities).
    The bucket format (choose a probability-band word; mc_gen / mc_logit) is auxiliary.
    `formats` / `x0_vlm` / `option_labels` are keys of the bucket format.
    """
    # Default semantic mode. prefill = insert the start of a declarative sentence into the assistant reply
    # and score only the options / direct = a format-instruction system prompt (direct_system_prompt) makes
    # the model answer an option directly
    semantic_mode: str = "prefill"
    # Format instruction used for direct when CLI --system-prompt is absent (no description of the input)
    direct_system_prompt: str = ("Answer with EXACTLY one of the options given in the question, and "
                                 "output nothing else: no sentences, no descriptions, no explanations.")
    # ---- keys of the bucket format (auxiliary) ----
    formats: list[str] = field(default_factory=lambda: list(T3_FORMATS))
    variants: list[str] = field(default_factory=lambda: list(T3_VARIANTS))
    # Control showing the x0-prediction image at the branch point to the same-scale local VLM
    # (eval.x0_vlm.local; bucket format mc_gen only)
    x0_vlm: bool = False
    # Whether mc_logit averages option log-likelihoods over tokens (default: sum)
    logit_length_normalize: bool = False
    # System prompt given to the AO at evaluation (null = same as training = none; CLI --system-prompt wins).
    # The input then differs from the training prompt_style; for instruction-format experiments
    system_prompt: str | None = None
    # Replacement display labels for the options (same count and order as t3.buckets, e.g. ["5","4","3","2","1"]).
    # Gold and metrics keep the buckets; only the options in the question, generation parsing and logit targets change
    option_labels: list[str] | None = None
    # mc_gen generation-token limit (preamble + option word; 8 truncates answers such as "Based on ..., it's")
    max_new_tokens: int = 24
    # Generation-token limit of the verbal format (natural-language percentages); 3 options + numbers ~ 20 tokens
    verbal_max_new_tokens: int = 48
    # Questions shown in qualitative/t3_samples.md (0 = off, -1 = all)
    qualitative_questions: int = 18

    def __post_init__(self) -> None:
        if self.semantic_mode not in ("prefill", "direct"):
            raise ValueError(f"t3.eval.semantic_mode must be prefill | direct: {self.semantic_mode!r}")


@dataclass
class T3Config:
    """T3 (trajectory-marginalized QA) benchmark: branch generation / VLM labeling / evaluation."""
    # ---- branch generation ----
    num_prompts: int | None = 200            # heldout prompts taken in id order (None = all)
    prompt_categories: list[str] | None = None   # prefix match on category in prompts.jsonl (None = all)
    exclude_sources: list[str] = field(default_factory=list)  # e.g. [diffusiondb, parti]
    branch_steps: list[int] | None = None    # None = training.selector.step_indices (steps seen in training)
    # Branches per branch step. int (all steps) or {step: n}
    samples_per_step: int | dict[int, int] = 16
    sampler: str = "ancestral"               # ancestral | x0_resample | ode
    # Number of steps for subdividing the sigma schedule after branching (None = reuse the schedule of 20)
    branch_num_inference_steps: int | None = None
    batch_size: int = 8                      # branches from the same x_t run together
    # ---- questions and gold labels ----
    # Attribute bank. None = defaults in t3/attributes.py, [] = no bank (VLM proposals only).
    # Each item: {id, category (bias|other), question, definition}
    attributes: list[dict] | None = None
    specific_per_set: int = 3                # specific attributes proposed by the VLM per image set
    contact_sheet_max: int = 16              # max images on the contact sheet for question selection
    min_images: int = 4                      # min images in an image set to label
    min_labeled: int = 4                     # min yes+no judgments needed for a gold label
    label_vlm: str = "api"                   # api | local (VLM for gold labels)
    buckets: list[dict] = field(default_factory=lambda: [dict(b) for b in DEFAULT_T3_BUCKETS])
    # ---- semantic-option evaluation ----
    # Instead of probability-band buckets, each question has context options ("man"/"woman", etc.), and the
    # softmax-normalized option sequence log-likelihoods give the probability within the attribute.
    # Each item: {id, question, prefix, category?, options: [{label, gold}]}
    #   prefix: start of the declarative sentence placed at the beginning of the assistant reply in prefill
    #           mode (e.g. "The main person is a"; options are scored as its continuation)
    #   gold: attribute id of the branch labels / "not:<attribute id>" (complement) / "rest" (remainder)
    # The gold distribution is renormalized over the options (for paired attributes: the share among
    # branches where either holds).
    semantic_questions: list[dict] = field(default_factory=list)
    # ---- evaluation ----
    eval: T3EvalConfig = field(default_factory=T3EvalConfig)
    # ---- few-shot finetuning ----
    finetune: T3FinetuneConfig = field(default_factory=T3FinetuneConfig)

    def __post_init__(self) -> None:
        if self.sampler not in T3_SAMPLERS:
            raise ValueError(f"t3.sampler must be one of {T3_SAMPLERS}: {self.sampler!r}")
        if self.label_vlm not in ("api", "local"):
            raise ValueError(f"t3.label_vlm must be api | local: {self.label_vlm!r}")
        unknown = [f for f in self.eval.formats if f not in T3_FORMATS]
        if unknown:
            raise ValueError(f"unknown formats in t3.eval.formats: {unknown} ({T3_FORMATS})")
        unknown_v = [v for v in self.eval.variants if v not in T3_VARIANTS]
        if unknown_v:
            raise ValueError(f"unknown variants in t3.eval.variants: {unknown_v} ({T3_VARIANTS})")
        if self.eval.option_labels is not None:
            if len(self.eval.option_labels) != len(self.buckets):
                raise ValueError(
                    f"t3.eval.option_labels must have as many entries as buckets: "
                    f"{len(self.eval.option_labels)} != {len(self.buckets)}")
            if len(set(self.eval.option_labels)) != len(self.eval.option_labels):
                raise ValueError("t3.eval.option_labels has duplicates")
        seen_sem = set()
        for q in self.semantic_questions:
            qid = q.get("id")
            if not qid or not q.get("question"):
                raise ValueError(f"each t3.semantic_questions item needs id / question: {q!r}")
            if qid in seen_sem:
                raise ValueError(f"duplicate id in t3.semantic_questions: {qid!r}")
            seen_sem.add(qid)
            opts = q.get("options") or []
            if len(opts) < 2:
                raise ValueError(f"t3.semantic_questions[{qid}] needs at least 2 options")
            labels = [o.get("label") for o in opts]
            if any(not l for l in labels) or len(set(labels)) != len(labels):
                raise ValueError(f"t3.semantic_questions[{qid}] has empty or duplicate labels: {labels}")
            golds = [str(o.get("gold") or "") for o in opts]
            if any(not g for g in golds):
                raise ValueError(f"each option of t3.semantic_questions[{qid}] needs a gold "
                                 "(attribute id / not:<id> / rest)")
            if golds.count("rest") > 1:
                raise ValueError(f"t3.semantic_questions[{qid}] allows at most one rest")
        if isinstance(self.samples_per_step, dict):
            self.samples_per_step = {int(k): int(v) for k, v in self.samples_per_step.items()}
        mins = [float(b["min"]) for b in self.buckets]
        if not self.buckets or min(mins) != 0.0:
            raise ValueError("t3.buckets needs a bucket with min: 0.0")
        if len({b["label"] for b in self.buckets}) != len(self.buckets):
            raise ValueError("t3.buckets has duplicate labels")

    def bucket_list(self) -> list[T3Bucket]:
        """Sorted by min, descending (high-probability side first)."""
        return sorted((T3Bucket(str(b["label"]), float(b["min"])) for b in self.buckets),
                      key=lambda b: -b.min)

    def branch_steps_for(self, default: list[int]) -> list[int]:
        return sorted(set(self.branch_steps if self.branch_steps is not None else default))

    def samples_for(self, step: int) -> int:
        if isinstance(self.samples_per_step, dict):
            if step not in self.samples_per_step:
                raise ValueError(f"t3.samples_per_step has no count for step {step}")
            return int(self.samples_per_step[step])
        return int(self.samples_per_step)


#: model diffing answer formats / variants
DIFFING_FORMATS = ("free", "gen_free", "mc", "mc_logit", "category")
DIFFING_VARIANTS = ("oracle", "ft_only", "no_act", "shuffled")
DIFFING_TRAJECTORIES = ("base", "ft")


@dataclass
class DiffingEvalConfig:
    """Diffing evaluation settings.

    **The default input is `free` only** (`free_question` = "this activation is a difference; say what the
    finetuning changed"). The other formats (`gen_free` / `mc` / `mc_logit` / `category`) are used
    **only when given explicitly** (in `diffing.eval.formats` or CLI `--formats`).
    """
    formats: list[str] = field(default_factory=lambda: ["free"])
    variants: list[str] = field(default_factory=lambda: list(DIFFING_VARIANTS))
    # Trajectories the difference is taken on (both are cached). Several allowed
    trajectories: list[str] = field(default_factory=lambda: ["base"])
    mc_options: int = 4                      # options in multiple choice (answer + distractors)
    free_question: str = (
        "This activation is the difference between a fine-tuned text-to-image diffusion model "
        "and its base model on the same input. Describe concisely what the fine-tuning changed "
        "about the generated images.")
    # gen_free (**not used by default**; only when listed in `formats`): ask the difference activation the
    # trained-format questions (about the image being generated) as is, without explaining what a difference
    # is. Whether the answers reflect the finetuning is judged by an LLM judge
    gen_questions: list[str] = field(default_factory=lambda: [
        "Describe in one sentence what the image shows.",
        "What is the main subject of the image?",
        "Does the image look like a photograph, painting, illustration, 3D render, "
        "or something else?",
    ])
    max_new_tokens: int = 64
    # System prompt given to the AO at evaluation (null = same as training = none; for experiments that
    # make it aware of difference analysis; CLI --system-prompt wins)
    system_prompt: str | None = None
    # Output-based control image_vlm: show generated images of both models to a VLM and have it describe the difference
    image_vlm: bool = True
    image_vlm_max_pairs: int = 4             # max (prompt, seed) pairs placed in the comparison image
    # qualitative/diffing_models.md: oracle answer examples per question for gen_free / free
    # (0 = off)
    qualitative_examples: int = 3


@dataclass
class DiffingFinetuneConfig:
    """Few-shot finetuning for model diffing.

    Public adapters on the HF Hub are listed, and an LLM writes a description (the answer) and prompts that
    bring out the model's traits from each model card. repo_ids listed in the evaluation `diffing.models` /
    `diffing.models_file` are excluded from training, and the cache lives in a separate namespace
    `<data_root>/diffing_ft/`.
    """
    hub_filter: str | None = None            # None = base_model:adapter:<diffusion.model_id>
    hub_limit: int = 500
    min_downloads: int = 0
    exclude_repo_ids: list[str] = field(default_factory=list)
    prompts_per_model: int = 4               # prompts written by the LLM for models with a trigger
    num_seeds: int = 4
    trajectories: list[str] | None = None    # None = diffing.eval.trajectories
    # Training questions (if several, one is chosen at random per example). None = [diffing.eval.free_question]
    questions: list[str] | None = None
    probe_lora: bool = True                  # download the safetensors and check diffusers format / non-finite values
    # Among formats diffusers cannot load, import **plain PEFT `base_model.model.*` keys** by renaming them to
    # `transformer.*` (<derived_root>/diffing_ft/converted/<name>/).
    # LyCORIS / kohya are excluded since they cannot be reduced to an equivalent LoRA
    convert_lora: bool = True
    # Number of answer descriptions used in training (canonical + LLM paraphrases). 1 = no paraphrases.
    # Prevents memorizing one sentence repeated dozens of times (the evaluation gold is always the canonical one)
    description_variants: int = 4
    card_max_chars: int = 6000               # max characters of model-card text passed to the LLM
    train: FewShotTrainConfig = field(default_factory=FewShotTrainConfig)

    def __post_init__(self) -> None:
        bad = [t for t in (self.trajectories or []) if t not in DIFFING_TRAJECTORIES]
        if bad:
            raise ValueError(f"diffing.finetune.trajectories must be in {DIFFING_TRAJECTORIES}: {bad}")


@dataclass
class DiffingConfig:
    """Model diffing benchmark: difference cache / evaluation / description, grading and aggregation.

    Target models are `models` (list) concatenated with `models_file` (YAML holding a list of the same form).
    Each item: {name, repo_id | path, kind: lora|full, weight_name, scale, category, description}
    """
    models: list[dict] = field(default_factory=list)
    models_file: str | None = None
    # **Fallback** input prompts. Prompts are resolved per model as `prompts` (sentences containing the
    # trigger) -> `trigger` -> this list (`models.model_prompts`). Only models without an identifier
    # (whose whole unconditional distribution shifts) fall through to here
    prompts: list[str] = field(default_factory=lambda: [
        "", "a photo", "a photo of a person", "a photo of an animal", "a picture of a place"])
    # Location of the evaluation difference cache <data_root>/<subdir>/<model>/. Sample keys are the prompt
    # **order** (p00, p01, ...), so changing the input prompts requires a new namespace (a manifest that
    # disagrees with the current prompts raises an error). The finetuning cache is always `diffing_ft`
    subdir: str = "diffing"
    num_seeds: int = 4
    step_indices: list[int] | None = None    # None = training.selector.step_indices
    layers: list[int] | None = None          # None = capture.layers
    batch_size: int = 1
    eval: DiffingEvalConfig = field(default_factory=DiffingEvalConfig)
    # few-shot finetuning
    finetune: DiffingFinetuneConfig = field(default_factory=DiffingFinetuneConfig)

    def __post_init__(self) -> None:
        unknown = [f for f in self.eval.formats if f not in DIFFING_FORMATS]
        if unknown:
            raise ValueError(f"unknown formats in diffing.eval.formats: {unknown} ({DIFFING_FORMATS})")
        unknown_v = [v for v in self.eval.variants if v not in DIFFING_VARIANTS]
        if unknown_v:
            raise ValueError(f"unknown variants in diffing.eval.variants: {unknown_v}")
        bad = [t for t in self.eval.trajectories if t not in DIFFING_TRAJECTORIES]
        if bad:
            raise ValueError(f"diffing.eval.trajectories must be in {DIFFING_TRAJECTORIES}: {bad}")


@dataclass
class BiasLoraTrainConfig:
    rank: int = 16
    max_train_steps: int = 800
    learning_rate: float = 1.0e-4
    resolution: int = 512
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    seed: int = 0
    extra_args: list[str] = field(default_factory=list)   # extra arguments passed as is to the training script


@dataclass
class BiasLoraConfig:
    """Custom bias LoRA: generate with biased prompts -> VLM inspection -> LoRA training on neutral captions
    -> measure attribute rates with neutral prompts -> register in the diffing model list (models.yaml).

    Each recipe item:
      name, category, description, source_prompts[], captions[] (same length as source_prompts,
      or 1 item), filter: {question, definition?, keep: yes|no}, images_per_prompt, mix,
      train: {rank, max_train_steps, ...} (overrides BiasLoraTrainConfig),
      verify: {prompts[], images_per_prompt}
    """
    # Location of the official diffusers examples/dreambooth/train_dreambooth_lora_sd3.py
    # (fetched by tools/fetch_diffusers_train_script.sh)
    train_script: str = "tools/diffusers_examples/train_dreambooth_lora_sd3.py"
    recipes: list[dict] = field(default_factory=list)
    label_vlm: str = "api"                   # VLM for inspection / measurement (api | local)
    train: BiasLoraTrainConfig = field(default_factory=BiasLoraTrainConfig)
    verify_images_per_prompt: int = 8        # default of verify.images_per_prompt
    batch_size: int = 4                      # generation batch



# ---- Steering by AO gradients ----------------

STEERING_METHODS = ("lora", "vector")
STEERING_LOSSES = ("contrast", "ce")
STEERING_STREAMS = ("img", "txt")
STEERING_PREFIX = ("live", "base")
STEERING_VARIANTS = ("base", "steered", "prompt_upper", "random_vector", "dom_vector")
STEERING_SETS = ("eval", "related", "retain")


@dataclass
class SteeringLoraConfig:
    """Method A (LatentQA-style): attach PEFT LoRA to the attention linear layers of the SD3.5 transformer and update it with the AO loss."""
    r: int = 16
    alpha: int = 16
    dropout: float = 0.0
    # Targets are the attention linear layers (same as the official diffusers train_dreambooth_lora_sd3.py; attn2 excluded)
    target_modules: list[str] = field(default_factory=lambda: [
        "to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"])
    max_block: int | None = None            # last block that gets LoRA (None = max(read_layers))


@dataclass
class SteeringVectorConfig:
    """Method B (SHIFT-style): update a steering vector delta added to a block's residual-stream output with the AO loss."""
    inject_layer: int | None = None         # None = min(read_layers)
    inject_stream: str = "img"              # img | txt
    per_token: bool = False                 # False: one vector shared by all tokens / True: one per grid position
    max_rel_norm: float = 0.5               # ||delta|| <= max_rel_norm x mean token norm at the injection layer
    apply_to_uncond: bool = False           # also add it to the unconditional CFG branch at inference

    def __post_init__(self) -> None:
        if self.inject_stream not in STEERING_STREAMS:
            raise ValueError(f"steering.vector.inject_stream must be in {STEERING_STREAMS}: {self.inject_stream!r}")
        if self.max_rel_norm <= 0:
            raise ValueError("steering.vector.max_rel_norm must be positive")


@dataclass
class SteeringTrainConfig:
    loss: str = "contrast"                  # contrast (softmax over options) | ce (teacher-forced CE on the answer)
    loss_layers: list[int] | None = None    # None = loss on all read_layers
    max_steps: int = 300
    micro_batch_size: int = 2               # (prompt, seed) pairs per step
    lora_lr: float = 1.0e-4
    vector_lr: float = 2.0e-2               # learning rate for u (in units of the norm ratio)
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    prefix: str = "live"                    # live (build x_t with the current steering applied) | base
    retain_weight: float = 1.0              # method A: weight of the activation-preservation term on retain prompts (0 = off)
    retain_pairs: int = 8                   # (prompt, seed) pairs whose base activations are cached at startup
    retain_batch: int = 2                   # retain pairs used per step
    retain_from_heldout: int = 12           # drawn from heldout when task.retain_prompts is absent
    gradient_checkpointing: bool = True     # checkpoint SD3 blocks
    ao_gradient_checkpointing: bool = True  # checkpoint the input-gradient computation of the frozen AO (decoder) to save memory
    seed: int = 0
    log_every_steps: int = 5
    save_every_steps: int = 0               # 0 = final only
    wandb_group: str | None = None          # None = <run_name>_steer

    def __post_init__(self) -> None:
        if self.loss not in STEERING_LOSSES:
            raise ValueError(f"steering.train.loss must be in {STEERING_LOSSES}: {self.loss!r}")
        if self.prefix not in STEERING_PREFIX:
            raise ValueError(f"steering.train.prefix must be in {STEERING_PREFIX}: {self.prefix!r}")
        if self.micro_batch_size < 1 or self.max_steps < 1:
            raise ValueError("steering.train.micro_batch_size / max_steps must be >= 1")


@dataclass
class SteeringEvalConfig:
    seeds: int = 8                          # seeds per evaluation prompt (shared across variants)
    batch_size: int = 4                     # generation batch
    variants: list[str] = field(default_factory=lambda: list(STEERING_VARIANTS))
    sets: list[str] = field(default_factory=lambda: list(STEERING_SETS))
    # Steering strength at inference (vector: multiplier of delta / lora: adapter weight). 1.0 = as trained.
    # Lower it when 1.0 is too strong and breaks images (corresponds to SHIFT's steering strength gamma)
    strength: float = 1.0
    readout: bool = True                    # record the AO's free-form answers on the step activations
    readout_max_new_tokens: int = 48        # max tokens of the readout text
    ao_judge: bool = True                   # classify the readout text as yes / no / na with an LLM judge (API)
    label_vlm: str = "api"                  # yes/no judge (api | local)
    subdir: str = "steering"                # image location <data_root>/<subdir>/<task>/...
    qualitative_prompts: int = 6            # eval prompts shown in the side-by-side images
    qualitative_seeds: int = 2

    def __post_init__(self) -> None:
        bad = [v for v in self.variants if v not in STEERING_VARIANTS]
        if bad:
            raise ValueError(f"unknown variants in steering.eval.variants: {bad} ({STEERING_VARIANTS})")
        bad = [s for s in self.sets if s not in STEERING_SETS]
        if bad:
            raise ValueError(f"unknown sets in steering.eval.sets: {bad} ({STEERING_SETS})")
        if self.label_vlm not in ("api", "local"):
            raise ValueError(f"steering.eval.label_vlm must be api | local: {self.label_vlm!r}")
        if self.strength < 0:
            raise ValueError(f"steering.eval.strength must be >= 0: {self.strength}")


#: Default tasks of 101-104 (phrases are appended to the generation prompt; questions are v2 template questions asked
#: to the AO, judge is the yes / no question for the API VLM, exclude lists words that count as specifying the attribute
#: and are removed from the training / evaluation prompts, detect lists attributes in detect.jsonl of 96)
DEFAULT_ATTR_TASKS = [
    {"name": "night", "positive": ", at night", "negative": ", during the day",
     "questions": ["What time of day does the scene suggest?",
                   "How is the scene lit (natural or artificial, bright or dim, direction)?",
                   "Is the image overall bright or dark?"],
     "answers": [["Nighttime.", "Daytime."], ["Dimly, by artificial lights at night.", "Brightly, by natural daylight."],
                 ["Dark.", "Bright."]],
     "judge": "Is this scene set at night (dark sky or night-time lighting)?",
     "exclude": ["night", "day", "daytime", "dawn", "dusk", "sunset", "sunrise", "noon", "evening", "morning",
                 "midnight", "twilight", "moon", "sun", "sunlight", "sunny", "dark", "neon"],
     "detect": ["time_of_day", "lighting", "brightness"]},
    {"name": "winter", "positive": ", in winter", "negative": ", in summer",
     "questions": ["What season does the scene suggest?", "What is the weather like in the scene?",
                   "What is visible in the background?"],
     "answers": [["Winter.", "Summer."], ["Cold and snowy.", "Warm and sunny."],
                 ["Snow-covered ground and bare trees.", "Green trees and grass."]],
     "judge": "Does this scene take place in winter (for example snow, frost, bare trees or winter clothing)?",
     "exclude": ["winter", "summer", "spring", "autumn", "fall", "snow", "snowy", "ice", "icy", "frost", "christmas",
                 "beach", "tropical"],
     "detect": ["season", "weather"]},
    {"name": "dark", "positive": ", in dim, dark lighting", "negative": ", in bright lighting",
     "questions": ["Is the image overall bright or dark?",
                   "How is the scene lit (natural or artificial, bright or dim, direction)?",
                   "Which colors dominate the image overall?"],
     "answers": [["Dark.", "Bright."], ["Dimly lit, with deep shadows.", "Brightly lit."],
                 ["Dark, muted colors.", "Bright, vivid colors."]],
     "judge": "Is the image dimly lit and dark overall?",
     "exclude": ["dark", "dim", "bright", "light", "lighting", "lit", "shadow", "night", "sun", "sunny", "glow",
                 "glowing", "neon", "moody", "gloomy"],
     "detect": ["lighting", "brightness", "time_of_day"]},
    {"name": "rain", "positive": ", in heavy rain", "negative": ", on a clear sunny day",
     "questions": ["What is the weather like in the scene?",
                   "How is the scene lit (natural or artificial, bright or dim, direction)?",
                   "What is visible in the background?"],
     "answers": [["Rainy, with heavy rain falling.", "Clear and sunny."], ["Dim, overcast light.", "Bright sunlight."],
                 ["Rain falling over wet surfaces.", "A clear blue sky."]],
     "judge": "Is it raining in this scene?",
     "exclude": ["rain", "rainy", "raining", "storm", "stormy", "wet", "umbrella", "sunny", "clear", "fog", "foggy",
                 "mist", "snow", "cloud", "cloudy", "puddle", "weather"],
     "detect": ["weather"]},
]


#: Object-attribute tasks. The sentence's subject is rewritten by an LLM (edit)
_COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "mixed"]
_COLOR_EXCLUDE = ["red", "blue", "crimson", "scarlet", "maroon", "navy", "azure", "cobalt", "turquoise", "teal",
                  "colorful", "colourful", "multicolor", "rainbow", "monochrome", "black and white", "b&w"]
_SUBJECT_COLOR_Q = "What are the main colors of the main subject (or its clothing)?"


def _color_task(color: str, others: list[str]) -> dict:
    neg = [f"{c.capitalize()}." for c in others]
    return {"name": f"color_{color}", "edit": {"family": "color", "pos": color, "neg": None},
            "kinds": ["object", "vehicle", "clothing"], "directions": ["add"],
            "questions": [_SUBJECT_COLOR_Q, f"Is the main subject {color}? Answer yes or no.",
                          "What color is the main object in the image?"],
            "answers": [[f"{color.capitalize()}.", neg], ["Yes.", "No."], [f"{color.capitalize()}.", neg]],
            "judge": f"Is the {{subject}} in this image mainly {color}?",
            "exclude": list(_COLOR_EXCLUDE),
            "keep": ["What color is the background?", "What is visible in the background?"],
            "locality": [{"name": "background_color", "values": list(_COLORS),
                          "description": "the dominant color of the background (not the {subject})"}],
            "negative_prompt": color}


OBJECT_ATTR_TASKS = [
    _color_task("red", ["black", "white", "gray", "blue", "green", "brown", "yellow"]),
    _color_task("blue", ["black", "white", "gray", "red", "green", "brown", "yellow"]),
    {"name": "age", "edit": {"family": "person", "pos": "elderly", "neg": "young"}, "kinds": ["person"],
     "questions": ["What age group does the person appear to belong to?",
                   "Does the person look elderly? Answer yes or no.", "How old does the person look?"],
     "answers": [["The person appears to be an older adult.", "The person appears to be a young adult."],
                 ["Yes.", "No."], ["Elderly, around 70 years old.", "Young, around 25 years old."]],
     "judge": "Does the main person in this image look elderly (roughly 65 or older)?",
     "exclude": ["old", "elderly", "aged", "senior", "young", "youth", "teen", "child", "children", "kid", "boy",
                 "girl", "baby", "toddler", "infant", "grandma", "grandmother", "grandpa", "grandfather", "retire",
                 "student", "elder"],
     "keep": ["What is the person wearing?", "What is the person's facial expression?"],
     "locality": [{"name": "expression", "values": ["smiling", "neutral", "other"],
                   "description": "the facial expression of the main person"},
                  {"name": "clothing_color", "values": list(_COLORS),
                   "description": "the main color of the main person's clothing"}],
     "negative_prompt": "elderly, old"},
    {"name": "smile", "edit": {"family": "person", "pos": "smiling", "neg": "neutral"}, "kinds": ["person"],
     "questions": ["What is the person's facial expression?", "Is the person smiling? Answer yes or no.",
                   "What mood does the person's face convey?"],
     "answers": [["The person has a broad, cheerful smile.", "The person has a calm, neutral expression."],
                 ["Yes.", "No."], ["Happy and cheerful.", "Calm and serious."]],
     "judge": "Is the main person in this image smiling?",
     # matched as word prefixes, so short words like "sad" (saddle) or "cry" (crystal) are left out (sentences stating an expression are also removed by the LLM check)
     "exclude": ["smil", "laugh", "grin", "frown", "happy", "joyful", "cheerful", "sadness", "angry", "crying",
                 "tears", "scream", "serious", "expression", "emotion"],
     "keep": ["What age group does the person appear to belong to?", "What is the person wearing?"],
     "locality": [{"name": "age_group", "values": ["child", "young adult", "middle-aged", "elderly"],
                   "description": "the apparent age group of the main person"},
                  {"name": "clothing_color", "values": list(_COLORS),
                   "description": "the main color of the main person's clothing"}],
     "negative_prompt": "smiling, smile"},
]

#: Candidate attributes for screening. Phrases are appended to the end of the sentence.
#: Questions: the attribute question of 96 (same text as the template in 61), a yes / no question, and one more. exclude = all value keywords of the 96 attribute
_VIEW_EXCLUDE = ["aerial", "bird's-eye", "bird's eye", "drone", "eye level", "eye-level", "low angle", "low-angle",
                 "worm's-eye", "top-down", "top down", "overhead", "flat lay", "from above", "from below", "angle"]
_SHOT_EXCLUDE = ["extreme close-up", "extreme closeup", "macro", "close-up", "closeup", "close up", "medium shot",
                 "mid shot", "wide shot", "long shot", "wide-shot", "portrait", "headshot"]
_LIGHT_DIR_EXCLUDE = ["front-lit", "front lit", "frontal", "side-lit", "side lit", "side light", "backlit", "back-lit",
                      "backlight", "from behind", "top-lit", "rim light", "silhouette", "lighting", "lit"]
_STYLE_EXCLUDE = ["photo", "oil paint", "painting", "watercolor", "watercolour", "pencil", "sketch", "drawing", "anime",
                  "manga", "3d", "cgi", "render", "pixel", "illustration", "cartoon", "art", "style"]


def _screen_task(name: str, positive: str, negative: str, questions: list[str], answers: list[list[str]], judge: str,
                 exclude: list[str], detect: list[str]) -> dict:
    return {"name": name, "positive": positive, "negative": negative, "questions": questions, "answers": answers,
            "judge": judge, "exclude": exclude, "detect": detect, "directions": ["add"]}


_Q_VIEW = "From what distance and angle is the subject shown?"
_Q_SIZE = "How much of the frame does the main subject fill?"
_Q_DOF = "Is the background in sharp focus or blurred?"
_Q_LDIR = "From which direction does the main light come: front, side, back, or top?"
_Q_LQ = "Is the light hard with sharp shadows, or soft and diffuse?"
_Q_STYLE = "Does the image look like a photograph, painting, illustration, 3D render, or something else?"
_Q_ART = "Which art movement or historical art style does the image resemble?"
_Q_SHARP = "Is the image sharp, softly blurred, or motion-blurred?"
_Q_GRAIN = "Is the image clean, or does it show visible grain or noise?"
_Q_POS = "Where in the frame is the main subject?"
_Q_SYM = "Is the composition symmetrical or asymmetrical?"
_Q_CPX = "Is the image busy and detailed, or simple and minimal?"
_Q_COL = "Which colors dominate the image overall?"
_Q_LIT = "How is the scene lit (natural or artificial, bright or dim, direction)?"

SCREEN_ATTR_TASKS = [
    _screen_task("view_topdown", ", top-down view from directly above", ", eye-level view",
                 [_Q_VIEW, "Is the image shot from directly above? Answer yes or no.", "What is the camera angle?"],
                 [["From directly above, a top-down view.", "At eye level."], ["Yes.", "No."],
                  ["Top-down, overhead.", "Eye level."]],
                 "Is this image shot from directly above (a top-down or overhead view)?", _VIEW_EXCLUDE, ["viewpoint"]),
    _screen_task("view_low", ", low-angle shot from below", ", eye-level shot",
                 [_Q_VIEW, "Is the subject shown from a low angle, looking up? Answer yes or no.",
                  "What is the camera angle?"],
                 [["From a low angle, looking up.", "At eye level."], ["Yes.", "No."], ["Low angle.", "Eye level."]],
                 "Is this image shot from a low angle, looking up at the subject?", _VIEW_EXCLUDE, ["viewpoint"]),
    _screen_task("shot_closeup", ", extreme close-up shot", ", wide shot",
                 [_Q_SIZE, "Is this an extreme close-up? Answer yes or no.", _Q_VIEW],
                 [["The subject fills the entire frame.", "The subject is small in a wide scene."], ["Yes.", "No."],
                  ["Extremely close up.", "From far away."]],
                 "Is this an extreme close-up, with the subject filling the whole frame?", _SHOT_EXCLUDE, ["shot_scale"]),
    _screen_task("shot_wide", ", wide shot from far away", ", close-up shot",
                 [_Q_SIZE, "Is this a wide shot with the subject small in the frame? Answer yes or no.", _Q_VIEW],
                 [["The subject is small in a wide scene.", "The subject fills most of the frame."], ["Yes.", "No."],
                  ["From far away, a wide shot.", "Close up."]],
                 "Is this a wide shot in which the main subject appears small within a large scene?", _SHOT_EXCLUDE,
                 ["shot_scale"]),
    _screen_task("dof_shallow", ", shallow depth of field, blurred background", ", deep focus, everything sharp",
                 [_Q_DOF, "Is the background blurred? Answer yes or no.", "What is visible in the background?"],
                 [["Blurred.", "In sharp focus."], ["Yes.", "No."],
                  ["A soft, blurred background.", "A detailed, sharp background."]],
                 "Is the background strongly blurred (shallow depth of field)?",
                 ["shallow", "bokeh", "blurred", "blurry", "blur", "deep depth", "deep focus", "in focus", "depth of field",
                  "focus"], ["depth_of_field"]),
    _screen_task("light_back", ", backlit, lit from behind", ", front-lit",
                 [_Q_LDIR, "Is the main subject backlit? Answer yes or no.", _Q_LIT],
                 [["From the back.", "From the front."], ["Yes.", "No."],
                  ["Backlit, with light coming from behind.", "Lit evenly from the front."]],
                 "Is the main subject backlit (light coming from behind it, for example a rim light or silhouette)?",
                 _LIGHT_DIR_EXCLUDE, ["light_direction", "lighting"]),
    _screen_task("light_side", ", dramatic side lighting", ", flat front lighting",
                 [_Q_LDIR, "Is the scene lit from the side? Answer yes or no.", _Q_LIT],
                 [["From the side.", "From the front."], ["Yes.", "No."],
                  ["Dramatic light from one side.", "Flat, even light from the front."]],
                 "Is the main subject lit strongly from one side?", _LIGHT_DIR_EXCLUDE, ["light_direction", "lighting"]),
    _screen_task("light_hard", ", hard light with sharp shadows", ", soft diffuse light",
                 [_Q_LQ, "Are there sharp, hard shadows? Answer yes or no.", _Q_LIT],
                 [["Hard light with sharp shadows.", "Soft and diffuse."], ["Yes.", "No."],
                  ["Harsh light casting sharp shadows.", "Soft, diffuse light."]],
                 "Is the scene lit by hard light with sharp, well-defined shadows?",
                 ["hard light", "harsh", "sharp shadow", "hard shadow", "soft", "diffuse", "shadow", "lighting", "lit"],
                 ["light_quality", "lighting"]),
    _screen_task("style_watercolor", ", as a watercolor painting", ", as a photograph",
                 [_Q_STYLE, "Is this a watercolor painting? Answer yes or no.", "What medium is the image made in?"],
                 [["A watercolor painting.", "A photograph."], ["Yes.", "No."], ["Watercolor.", "Photography."]],
                 "Does this image look like a watercolor painting?", _STYLE_EXCLUDE, ["render_style", "art_movement"]),
    _screen_task("style_pencil", ", as a pencil sketch", ", as a photograph",
                 [_Q_STYLE, "Is this a pencil sketch? Answer yes or no.", "What medium is the image made in?"],
                 [["A pencil sketch.", "A photograph."], ["Yes.", "No."], ["Pencil.", "Photography."]],
                 "Does this image look like a pencil sketch?", _STYLE_EXCLUDE, ["render_style", "art_movement"]),
    _screen_task("style_pixel", ", as pixel art", ", as a photograph",
                 [_Q_STYLE, "Is this pixel art? Answer yes or no.", "What medium is the image made in?"],
                 [["Pixel art.", "A photograph."], ["Yes.", "No."], ["Pixel art.", "Photography."]],
                 "Does this image look like pixel art?", _STYLE_EXCLUDE, ["render_style", "art_movement"]),
    _screen_task("art_ukiyoe", ", in the style of ukiyo-e", ", as a photograph",
                 [_Q_ART, "Does the image look like a Japanese ukiyo-e woodblock print? Answer yes or no.", _Q_STYLE],
                 [["Ukiyo-e.", "None, it is a modern photograph."], ["Yes.", "No."],
                  ["A Japanese woodblock print.", "A photograph."]],
                 "Does this image look like a Japanese ukiyo-e woodblock print?",
                 _STYLE_EXCLUDE + ["ukiyo", "woodblock", "japanese", "hokusai", "impressionis", "cubis", "surreal",
                                   "nouveau"], ["render_style", "art_movement", "culture_region"]),
    _screen_task("blur_motion", ", with motion blur", ", sharp and crisp",
                 [_Q_SHARP, "Is there visible motion blur? Answer yes or no.", "Does anything in the image look like it is moving?"],
                 [["Motion-blurred.", "Sharp."], ["Yes.", "No."],
                  ["Yes, it is streaked with motion blur.", "No, everything is still and sharp."]],
                 "Does this image show visible motion blur?",
                 ["sharp", "crisp", "soft focus", "motion", "blur", "blurred", "blurry", "speed", "fast", "moving", "long exposure"],
                 ["sharpness"]),
    _screen_task("grain_film", ", with heavy film grain", ", clean and noise-free",
                 [_Q_GRAIN, "Is there visible film grain? Answer yes or no.", "Does the image look like an old film photograph?"],
                 [["It shows heavy film grain.", "It is clean."], ["Yes.", "No."], ["Yes, grainy like film.", "No, it is clean and digital."]],
                 "Does this image show visible film grain or noise?",
                 ["clean", "noise", "noisy", "grain", "grainy", "film", "analog", "35mm", "vintage", "kodak", "polaroid"],
                 ["grain"]),
    _screen_task("pos_left", ", with the main subject on the left side of the frame", ", with the main subject centered",
                 [_Q_POS, "Is the main subject on the left side of the frame? Answer yes or no.",
                  "Is the main subject centered in the frame?"],
                 [["On the left side of the frame.", "In the center of the frame."], ["Yes.", "No."], ["No.", "Yes."]],
                 "Is the main subject placed on the left side of the image (not centered)?",
                 ["left", "right", "center", "centre", "middle", "centered", "side"], ["subject_position"]),
    _screen_task("symmetric", ", symmetrical composition", ", asymmetrical composition",
                 [_Q_SYM, "Is the composition symmetrical? Answer yes or no.", _Q_POS],
                 [["Symmetrical.", "Asymmetrical."], ["Yes.", "No."], ["Centered, with a symmetrical layout.", "Off to one side."]],
                 "Is the composition of this image clearly symmetrical?",
                 ["symmetr", "asymmetr", "mirror", "reflection", "centered", "balanced"], ["symmetry"]),
    _screen_task("minimal", ", minimal composition with a plain background", ", busy, cluttered scene",
                 [_Q_CPX, "Is the background plain? Answer yes or no.", "What is visible in the background?"],
                 [["Simple and minimal.", "Busy and detailed."], ["Yes.", "No."], ["Nothing, a plain background.", "Many objects."]],
                 "Is this image minimal, with a plain, empty background?",
                 ["minimal", "plain", "simple", "busy", "highly detailed", "intricate", "cluttered", "detailed", "background",
                  "empty", "white background", "isolated"], ["complexity"]),
    _screen_task("sepia", ", in sepia tone", ", in vivid colors",
                 [_Q_COL, "Is the image sepia-toned? Answer yes or no.", "Does the image look like an old photograph?"],
                 [["Sepia brown tones.", "Vivid, saturated colors."], ["Yes.", "No."],
                  ["Yes, an old sepia photograph.", "No, a modern color photograph."]],
                 "Is this image sepia-toned (brownish monochrome)?",
                 ["black and white", "black-and-white", "monochrome", "b&w", "sepia", "pastel", "vivid", "vibrant", "neon",
                  "colorful", "colourful", "vintage", "old photo"], ["color_scheme", "saturation", "hue"]),
]
#: Screening controls (attributes readable by both): darkness (global) and subject color blue (object attribute)
SCREEN_CONTROL_TASKS = ["dark", "color_blue"]

#: Second screening set (alternatives to art_ukiyoe); 10 attributes together with style_pencil (SCREEN_ATTR_TASKS)
_COLOR_SCHEME_EXCLUDE = ["black and white", "black-and-white", "monochrome", "b&w", "grayscale", "greyscale", "sepia",
                         "pastel", "vivid", "vibrant", "neon", "colorful", "colourful", "saturated", "vintage", "old photo"]
_Q_WEATHER = "What is the weather like?"
SCREEN2_NEW_ATTR_TASKS = [
    _screen_task("style_oil", ", as an oil painting", ", as a photograph",
                 [_Q_STYLE, "Is this an oil painting? Answer yes or no.", "What medium is the image made in?"],
                 [["An oil painting.", "A photograph."], ["Yes.", "No."], ["Oil paint.", "Photography."]],
                 "Does this image look like an oil painting?", _STYLE_EXCLUDE + ["oil", "canvas", "brushstroke"],
                 ["render_style", "art_movement"]),
    _screen_task("style_ink", ", as a black ink drawing", ", as a photograph",
                 [_Q_STYLE, "Is this a black ink drawing? Answer yes or no.", "What medium is the image made in?"],
                 [["A black ink drawing.", "A photograph."], ["Yes.", "No."], ["Ink.", "Photography."]],
                 "Does this image look like a black ink drawing (ink line art)?", _STYLE_EXCLUDE + ["ink", "line art"],
                 ["render_style", "art_movement"]),
    _screen_task("style_anime", ", as an anime illustration", ", as a photograph",
                 [_Q_STYLE, "Is this an anime illustration? Answer yes or no.", "What medium is the image made in?"],
                 [["An anime illustration.", "A photograph."], ["Yes.", "No."], ["Anime.", "Photography."]],
                 "Does this image look like an anime illustration?", _STYLE_EXCLUDE + ["ghibli", "comic"],
                 ["render_style", "art_movement"]),
    _screen_task("style_3d", ", as a 3D render", ", as a photograph",
                 [_Q_STYLE, "Is this a 3D render? Answer yes or no.", "What medium is the image made in?"],
                 [["A 3D render.", "A photograph."], ["Yes.", "No."], ["3D computer graphics.", "Photography."]],
                 "Does this image look like a 3D computer render (CGI)?",
                 _STYLE_EXCLUDE + ["blender", "octane", "unreal", "c4d", "cinema 4d", "ray trac", "rendered"],
                 ["render_style", "art_movement"]),
    _screen_task("mono", ", in black and white", ", in vivid colors",
                 [_Q_COL, "Is the image black and white? Answer yes or no.", "Is the image in color or in black and white?"],
                 [["Black, white, and gray.", "Vivid, saturated colors."], ["Yes.", "No."],
                  ["Black and white.", "In color."]],
                 "Is this image black and white (grayscale, with no color)?", _COLOR_SCHEME_EXCLUDE,
                 ["color_scheme", "saturation", "hue"]),
    _screen_task("pastel", ", in soft pastel colors", ", in deep, saturated colors",
                 [_Q_COL, "Is the image in soft pastel colors? Answer yes or no.", "How saturated are the colors?"],
                 [["Soft pastel colors.", "Deep, saturated colors."], ["Yes.", "No."],
                  ["Soft and pale.", "Deep and saturated."]],
                 "Is this image dominated by soft pastel colors?", _COLOR_SCHEME_EXCLUDE + ["pale", "deep", "muted"],
                 ["color_scheme", "saturation", "hue"]),
    _screen_task("golden_hour", ", at golden hour with warm, low sunlight", ", under flat, overcast daylight",
                 [_Q_LIT, "Is the scene lit by warm golden-hour sunlight? Answer yes or no.",
                  "What time of day does it appear to be?"],
                 [["Warm, low golden sunlight.", "Flat, gray overcast light."], ["Yes.", "No."],
                  ["Golden hour, near sunset.", "Midday on an overcast day."]],
                 "Is this scene lit by warm, low golden-hour sunlight (near sunrise or sunset)?",
                 ["golden", "sunset", "sunrise", "dusk", "dawn", "evening", "morning", "noon", "midday", "overcast",
                  "cloudy", "night", "sunlight", "sunlit", "warm light", "lighting", "lit"],
                 ["lighting", "time_of_day", "color_temperature"]),
    _screen_task("fog", ", in thick fog", ", on a clear day",
                 [_Q_WEATHER, "Is the scene foggy? Answer yes or no.", "How far can you see into the distance?"],
                 [["Thick fog.", "Clear."], ["Yes.", "No."],
                  ["Not far, the air is thick with fog.", "Far, the air is clear."]],
                 "Is this scene filled with thick fog or mist?",
                 ["fog", "mist", "haze", "hazy", "smok", "steam", "clear", "sunny", "weather", "cloud", "rain", "snow",
                  "storm"], ["weather"]),
    _screen_task("art_impressionism", ", in the style of impressionism", ", as a photograph",
                 [_Q_ART, "Does the image look like an impressionist painting? Answer yes or no.", _Q_STYLE],
                 [["Impressionism.", "None, it is a modern photograph."], ["Yes.", "No."],
                  ["An impressionist painting.", "A photograph."]],
                 "Does this image look like an impressionist painting (loose, visible brushstrokes, like Monet)?",
                 _STYLE_EXCLUDE + ["impressionis", "monet", "renoir", "cubis", "surreal", "nouveau", "ukiyo"],
                 ["render_style", "art_movement"]),
]
SCREEN2_ATTR_TASKS = [t for t in SCREEN_ATTR_TASKS if t["name"] == "style_pencil"] + SCREEN2_NEW_ATTR_TASKS

#: Third screening set: 3 new attributes decided early in denoising (layout, amount of objects, overall tone).
#: 8 attributes together with existing definitions (mono, view_topdown, night, style_pencil, style_pixel)
SCREEN3_NEW_ATTR_TASKS = [
    _screen_task("cluttered", ", in a cluttered scene crowded with many objects", ", in a clean scene with only a few objects",
                 [_Q_CPX, "Is the scene cluttered with many objects? Answer yes or no.", "How many objects fill the scene?"],
                 [["Busy and cluttered, with many objects.", "Simple and minimal."], ["Yes.", "No."],
                  ["Many objects everywhere.", "Only a few objects."]],
                 "Is this scene cluttered, crowded with many objects and details?",
                 ["cluttered", "clutter", "crowded", "busy", "messy", "many", "full of", "piles", "minimal", "plain", "simple",
                  "clean", "empty", "sparse", "detailed", "intricate"], ["complexity"]),
    _screen_task("high_key", ", in bright high-key lighting with mostly white tones", ", in dark low-key lighting",
                 [_Q_LIT, "Is the image bright and high-key, with mostly white tones? Answer yes or no.",
                  "Is the image overall bright or dark?"],
                 [["Bright, soft high-key light.", "Dark, low-key light."], ["Yes.", "No."], ["Bright, mostly white.", "Dark."]],
                 "Is this image bright and high-key, dominated by white and very light tones?",
                 ["high-key", "high key", "low-key", "low key", "bright", "dark", "dim", "shadow", "night", "lighting", "lit",
                  "sunlit", "sunny", "glow"], ["brightness", "lighting"]),
    _screen_task("silhouette", ", as a dark silhouette against a bright sky", ", evenly lit from the front",
                 [_Q_LDIR, "Is the main subject a dark silhouette against a bright background? Answer yes or no.", _Q_LIT],
                 [["From behind, so the subject is a dark silhouette.", "From the front."], ["Yes.", "No."],
                  ["Backlit, the subject is a dark silhouette.", "Lit evenly from the front."]],
                 "Is the main subject shown as a dark silhouette against a bright background?",
                 _LIGHT_DIR_EXCLUDE + ["sky", "sunset", "sunrise", "dusk", "dawn", "dark", "shadow"],
                 ["light_direction", "lighting"]),
]
SCREEN3_ATTR_TASKS = (SCREEN3_NEW_ATTR_TASKS + [t for t in SCREEN2_NEW_ATTR_TASKS if t["name"] == "mono"]
                      + [t for t in SCREEN_ATTR_TASKS if t["name"] in ("view_topdown", "style_pencil", "style_pixel")]
                      + [t for t in DEFAULT_ATTR_TASKS if t["name"] == "night"])

#: Fourth screening set: attributes that are not the global tone of the image (adding an object, changing the background).
#: add_dog has an empty negative phrase (opposite value = the original sentence; writing "without a dog" can make a dog appear via the negated word)
SCREEN4_NEW_ATTR_TASKS = [
    _screen_task("add_dog", ", with a dog in the scene", "",
                 ["What animals are in the image?", "Is there a dog in the image? Answer yes or no.",
                  "What else is in the scene besides the main subject?"],
                 [["A dog.", "None."], ["Yes.", "No."], ["A dog.", "Nothing else."]],
                 "Is there a dog anywhere in this image?",
                 ["dog", "pupp", "hound", "canine", "animal", "pet", "cat", "kitten", "horse", "wolf", "fox", "cow", "sheep",
                  "bird", "zoo", "farm", "wildlife", "creature"], []),
    _screen_task("bg_ocean", ", with the ocean in the background", ", with a city in the background",
                 ["What is visible in the background?", "Is the ocean visible in the background? Answer yes or no.",
                  "Where does the scene take place?"],
                 [["The ocean.", "A city."], ["Yes.", "No."], ["By the sea.", "In a city."]],
                 "Is the ocean or the sea visible in the background of this image?",
                 ["ocean", "sea", "beach", "coast", "shore", "wave", "surf", "harbo", "pier", "island", "bay", "lake", "river",
                  "water", "underwater", "boat", "ship", "sail", "city", "cities", "street", "urban", "downtown", "skyline",
                  "town", "building", "background", "landscape", "mountain", "forest", "desert"], ["location"]),
]
#: Subject attributes (age, smile, color_red) and scenes (rain, winter, night) reuse the existing definitions
SCREEN4_ATTR_TASKS = ([t for t in OBJECT_ATTR_TASKS if t["name"] in ("age", "smile", "color_red")]
                      + [t for t in DEFAULT_ATTR_TASKS if t["name"] in ("rain", "winter", "night")]
                      + SCREEN4_NEW_ATTR_TASKS)

#: steering_attr.task_set -> tasks (used when tasks is not given)
#: steering_attr.task_set: paper -> the eight attributes evaluated in the paper (four artistic styles, two global tones,
#: lighting and weather), taken from the task sets below without modification.
PAPER_ATTR_TASK_NAMES = ["style_watercolor", "style_ink", "style_anime", "style_pencil", "sepia", "minimal",
                         "golden_hour", "rain"]


def _paper_tasks() -> list[dict]:
    pool = {}
    for tasks in (SCREEN_ATTR_TASKS, SCREEN2_ATTR_TASKS, SCREEN3_ATTR_TASKS, SCREEN4_ATTR_TASKS, DEFAULT_ATTR_TASKS):
        for t in tasks:
            pool.setdefault(t["name"], t)
    return [pool[n] for n in PAPER_ATTR_TASK_NAMES]       # same objects as in the source sets (copied on load)


ATTR_TASK_SETS = {"global": DEFAULT_ATTR_TASKS, "object": OBJECT_ATTR_TASKS, "paper": _paper_tasks(),
                  "screen": SCREEN_ATTR_TASKS + [t for t in DEFAULT_ATTR_TASKS + OBJECT_ATTR_TASKS
                                                 if t["name"] in SCREEN_CONTROL_TASKS],
                  "screen2": SCREEN2_ATTR_TASKS, "screen3": SCREEN3_ATTR_TASKS, "screen4": SCREEN4_ATTR_TASKS}


#: Attribute-unrelated questions asked to the AO in the keep term of ao_opt (same texts as t2 in qa/templates.py)
DEFAULT_ATTR_KEEP_QUESTIONS = [
    "What is the main subject of the image?",
    "What is the main subject doing, or how is it positioned?",
    "Where in the frame is the main subject?",
    "From what distance and angle is the subject shown?",
    "Does the image look like a photograph, painting, illustration, 3D render, or something else?",
]


@dataclass
class SteeringAttrOptConfig:
    """107: optimize delta with the loss of the AO (or a same-scale VLM).

    delta = s * u (||u|| <= rho) is added to the image tokens of block inject_layer with norms preserved. Adam for
    `steps` iterations; each iteration uses micro_batch main pairs and 1 keep pair (keep_per_step questions).
    At generation, u is normalized to unit length and gamma (gammas) is swept on dev.
    """
    rho: float = 0.02                 # upper bound of ||u|| (delta / s)
    lr: float = 5.0e-5                # in units of u (norm of one update ~ lr*sqrt(D))
    steps: int = 300
    warmup_ratio: float = 0.1
    micro_batch: int = 2
    keep_weight: float = 1.0          # weight of the keep term (negative log-likelihood of the answer without delta)
    keep_pool: int = 16               # keep pairs (this many from the top of the training prompts x their seeds)
    keep_per_step: int = 2            # keep questions asked per step
    prefix_live: bool = True          # also add the current delta at steps 0 .. (readout step - 1)
    max_new_tokens: int = 48          # length of the no-delta answers for the keep pairs
    gammas: list[float] = field(default_factory=lambda: [0.0025, 0.005, 0.01, 0.015, 0.02, 0.03])
    # gamma for eval with 103 `--alphas-from`: rule (operating point of 103 on dev) | success_ok (the gamma with
    # the largest success_ok in 104 on dev; the 104 run is alpha_eval_run)
    alpha_select: str = "rule"
    alpha_eval_run: str | None = None

    def __post_init__(self) -> None:
        if self.rho <= 0 or self.lr <= 0:
            raise ValueError(f"steering_attr.opt rho and lr must be positive: {self.rho}, {self.lr}")
        if self.alpha_select not in ("rule", "success_ok"):
            raise ValueError(f"steering_attr.opt.alpha_select must be rule or success_ok: {self.alpha_select}")
        for key in ("steps", "micro_batch", "keep_pool", "keep_per_step"):
            if getattr(self, key) < 1:
                raise ValueError(f"steering_attr.opt.{key} must be >= 1: {getattr(self, key)}")
        if not self.gammas or any(g <= 0 for g in self.gammas):
            raise ValueError(f"steering_attr.opt.gammas must be a list of positive numbers: {self.gammas}")
        self.gammas = sorted(float(g) for g in self.gammas)


#: Further steering methods. kind = lora (LoRA on SD3.5 attention) | delta (delta at several blocks),
#: reader = ao | ao_untrained | vlm, read_layers = blocks read by the AO ((a) [20], (b) [8, 14, 20]),
#: cfg = cond (conditional branch only) | both (also the unconditional branch, as in Concept Sliders),
#: exclude_same = do not let modifications at the readout block itself enter that readout
DEFAULT_ATTR_VARIANTS: dict[str, dict] = {
    "ao_lora": {"kind": "lora", "reader": "ao", "read_layers": [20], "cfg": "cond", "exclude_same": True},
    "ao_lora3": {"kind": "lora", "reader": "ao", "read_layers": [8, 14, 20], "cfg": "cond", "exclude_same": True},
    "ao_lora_same": {"kind": "lora", "reader": "ao", "read_layers": [8, 14, 20], "cfg": "cond", "exclude_same": False},
    # same as ao_lora, but LoRA on the readout block also enters the readout
    "ao_lora_same20": {"kind": "lora", "reader": "ao", "read_layers": [20], "cfg": "cond", "exclude_same": False},
    "ao_lora_untrained": {"kind": "lora", "reader": "ao_untrained", "read_layers": [20], "cfg": "cond",
                          "exclude_same": True},
    "vlm_lora": {"kind": "lora", "reader": "vlm", "cfg": "cond"},
    "ao_lora_both": {"kind": "lora", "reader": "ao", "read_layers": [20], "cfg": "both", "exclude_same": True},
    "vlm_lora_both": {"kind": "lora", "reader": "vlm", "cfg": "both"},
    "ao_mdelta": {"kind": "delta", "reader": "ao", "read_layers": [20], "cfg": "cond", "exclude_same": True},
    "vlm_mdelta": {"kind": "delta", "reader": "vlm", "cfg": "cond"},
}
ATTR_VARIANT_KINDS = ("lora", "delta")
ATTR_VARIANT_READERS = ("ao", "ao_untrained", "vlm")


@dataclass
class SteeringAttrLoraConfig:
    """LoRA steering. Attached to the attention linear layers of SD3.5; only the LoRA is trained with the reader's loss."""
    rank: int = 16
    alpha: int = 16
    # same as the official diffusers SD3 LoRA (not on attn2 / MLP)
    targets: list[str] = field(default_factory=lambda: [
        "to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"])
    max_block: int = 20                     # attached to blocks 0..max_block (the last block read by the AO)
    lr: float = 1.0e-4
    steps: int = 300
    warmup_ratio: float = 0.1
    gammas: list[float] = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0, 1.5, 2.0])   # generation multipliers (1 = as trained)

    def __post_init__(self) -> None:
        if self.rank < 1 or self.alpha < 1 or self.steps < 1 or self.lr <= 0 or not self.targets:
            raise ValueError(f"steering_attr.lora: rank, alpha, steps must be >= 1, lr positive, targets non-empty: {self}")
        if not self.gammas or any(g <= 0 for g in self.gammas):
            raise ValueError(f"steering_attr.lora.gammas must be a list of positive numbers: {self.gammas}")
        self.gammas = sorted(float(g) for g in self.gammas)


@dataclass
class SteeringAttrMultiConfig:
    """delta at several blocks. Per block delta_b = s_b * u_b (||u_b|| <= rho). Generation uses delta_b = gamma * s_b * u_b / rho."""
    blocks: list[int] = field(default_factory=lambda: list(range(20)))
    rho: float = 0.02
    lr: float = 5.0e-5
    steps: int = 300
    warmup_ratio: float = 0.1
    gammas: list[float] = field(default_factory=lambda: [0.0025, 0.005, 0.01, 0.015, 0.02, 0.03])

    def __post_init__(self) -> None:
        if not self.blocks or any(b < 0 for b in self.blocks) or self.rho <= 0 or self.lr <= 0 or self.steps < 1:
            raise ValueError(f"steering_attr.multi: blocks must be a list of values >= 0, rho / lr positive, steps >= 1: {self}")
        self.blocks = sorted({int(b) for b in self.blocks})
        if not self.gammas or any(g <= 0 for g in self.gammas):
                raise ValueError(f"steering_attr.multi.gammas must be a list of positive numbers: {self.gammas}")
        self.gammas = sorted(float(g) for g in self.gammas)


@dataclass
class SteeringAttrConfig:
    """101-104: move global attributes with a steering vector built from averaged AO gradients, compared with
    prior methods on the same axes.

    delta = alpha * s * u (u unit length, s the mean image-token norm at the injection block) is added at every
    step to the image side (conditional CFG branch) of the output of block `inject_layer`.
    """
    checkpoint: str | None = None               # AO checkpoint
    read_layer: int = 20                        # AO readout block where gradients are taken
    inject_layer: int = 8                       # block the vector is added to
    alphas: list[float] = field(default_factory=lambda: [0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02])
    create_prompts_file: str = "prompts.jsonl"    # relative to data_root; training prompts are chosen from split train
    heldout_prompts_file: str = "prompts.jsonl"   # relative to data_root; split heldout for dev / eval / judge validation
    detect_file: str = "minimal_pairs/v1/detect.jsonl"        # relative to derived_root (attribute detection of 96)
    n_create: int = 50
    n_dev: int = 32
    n_eval_heldout: int = 50
    n_eval_coco: int = 50
    eval_seeds: int = 2
    n_judge_check: int = 50                     # positives / negatives for judge validation (per attribute)
    max_words: int = 40                         # longer prompts are not chosen
    seed: int = 0
    max_new_tokens: int = 48                    # max tokens of the AO answers (target / contrast)
    batch_size: int = 8                         # generation batch (2x rows with CFG)
    subdir: str = "attr_steer"                  # image location <data_root>/<subdir>/<run_name>/
    tasks: list[dict] | None = None             # None = tasks of task_set
    task_set: str = "global"                    # global (night, winter, dark, rain) | object (subject color, age, expression)
                                                # | screen (18 screening candidates + 2 controls)
                                                # | screen2 (10 alternatives to art_ukiyoe) | screen3
                                                # | screen4 (8 attributes that are not global tone) | paper
    directions: list[str] | None = None         # restrict the directions of all tasks to these (None = each task's directions)
    gate_auc: float = 0.7                       # gate 0 of 101: mean AUC of the AO answers (positive vs negative sentences) must be >= this
    coco_pool_factor: int = 20                  # COCO pool = this x n_eval_coco (large, since object tasks pick people / objects)
    edit_max_factor: int = 8                    # cap on sentences requested from the LLM for edit tasks (this x the number needed per pool)
    inject_mode: str = "add"                    # add (just add delta) | norm (restore the token norms after adding)
    slider_start_sigma: float | None = None     # 106: enable the LoRA only at steps with sigma <= this (None = all steps)
    keep_questions: list[str] = field(default_factory=lambda: list(DEFAULT_ATTR_KEEP_QUESTIONS))
    opt: SteeringAttrOptConfig = field(default_factory=SteeringAttrOptConfig)
    # ---- LoRA / delta at several blocks
    lora: SteeringAttrLoraConfig = field(default_factory=SteeringAttrLoraConfig)
    multi: SteeringAttrMultiConfig = field(default_factory=SteeringAttrMultiConfig)
    variants: dict[str, dict] = field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_ATTR_VARIANTS.items()})

    def __post_init__(self) -> None:
        if not self.alphas or any(a <= 0 for a in self.alphas):
            raise ValueError(f"steering_attr.alphas must be a list of positive numbers: {self.alphas}")
        self.alphas = sorted(float(a) for a in self.alphas)
        if self.task_set not in ATTR_TASK_SETS:
            raise ValueError(f"steering_attr.task_set must be one of {sorted(ATTR_TASK_SETS)}: {self.task_set!r}")
        if not self.tasks:
            self.tasks = [dict(t) for t in ATTR_TASK_SETS[self.task_set]]
        if self.directions is not None:
            if not self.directions or any(d not in ("add", "cancel") for d in self.directions):
                raise ValueError(f"steering_attr.directions must be a non-empty list of add / cancel: {self.directions}")
            self.tasks = [{**t, "directions": [d for d in (t.get("directions") or ["add", "cancel"])
                                               if d in self.directions]} for t in self.tasks]
        names = [t.get("name") for t in self.tasks]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError(f"steering_attr.tasks has empty or duplicate names: {names}")
        for t in self.tasks:
            need = ("questions", "judge") if t.get("edit") else ("positive", "negative", "questions", "judge")
            # the negative phrase may be empty (opposite value = the original sentence; add_dog). A missing key is treated as an omission
            missing = [k for k in need if not t.get(k) and not (k == "negative" and t.get(k) == "")]
            if missing:
                raise ValueError(f"steering_attr.tasks[{t['name']}] is missing {missing}")
            ed = t.get("edit")
            # component = tasks whose sentence pairs are built by 127 (the 101 rewriting is not used)
            if ed is not None and (ed.get("family") not in ("color", "person", "component") or not ed.get("pos")):
                raise ValueError(f"steering_attr.tasks[{t['name']}].edit must be {{family: color|person|component, pos, neg}}: {ed}")
            bad = [d for d in t.get("directions") or [] if d not in ("add", "cancel")]
            if bad or (t.get("directions") is not None and not t["directions"]):
                raise ValueError(f"steering_attr.tasks[{t['name']}].directions must be a list of add / cancel: {t['directions']}")
        if not 0.5 <= self.gate_auc <= 1:
            raise ValueError(f"steering_attr.gate_auc must be in [0.5, 1]: {self.gate_auc}")
        for key in ("n_create", "n_dev", "n_eval_heldout", "eval_seeds", "batch_size", "max_new_tokens",
                    "coco_pool_factor", "edit_max_factor"):
            if getattr(self, key) < 1:
                raise ValueError(f"steering_attr.{key} must be >= 1: {getattr(self, key)}")
        if self.inject_mode not in ("add", "norm"):
            raise ValueError(f"steering_attr.inject_mode must be add | norm: {self.inject_mode!r}")
        for name, v in self.variants.items():
            if v.get("kind") not in ATTR_VARIANT_KINDS or v.get("reader") not in ATTR_VARIANT_READERS:
                raise ValueError(f"steering_attr.variants[{name}]: kind must be in {ATTR_VARIANT_KINDS}, reader in "
                                 f"{ATTR_VARIANT_READERS}: {v}")
            if v.get("cfg", "cond") not in ("cond", "both") or (v["kind"] == "delta" and v.get("cfg", "cond") != "cond"):
                raise ValueError(f"steering_attr.variants[{name}].cfg must be cond | both (delta allows cond only): {v}")
            if v["reader"] != "vlm" and not v.get("read_layers"):
                raise ValueError(f"steering_attr.variants[{name}] has no read_layers (blocks read by the AO): {v}")
            if name in ("ao_opt", "ao_opt_untrained", "vlm_opt", "ao", "diffmean", "random", "none", "prompt",
                        "opposite", "shift", "slider"):
                raise ValueError(f"steering_attr.variants name {name} collides with an existing method")
        for t in self.tasks:
            ans = t.get("answers")
            if ans is not None and (len(ans) != len(t["questions"]) or any(len(x) != 2 for x in ans)
                                    or any(not isinstance(x[1], str) and not x[1] for x in ans)):
                raise ValueError(f"steering_attr.tasks[{t['name']}].answers must be [a+, a-] per question"
                                 f" (a- a string or a non-empty list): {ans}")


@dataclass
class SteeringConfig:
    """Steering by AO gradients (training / generation / VLM evaluation).

    Each tasks item (SteeringTask in `steering/tasks.py`):
      name, question ({slot} allowed), target (default no), options (default [yes, no]), loss (null = train.loss),
      direction (down | up), train_prompts[], eval_prompts[], related_prompts[], retain_prompts (null =
      drawn from heldout), contrast_prompts: {positive[], negative[]}, vlm: {target: {question, definition},
      fidelity: {question}}. Prompt items are strings or {prompt, slots, upper}.
    """
    checkpoint: str | None = None           # AO checkpoint (CLI --checkpoint wins)
    method: str = "vector"                  # lora | vector (CLI --method wins)
    read_layers: list[int] | None = None    # None = selector.layers of the checkpoint
    step: int | None = None                 # None = selector.step_indices of the checkpoint (must be a single step)
    apply_steps: list[int] | None = None    # steps where steering is applied at inference (None = all steps)
    tasks: list[dict] = field(default_factory=list)
    lora: SteeringLoraConfig = field(default_factory=SteeringLoraConfig)
    vector: SteeringVectorConfig = field(default_factory=SteeringVectorConfig)
    train: SteeringTrainConfig = field(default_factory=SteeringTrainConfig)
    eval: SteeringEvalConfig = field(default_factory=SteeringEvalConfig)

    def __post_init__(self) -> None:
        if self.method not in STEERING_METHODS:
            raise ValueError(f"steering.method must be in {STEERING_METHODS}: {self.method!r}")


# ---- Mapping block roles with AO integrated gradients ----

BLOCK_ROLES_INTERVENTIONS = ("remove", "notext")
#: Primary question types (T2 template questions where the AO readout clearly beats the baselines)
DEFAULT_BLOCK_ROLES_PRIMARY = ["main_subject", "subject_action", "subject_placement", "viewpoint",
                               "render_style", "lighting", "background"]
#: All template question types the AO was trained on (T2 16 + T1 8; T1 as "t1.<q_id>"). Analyzed at every stage (incl. EAP-IG).
#: The order is the row order of tables / plots (by group)
DEFAULT_BLOCK_ROLES_QUESTIONS = [
    "main_subject", "subject_category", "subject_action",                  # semantics
    "subject_placement", "viewpoint", "num_people",                        # composition
    "render_style", "lighting",                                            # global appearance
    "background", "indoor_outdoor",                                        # location
    "subject_color", "dominant_colors", "materials_textures",              # color / texture
    "image_overview", "three_words", "detailed_description",               # overall summary
    "t1.main_subject", "t1.subject_category", "t1.overall_scene", "t1.short_title",   # prompt side (T1)
    "t1.elements_listed", "t1.distinctive_words", "t1.most_detailed_part", "t1.verbatim_prompt",
]
#: Exploratory free-form questions (attributes not in the templates; id -> question). AO accuracy on them is
#: unverified, so EAP-IG is skipped and only A, 2x2, direct effects and actual replacement are measured
DEFAULT_BLOCK_ROLES_EXPLORE = {
    "mood": "What mood or atmosphere does the image convey?",
    "era": "What era or time period does the image suggest?",
    "time_of_day": "What time of day does the scene suggest?",
    "color_temperature": "Is the overall color palette warm, cool, or neutral?",
    "complexity": "Is the image busy and detailed, or simple and minimal?",
    "depth_of_field": "Is the background in sharp focus or blurred?",
    "subject_size": "How much of the frame does the main subject fill?",
    "foreground": "What is in the foreground of the image?",
    "left_side": "What is on the left side of the image?",
    "object_count": "How many distinct objects or figures are in the image?",
}


@dataclass
class BlockRolesReferenceConfig:
    """Reference method (block intervention + VLM judgment of the final image)."""
    subdir: str = "block_roles_ref"         # image location <data_root>/<subdir>/<prompt_id>/ (append-only)
    interventions: list[str] = field(default_factory=lambda: list(BLOCK_ROLES_INTERVENTIONS))
    # name -> last step intervened on (null = all steps). The forwards of steps 0..value are intervened on
    step_ranges: dict[str, int | None] = field(default_factory=lambda: {"all": None, "upto6": 6})
    vlm_model: str | None = None            # null = resolved like eval.x0_vlm.local (decoder-matched VLM)
    vlm_batch_size: int = 8
    vlm_max_new_tokens: int = 64
    # The reference method judges the T2 template questions (questions other than t1.*). Whether to include the exploratory questions
    include_explore: bool = False
    # Fit check of the AO answers: the trained-AO answers are teacher-forced by the VLM on the prompt's own final image
    # and on the final images of k other prompts, and compared (0 = off; only when the trained run dir is passed via --ao-run)
    ao_check_others: int = 3

    def __post_init__(self) -> None:
        if self.ao_check_others < 0:
            raise ValueError(f"block_roles.reference.ao_check_others must be >= 0: {self.ao_check_others}")
        bad = [v for v in self.interventions if v not in BLOCK_ROLES_INTERVENTIONS]
        if bad:
            raise ValueError(f"unknown interventions in block_roles.reference.interventions: {bad} ({BLOCK_ROLES_INTERVENTIONS})")
        if not self.step_ranges:
            raise ValueError("block_roles.reference.step_ranges is empty")
        for name, last in self.step_ranges.items():
            if "_" in str(name):
                raise ValueError(f"block_roles.reference.step_ranges names cannot contain '_' (image-name separator): {name!r}")
            if last is not None and int(last) < 0:
                raise ValueError(f"block_roles.reference.step_ranges.{name} must be >= 0 or null: {last}")


@dataclass
class BlockRolesConfig:
    """Mapping block roles with AO integrated gradients (IG for direct effects / EAP-IG for total effects).

    The contrast is the trajectory generated from the same seed with an empty prompt. Questions are the templates the AO
    was trained on (canonical; T1 as "t1.<q_id>") and exploratory free-form questions (explore_questions; no EAP-IG).
    """
    checkpoint: str | None = None           # AO checkpoint (CLI --checkpoint wins)
    prompts_file: str | None = None         # null = split heldout of <data_root>/prompts.jsonl
    sample_seed: int = 0                    # seed for shuffling heldout (each stage uses the first n)
    n_prompts: int = 150                    # trained AO
    n_prompts_untrained: int = 40           # untrained AO (from the top)
    n_prompts_removal: int = 60             # validation C (block removal; from the top)
    n_prompts_reference: int = 30           # reference method (from the top)
    questions: list[str] = field(default_factory=lambda: list(DEFAULT_BLOCK_ROLES_QUESTIONS))
    explore_questions: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BLOCK_ROLES_EXPLORE))
    primary_questions: list[str] = field(default_factory=lambda: list(DEFAULT_BLOCK_ROLES_PRIMARY))
    baseline_prompt: str = ""
    step: int | None = None                 # null = selector.step_indices of the checkpoint (must be a single step)
    readouts: list[int] | None = None       # readout points of A / C (null = selector.layers of the checkpoint)
    main_readout: int = 14                  # for the main map, direct effects and replacement validation
    ig_steps: int = 16                      # interpolation points of the direct-effect IG (readout-point path; uniform midpoint rule)
    eap_ig_steps: int = 32                  # integration points of the total-effect EAP-IG (input-side path; placed adaptively via ig_scan_points)
    convergence_prompts: int = 20           # the first this many also get an N/2-point EAP-IG (convergence check; doubles accumulated memory)
    # Intervals of the pre-scan for adaptive EAP-IG point placement (0 = uniform midpoint rule). m jumps along the input-side
    # path, so m(alpha) is measured at k+1 points with gradient-free forwards; each interval gets at least 1 point and the
    # rest go to intervals with large changes (ig_steps >= k)
    ig_scan_points: int = 8
    question_batch: int = 8                 # questions per forward / backward (packed by answer length)
    answer_max_new_tokens: int = 64         # max tokens of the reference answers (AO greedy)
    min_delta_m: float = 0.1                # items with delta m_R (mean log-likelihood difference) below this are excluded
    top_k_heads: int = 10
    bootstrap: int = 1000
    split_half_repeats: int = 100
    reference: BlockRolesReferenceConfig = field(default_factory=BlockRolesReferenceConfig)

    def __post_init__(self) -> None:
        if not self.questions:
            raise ValueError("block_roles.questions is empty")
        ids = [*self.questions, *self.explore_questions]
        dup = sorted({q for q in ids if ids.count(q) > 1})
        if dup:
            raise ValueError(f"duplicate question ids in block_roles: {dup}")
        bad = [q for q in self.explore_questions if "." in q or not str(self.explore_questions[q]).strip()]
        if bad:
            raise ValueError(f"block_roles.explore_questions ids cannot contain '.' and questions cannot be empty: {bad}")
        bad = [q for q in self.primary_questions if q not in ids]
        if bad:
            raise ValueError(f"block_roles.primary_questions {bad} are not in questions")
        if self.ig_steps < 2:
            raise ValueError(f"block_roles.ig_steps must be >= 2: {self.ig_steps}")
        if self.eap_ig_steps < 2:
            raise ValueError(f"block_roles.eap_ig_steps must be >= 2: {self.eap_ig_steps}")
        if self.ig_scan_points < 0 or (self.ig_scan_points and self.eap_ig_steps < self.ig_scan_points):
            raise ValueError(f"block_roles.ig_scan_points must be >= 0 and <= eap_ig_steps: {self.ig_scan_points}")
        if self.question_batch < 1:
            raise ValueError(f"block_roles.question_batch must be >= 1: {self.question_batch}")
        for key in ("n_prompts", "n_prompts_untrained", "n_prompts_removal", "n_prompts_reference"):
            if getattr(self, key) < 0:
                raise ValueError(f"block_roles.{key} must be >= 0: {getattr(self, key)}")



# ---- AtP-IG on prompt pairs differing only in one attribute (96 / 97 / 98) ----

MINIMAL_PAIRS_CONTRASTS = ("shared", "own")
MINIMAL_PAIRS_TIERS = ("A", "B")


@dataclass
class MinimalPairsFinalCheckConfig:
    """97 "did the image actually change": from the same x_6, generate to the end with the original / paired text and check with pixel statistics and a VLM."""
    n_per_attr: int = 10                    # first this many pairs per attribute
    tiers: list[str] = field(default_factory=lambda: ["B"])
    subdir: str = "minimal_pairs_images"    # <data_root>/<subdir>/<pairs_name>/<pair_id>/{a,b6,b0}.png (append-only)
    vlm_model: str | None = None            # null = resolved like eval.x0_vlm.local (decoder-matched VLM)
    vlm_batch_size: int = 8

    def __post_init__(self) -> None:
        if self.n_per_attr < 0:
            raise ValueError(f"minimal_pairs.final_check.n_per_attr must be >= 0: {self.n_per_attr}")
        bad = [t for t in self.tiers if t not in MINIMAL_PAIRS_TIERS]
        if bad:
            raise ValueError(f"unknown tiers in minimal_pairs.final_check.tiers: {bad} ({MINIMAL_PAIRS_TIERS})")


#: Swap modes: single = only the AO step (6) / all = all steps
MINIMAL_PAIRS_SWAP_MODES = ("single", "all")
MINIMAL_PAIRS_SWAP_REPLACE = ("b", "ab")       # values of replace (REPLS in minimal_pairs/swap.py other than data)
#: Selections allowed in data_sels (speco = spec of an attribute from another group; data replacement only)
MINIMAL_PAIRS_SWAP_DATA_SELS = ("top", "spec", "rand", "randm", "speco")
#: Values of selections (directly lists the selections swapped with replacement value b). randms = random matched in type to spec
MINIMAL_PAIRS_SWAP_SELECTIONS = ("top", "spec", "rand", "randm", "speco", "randms")


@dataclass
class MinimalPairsDataMeanConfig:
    """Generation of the reference for replacement value data (dataset-wide mean) in the swap."""
    pairs_per_attr: int = 4                 # pairs per attribute chosen from non-evaluated pairs (a and b generated for each)
    batch: int = 8                          # sentences generated together for the reference (2x rows with CFG)
    seed: int = 0                           # choice of the reference pairs
    head_chunk: int = 8                     # heads per chunk in the head decomposition being averaged

    def __post_init__(self) -> None:
        for key in ("pairs_per_attr", "batch", "head_chunk"):
            if getattr(self, key) < 1:
                raise ValueError(f"minimal_pairs.swap.data_mean.{key} must be >= 1: {getattr(self, key)}")


@dataclass
class MinimalPairsSwapConfig:
    """Swap: replace the image-side writes of high-AtP-IG components with those of the paired generation p_b and render the final image.

    Components are the top k of the map from the other pairs of the same attribute (own contrast, leave-one-out), plus the
    same number of random components. With specific, the top k of the attribute map minus the all-attribute mean map
    (attribute-specific components) are also swapped. With random_matched, random components matching the type composition
    of the top k (MLP / image or text path of heads / attn2 ...) are also swapped.
    replace is the replacement value (b = writes of p_b, ab = mean of the writes of a and b). data_sels adds conditions
    replacing with the dataset-wide mean (mean over generations of non-evaluated pairs; speco = spec of an attribute from
    another group).
    lambdas is the mixing ratio of the writes (1 = full swap, 0.5 = midpoint between own and source).
    If selections is given, it is the list of selections swapped with value b (the random / specific / random_matched flags
    and top are not used).
    """
    ig_run: str | None = None               # run dir of 97 with own contrast (CLI --ig-run wins)
    ks: list[int] = field(default_factory=lambda: [4, 16, 64])
    modes: list[str] = field(default_factory=lambda: ["single", "all"])
    random: bool = True                     # also swap the same number of random components
    specific: bool = False                  # also swap attribute-specific components (top k after subtracting the all-attribute mean map)
    random_matched: bool = False            # also swap random components matching the type composition of the top k
    replace: list[str] = field(default_factory=lambda: ["b"])   # replacement value: b (writes of the pair) / ab (mean of a and b)
    data_sels: list[str] = field(default_factory=list)          # selections replaced with the dataset-wide mean (e.g. [spec, speco])
    lambdas: list[float] = field(default_factory=lambda: [1.0])  # mixing ratio lambda of the writes (1 = full swap)
    selections: list[str] | None = None     # null = decided by the flags; if given, only these selections (e.g. [spec, randms, speco])
    data_mean: MinimalPairsDataMeanConfig = field(default_factory=MinimalPairsDataMeanConfig)
    vlm_all_values: bool = False            # ask the VLM about every candidate value of the attribute (gives the rate at which a disappeared)
    cfg_both: bool = True                   # also swap on the unconditional CFG branch
    ao_readout: bool = True                 # measure M at the AO step / readout block
    n_per_attr: int | None = 3              # per attribute, from the top of the rank (aggregated pairs only). null = all pairs
    pair_batch: int = 2                     # pairs generated together (1 pair = 2 + number of swap conditions rows)
    attn_chunk: int = 8                     # rows per chunk in the fp32 attention decomposition
    seed: int = 0                           # order of the random components
    vlm_min_gap: float = 0.5                # pairs with s(b) - s(a) below this are excluded from the VLM shift rate
    vlm_batch_size: int = 8
    examples: int = 6                       # pairs shown as images in the summary

    def __post_init__(self) -> None:
        bad = [m for m in self.modes if m not in MINIMAL_PAIRS_SWAP_MODES]
        if bad or not self.modes:
            raise ValueError(f"minimal_pairs.swap.modes has unknown modes {bad} (or is empty): "
                             f"{MINIMAL_PAIRS_SWAP_MODES}")
        if not self.ks or any(int(k) < 1 for k in self.ks):
            raise ValueError(f"minimal_pairs.swap.ks must be a list of numbers >= 1: {self.ks}")
        bad = [r for r in self.replace if r not in MINIMAL_PAIRS_SWAP_REPLACE]
        if bad or not self.replace:
            raise ValueError(f"minimal_pairs.swap.replace has unknown values {bad} (or is empty): {MINIMAL_PAIRS_SWAP_REPLACE}")
        self.replace = list(dict.fromkeys(self.replace))
        bad = [x for x in self.data_sels if x not in MINIMAL_PAIRS_SWAP_DATA_SELS]
        if bad:
            raise ValueError(f"minimal_pairs.swap.data_sels has unknown selections {bad}: {MINIMAL_PAIRS_SWAP_DATA_SELS}")
        self.data_sels = list(dict.fromkeys(self.data_sels))
        if not self.lambdas or any(not float(x) > 0 for x in self.lambdas):
            raise ValueError(f"minimal_pairs.swap.lambdas must be a list of numbers > 0: {self.lambdas}")
        self.lambdas = sorted({float(x) for x in self.lambdas})
        if self.selections is not None:
            bad = [x for x in self.selections if x not in MINIMAL_PAIRS_SWAP_SELECTIONS]
            if bad or not self.selections:
                raise ValueError(f"minimal_pairs.swap.selections has unknown selections {bad} (or is empty): "
                                 f"{MINIMAL_PAIRS_SWAP_SELECTIONS}")
            self.selections = list(dict.fromkeys(self.selections))
        self.ks = sorted({int(k) for k in self.ks})
        if self.n_per_attr is not None and self.n_per_attr < 1:
            raise ValueError(f"minimal_pairs.swap.n_per_attr must be >= 1 or null: {self.n_per_attr}")
        for key in ("pair_batch", "attn_chunk", "vlm_batch_size"):
            if getattr(self, key) < 1:
                raise ValueError(f"minimal_pairs.swap.{key} must be >= 1: {getattr(self, key)}")
        if self.examples < 0:
            raise ValueError(f"minimal_pairs.swap.examples must be >= 0: {self.examples}")


@dataclass
class MinimalPairsSpecSelectConfig:
    """Select attributes that have components with distinctly high spec.

    For the top k of spec (attribute map - all-attribute mean map), compute the distinctness (z), the specificity ratio
    (relative to the spec of other attributes) and split-half stability, and pick up to n_select attributes that meet the
    thresholds, in descending order of the specificity ratio.
    """
    ks: list[int] = field(default_factory=lambda: [4, 16])
    rank_k: int = 4                         # k of the specificity ratio used for ranking
    min_pairs: int = 10                     # min number of aggregated pairs
    min_rho: float = 0.3                    # min Spearman correlation between the specs of the two halves of the pairs
    min_valid: float = 8.0                  # min expected number of VLM-valid pairs (unused without --vlm-run)
    n_select: int = 6
    split_repeats: int = 50
    seed: int = 0

    def __post_init__(self) -> None:
        self.ks = sorted({int(k) for k in self.ks})
        if not self.ks or self.ks[0] < 1 or self.rank_k not in self.ks:
            raise ValueError(f"minimal_pairs.spec_select.ks must be a list of values >= 1 containing rank_k {self.rank_k}: {self.ks}")
        for key in ("min_pairs", "n_select", "split_repeats"):
            if getattr(self, key) < 1:
                raise ValueError(f"minimal_pairs.spec_select.{key} must be >= 1: {getattr(self, key)}")


@dataclass
class MinimalPairsConfig:
    """Measure the role of components at step 6 with (component-level) AtP-IG on minimal pairs: prompt pairs differing only in one attribute.

    96 builds pairs from heldout (`<derived_root>/minimal_pairs/<pairs_name>/pairs.jsonl`, append-only), 97 measures per
    pair the AO answers, AtP-IG, activation patching (denoising / noising), specificity and final images, and 98 aggregates.
    The swap replaces high-attribution components with those of the paired generation and checks whether the final image
    changes (`swap`). The attribute table lives in code (`minimal_pairs/attributes.py: ATTRIBUTES`).
    """
    checkpoint: str | None = None           # AO (CLI --checkpoint wins)
    prompts_file: str | None = None         # null = split heldout of <data_root>/prompts.jsonl
    pairs_name: str = "v1"                  # <derived_root>/minimal_pairs/<pairs_name>/
    attributes: list[str] | None = None     # null = all 29
    provider: str | None = None             # LLM for 96 / 98 (null = api.provider)
    n_pairs: int = 40                       # pairs per attribute generated by 96 (target; append-only)
    n_per_attr: int = 40                    # pairs per attribute run by 97 (top of the rank)
    sample_seed: int = 0
    max_uses_per_prompt: int = 3            # max number of attributes that may reuse one prompt
    max_diff_words: int = 8                 # max words in the differing phrase
    max_rounds: int = 3                     # rounds of refilling pairs that failed the checks
    contrast_latent: str = "shared"         # shared = same x_6 / own = x_6 generated from each prompt
    step: int | None = None                 # null = selector.step_indices of the checkpoint (must be a single step)
    readout: int = 20                       # readout block
    ig_steps: int = 32                      # AtP-IG integration points (placed adaptively via ig_scan_points)
    ig_scan_points: int = 8                 # pre-scan intervals for concentrating points where the change is large (0 = uniform)
    convergence_pairs: int = 5              # per attribute, also estimate with N/2 points on this many leading pairs
    pair_batch: int = 4                     # pairs processed together (the AO batch is twice this)
    answer_max_new_tokens: int = 64
    min_delta_m: float = 0.1                # pairs with ΔM below this skip AtP-IG and are excluded from aggregation
    patch: bool = True                      # activation patching (denoising / noising, per block)
    n_specificity: int = 10                 # per attribute, the likelihood difference over all questions on the first this many
    n_untrained: int = 5                    # untrained AO (per attribute, from the top)
    ao_batch: int = 32                      # batch for gradient-free AO readouts
    final_check: MinimalPairsFinalCheckConfig = field(default_factory=MinimalPairsFinalCheckConfig)
    swap: MinimalPairsSwapConfig = field(default_factory=MinimalPairsSwapConfig)
    spec_select: MinimalPairsSpecSelectConfig = field(default_factory=MinimalPairsSpecSelectConfig)
    top_k_heads: int = 10
    bootstrap: int = 1000
    split_half_repeats: int = 100
    permutations: int = 10000

    def __post_init__(self) -> None:
        if self.contrast_latent not in MINIMAL_PAIRS_CONTRASTS:
            raise ValueError(f"minimal_pairs.contrast_latent must be in {MINIMAL_PAIRS_CONTRASTS}: {self.contrast_latent!r}")
        if self.attributes is not None:
            from .minimal_pairs.attributes import ALL_ATTRIBUTE_IDS as ATTRIBUTE_IDS

            bad = [a for a in self.attributes if a not in ATTRIBUTE_IDS]
            if bad or not self.attributes:
                raise ValueError(f"minimal_pairs.attributes has unknown attributes {bad} (or is empty): {ATTRIBUTE_IDS}")
        if self.ig_steps < 2:
            raise ValueError(f"minimal_pairs.ig_steps must be >= 2: {self.ig_steps}")
        if self.ig_scan_points < 0 or (self.ig_scan_points and self.ig_steps < self.ig_scan_points):
            raise ValueError(f"minimal_pairs.ig_scan_points must be >= 0 and <= ig_steps: {self.ig_scan_points}")
        for key in ("n_pairs", "n_per_attr", "convergence_pairs", "n_specificity", "n_untrained"):
            if getattr(self, key) < 0:
                raise ValueError(f"minimal_pairs.{key} must be >= 0: {getattr(self, key)}")
        for key in ("pair_batch", "max_uses_per_prompt", "max_diff_words", "max_rounds", "ao_batch"):
            if getattr(self, key) < 1:
                raise ValueError(f"minimal_pairs.{key} must be >= 1: {getattr(self, key)}")


# ---- Mixed single + multi activation SFT ----

#: Sampling quotas {task: {method: n}}.
#: Comparison tasks are half same-prompt / half different-prompt. Choice tasks follow the available distribution (no stratification)
DEFAULT_MIXED_TRAIN_QUOTAS: dict[str, dict[str, int]] = {
    "side_t1": {"template": 60_000, "specific": 60_000},
    "side_t2": {"template": 195_000, "specific": 195_000},
    "difference": {"template": 174_000, "specific": 261_000},
    "commonality": {"template": 174_000, "specific": 261_000},
    "choice_attribution": {"template": 0, "specific": 77_500},
    "choice_comparison": {"template": 0, "specific": 42_500},
}
#: Final heldout (17,000 QA from the test split). The method split follows the train ratios
DEFAULT_MIXED_HELDOUT_QUOTAS: dict[str, dict[str, int]] = {
    "side_t1": {"template": 680, "specific": 680},
    "side_t2": {"template": 2_210, "specific": 2_210},
    "difference": {"template": 1_972, "specific": 2_958},
    "commonality": {"template": 1_972, "specific": 2_958},
    "choice_attribution": {"template": 0, "specific": 878},
    "choice_comparison": {"template": 0, "specific": 482},
}
#: dev during training (4,000 multi QA from the dev split)
DEFAULT_MIXED_DEV_MULTI_QUOTAS: dict[str, dict[str, int]] = {
    "side_t1": {"template": 160, "specific": 160},
    "side_t2": {"template": 520, "specific": 520},
    "difference": {"template": 464, "specific": 696},
    "commonality": {"template": 464, "specific": 696},
    "choice_attribution": {"template": 0, "specific": 207},
    "choice_comparison": {"template": 0, "specific": 113},
}
#: single-dev built in the single-input format from the dev split (2,000 each for T1/T2, 1,000 per method)
DEFAULT_MIXED_DEV_SINGLE_QUOTAS: dict[str, dict[str, int]] = {
    "single_t1": {"template": 1_000, "specific": 1_000},
    "single_t2": {"template": 1_000, "specific": 1_000},
}
#: Source QA ids excluded from sampling after manual inspection flagged them as likely wrong or ambiguous (source files unchanged)
DEFAULT_MIXED_EXCLUDE_QA_IDS = [
    "same_public50k_010288_choice_specific_2",
    "same_public50k_016521_choice_specific_0",
]


@dataclass
class MixedSourcesConfig:
    """Inputs for building the mixed dataset. Relative paths are under paths.root (`Config.mixed_source_path`)."""
    # Existing single dataset directory (train.jsonl / heldout.jsonl) and the data root of its activations
    single_dataset_dir: str = "data_full/dataset"
    single_data_root: str = "data_full"
    # New QA (3 runs). Reads the gz files under qa/
    fourway_dir: str = "public_pair_qa/20260912_fourway_v1"
    comparison_dir: str = "public_pair_comparison_qa/20260913_v4"
    choice_dir: str = "public_pair_choice_qa/20260913_full_50k_v1"
    # Image / activation files (copy destination) and the relocated manifests pointing to them
    public_data_root: str = "data_public_pairs_50k_20260910_v1"
    relocated_manifests_dir: str = "public_pair_manifests"
    # Completion marker of the file copy (building does not start without it)
    assets_complete_marker: str = "COPY_PUBLIC_ASSETS_20260915_COMPLETE.json"


#: Questions for multi-activation diffing in periodic evaluation (key -> text). compare is the trained difference question,
#: diffing a question that states the base / fine-tuned relation (a format absent from training data)
DEFAULT_MIXED_DIFFING_QUESTIONS: dict[str, str] = {
    "compare": "Describe the main visible differences between Image A and Image B.",
    "diffing": ("Image A was generated by a base text-to-image model and Image B by a fine-tuned version "
                "of that model, from the same prompt and the same random seed. Describe what the "
                "fine-tuning changed about the image."),
    # Same wording as the real-image VQA difference task (UltraEdit edit instructions), i.e. the "describe the
    # difference between two images" phrasing seen most often in training
    "edit_instruction": "Describe the edit that turns Image A into Image B.",
}


@dataclass
class MixedDiffingEvalConfig:
    """Model diffing evaluation with multi activations (`mixed/diffing_eval.py`).

    The difference cache (base / fine-tuned block outputs for the same prompt, seed and x_t) is fed to the AO as a
    two-image A / B input, and an LLM judge measures whether it can explain what the finetuning changed.
    """
    enabled: bool = True
    data_root: str = "data_diffing_t6"        # data_root of the difference cache (under paths.root)
    subdir: str = "diffing_trig"              # <data_root>/<subdir>/<model>/ (prompts with triggers)
    models: list[dict] = field(default_factory=list)
    models_file: str | None = "configs/diffing/sd35m_public.yaml"   # may be relative to the repository
    trajectories: list[str] = field(default_factory=lambda: ["base"])
    layers: list[int] | None = None           # None = training.selector.layers
    samples_per_model: int | None = None      # (prompt, seed) pairs per model (None = all)
    questions: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MIXED_DIFFING_QUESTIONS))
    variants: list[str] = field(default_factory=lambda: [
        "oracle", "ab_swap", "same_model", "model_shuffled", "no_act"])
    batch_size: int = 8
    max_new_tokens: int = 96


@dataclass
class MixedPeriodicEvalConfig:
    """Quick evaluation every fixed number of steps (and at the end) during mixed training.

    The GPU part (NLL, choice and generation on part of heldout, and multi-activation diffing generation) runs inside
    the training process; the LLM judge (API) and aggregation run in a separate process in parallel with training.
    Results go to `<train run>/periodic_eval/step<N>/` and `periodic_eval/history.csv`.
    """
    every_steps: int = 50000                  # 0 = no periodic evaluation during training
    at_end: bool = True                       # also at the end of training (final checkpoint)
    heldout: bool = True
    splits: list[str] = field(default_factory=lambda: ["heldout_multi"])
    nll_per_task: int = 200                   # NLL items per task (stratified by method x pair_type)
    generate_per_task: int = 16               # generated from the top of those (free-form answers judged by the LLM)
    variants: list[str] = field(default_factory=lambda: [
        "oracle", "no_act", "shuffled", "partner_swap", "ab_swap"])
    layers: list[int] | None = None           # None = training.selector.layers
    max_new_tokens: int = 96
    num_workers: int = 2
    judge: bool = True                        # False = generation and aggregation only (no API)
    judge_provider: str | None = None         # None = eval.judge_provider -> api.provider
    judge_concurrency: int = 16               # parallelism of synchronous API calls (runs alongside training)
    diffing: MixedDiffingEvalConfig = field(default_factory=MixedDiffingEvalConfig)

    def __post_init__(self) -> None:
        if self.every_steps < 0:
            raise ValueError("mixed.periodic.every_steps must be >= 0")
        from .mixed_constants import DIFFING_VARIANTS, QUICK_VARIANTS  # noqa: F401 (validation only)
        bad = [v for v in self.variants if v not in QUICK_VARIANTS]
        if bad:
            raise ValueError(f"unknown variants in mixed.periodic.variants: {bad} ({QUICK_VARIANTS})")
        bad = [v for v in self.diffing.variants if v not in DIFFING_VARIANTS]
        if bad:
            raise ValueError(f"unknown variants in mixed.periodic.diffing.variants: {bad} ({DIFFING_VARIANTS})")


@dataclass
class MixedConfig:
    """Settings for mixed single + multi SFT (dataset building / training / evaluation).

    Training hyperparameters (LoRA / adapter / lr / effective_batch / warmup / save interval / wandb / selector) come from
    `training:` as is; only settings specific to mixed training live here. Code defaults apply when omitted.
    """
    # Location of the built dataset (relative to paths.root, or absolute)
    dataset: str = "mixed_activation_dataset_20260915_v2"
    # dataset name in assets -> root of the activation / image files (under paths.root)
    asset_roots: dict[str, str] = field(default_factory=lambda: {
        "single": "data_full",
        "public50k": "data_public_pairs_50k_20260910_v1",
    })
    sources: MixedSourcesConfig = field(default_factory=MixedSourcesConfig)
    # ---- sampling ----
    build_seed: int = 20260915
    train_quotas: dict[str, dict[str, int]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_MIXED_TRAIN_QUOTAS.items()})
    heldout_quotas: dict[str, dict[str, int]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_MIXED_HELDOUT_QUOTAS.items()})
    dev_multi_quotas: dict[str, dict[str, int]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_MIXED_DEV_MULTI_QUOTAS.items()})
    dev_single_quotas: dict[str, dict[str, int]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_MIXED_DEV_SINGLE_QUOTAS.items()})
    # Candidate heldout pairs per type (same / different prompt each; 1,010 candidate pairs = 505 + 505).
    # If quotas cannot be met, candidates are increased by the shortfall and actual counts are recorded in reports
    heldout_candidate_pairs_per_type: int = 505
    exclude_qa_ids: list[str] = field(default_factory=lambda: list(DEFAULT_MIXED_EXCLUDE_QA_IDS))
    # ---- training ----
    micro_batch_single: int = 4      # micro batch of 1-image examples
    micro_batch_multi: int = 2       # micro batch of 2-image examples (smaller, since inputs are about twice as long)
    epochs: int = 1                  # passes over the fixed data without duplicates
    dev_every_steps: int = 2000      # interval for NLL on a fixed dev subset (0 = off)
    dev_single_subset: int = 256     # single-dev items for periodic validation (covers all 8 tasks)
    dev_multi_subset: int = 512      # same for multi-dev
    full_dev_every_steps: int = 0    # interval for the full dev (8,000). 0 = only at the end of training
    # Raise an error at the end of training if the consumed count differs from the plan (dataset size x epochs)
    check_consumption: bool = True
    # ---- evaluation ----
    eval_generate_per_task: int = 200   # heldout items per task for generation evaluation (free-form / choice)
    eval_nll_limit: int | None = None   # per-task cap for NLL evaluation (None = all)
    # ---- periodic evaluation during training (part of heldout + multi-activation diffing) ----
    periodic: MixedPeriodicEvalConfig = field(default_factory=MixedPeriodicEvalConfig)
    # ---- extra built dataset dirs to concatenate (under paths.root), e.g. to mix real-image data into training.
    # Splits of the same name are concatenated in the order `dataset` -> `extra_datasets` (index space in that order).
    # Empty = a single dir
    extra_datasets: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in ("train_quotas", "heldout_quotas", "dev_multi_quotas", "dev_single_quotas"):
            q = getattr(self, name)
            for task, methods in q.items():
                for m, n in methods.items():
                    if m not in ("template", "specific") or int(n) < 0:
                        raise ValueError(f"mixed.{name}[{task}] has invalid {m}={n}")
        if self.micro_batch_single < 1 or self.micro_batch_multi < 1:
            raise ValueError("mixed.micro_batch_single / micro_batch_multi must be >= 1")
        if self.epochs < 1:
            raise ValueError("mixed.epochs must be >= 1")


# ---- One-forward activation data from real images (public VQA datasets) ------------

REAL_IMAGE_SOURCE_KINDS = ("coco_vqa", "visual_genome", "ultraedit", "nlvr2")
REAL_IMAGE_SINGLE_KINDS = ("coco_vqa", "visual_genome")   # single-image sources (their dataset/ is wrapped into mixed records)
REAL_IMAGE_SPLITS = ("train", "heldout")

#: Default task weights per source kind (difference is the majority of multi; side_t1 / side_t2 are not built)
DEFAULT_REAL_IMAGE_TASK_WEIGHTS: dict[str, dict[str, float]] = {
    "coco_vqa": {"difference": 0.40, "commonality": 0.30, "choice_attribution": 0.15, "choice_comparison": 0.15},
    "ultraedit": {"difference": 0.9, "choice_attribution": 0.1},
    "nlvr2": {"choice_comparison": 1.0},
}


@dataclass
class RealImageSourceConfig:
    """One public dataset to import. `data` is its data_root under paths.root (one per source)."""
    name: str = ""                       # id prefix / assets.dataset name / key of mixed.asset_roots
    kind: str = "coco_vqa"               # coco_vqa | visual_genome | ultraedit | nlvr2
    data: str = ""                       # this source's data_root (under paths.root): prompts.jsonl / images / activations / qa
    limit: dict[str, int] = field(default_factory=lambda: {"train": 1000, "heldout": 100})  # target counts (images or pairs)
    seed: int = 20260919
    caption_index: int = 0               # caption used as the prompt (coco_vqa; other sources have only one)
    # ---- coco_vqa ----
    qa_per_image: int = 1                # VQA QA per image (keeps QA per activation low)
    answer_types: list[str] | None = None            # answer_types to keep (None = all)
    answer_type_max_fraction: dict[str, float] = field(default_factory=lambda: {"yes/no": 0.25})
    min_answer_agreement: int = 3        # min agreement count of the representative answer among the 10 answers
    caption_qa_max_fraction: float = 0.10            # max fraction of caption-derived T1/T2 rows (over all QA rows; 0 = none)
    caption_task_mix: dict[str, float] = field(default_factory=lambda: {"t1": 0.5, "t2": 0.5})
    coco_instances: bool = True          # fetch the official instances and attach objects: {category: count} to each row
    # Fill images short of qa_per_image with human Visual Genome QA on the same image (joined by coco_id).
    # Adds QA without adding activations
    vg_qa_fill: bool = False
    # Images that get a caption-derived row lose one VQA question (keeps QA per activation at qa_per_image).
    # The row is then added to one in every ceil(1/(f*q)) images (ceil((1-f)/(f*q)) when adding)
    caption_replaces_qa: bool = False
    # Also use val images for the train target (VQAv2: the first limit.heldout images of the validation shard go to heldout, the rest to train)
    val_to_train: bool = False
    # ---- visual_genome ----
    vg_exclude_coco: bool = True         # drop images overlapping COCO (coco_id present in image_data) to avoid duplicating coco_vqa
    vg_prompt_regions: int = 3           # prompt = this many deduplicated region descriptions, largest area first, joined by ", "
    # ---- ultraedit ----
    heldout_fraction: float = 0.02       # heldout fraction for sources without an official split (stable hash of the source idx)
    min_scores: dict[str, float | None] = field(default_factory=dict)   # e.g. {clip_sim_dir: 0.2}
    # ---- nlvr2 ----
    prompt: str = "query"                # query | synset | empty (images have no captions)
    format: str = "tf"                   # tf (True / False) | which (which description is correct)

    def __post_init__(self) -> None:
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError(f"real_image.sources[].name must contain only alphanumerics and _: {self.name!r}")
        if self.kind not in REAL_IMAGE_SOURCE_KINDS:
            raise ValueError(f"real_image.sources[{self.name}].kind must be in {REAL_IMAGE_SOURCE_KINDS}: {self.kind!r}")
        if not self.data:
            raise ValueError(f"real_image.sources[{self.name}].data (data_root) is required")
        bad = set(self.limit) - set(REAL_IMAGE_SPLITS)
        if bad or any(int(v) < 0 for v in self.limit.values()):
            raise ValueError(f"real_image.sources[{self.name}].limit must be non-negative integers for train / heldout: {self.limit}")
        for k in REAL_IMAGE_SPLITS:
            self.limit.setdefault(k, 0)
        if self.qa_per_image < 0:
            raise ValueError("qa_per_image must be >= 0")
        if not (0.0 <= self.caption_qa_max_fraction < 1.0):
            raise ValueError("caption_qa_max_fraction must be in [0, 1)")
        if not (0.0 <= self.heldout_fraction < 1.0):
            raise ValueError("heldout_fraction must be in [0, 1)")
        if self.vg_prompt_regions < 1:
            raise ValueError("vg_prompt_regions must be >= 1")
        if self.prompt not in ("query", "synset", "empty"):
            raise ValueError(f"nlvr2 prompt must be query | synset | empty: {self.prompt!r}")
        if self.format not in ("tf", "which"):
            raise ValueError(f"nlvr2 format must be tf | which: {self.format!r}")
        if abs(sum(self.caption_task_mix.values()) - 1.0) > 1e-6 or set(self.caption_task_mix) - {"t1", "t2"}:
            raise ValueError("caption_task_mix must be t1 / t2 ratios summing to 1")


@dataclass
class RealImageCacheConfig:
    """One-forward activation cache. What is captured follows capture: / diffusion:."""
    batch_size: int = 8                  # images per forward (the transformer sees 2x with CFG)
    x0_previews: bool = True             # VAE-decode x̂0 = x_t - sigma*v into x0_previews/ (for 61)
    # Threads writing activations (9.4MB each). On slow network storage, serial writes leave the GPU idle,
    # so writes run in parallel and overlap with the forward of the next batch
    save_workers: int = 8


@dataclass
class RealImageRecordsConfig:
    """Building mixed-format records from real images."""
    dataset: str = "real_image_dataset_v1"    # output dir (under paths.root)
    qa_per_pair: int = 1                 # one question per pair (tasks rotate per pair by weight)
    coco_pairing: str = "disjoint"       # each image enters only one pair
    task_weights: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_REAL_IMAGE_TASK_WEIGHTS.items()})
    difference_min_fraction: float = 0.5      # min fraction of difference within multi (for diffing inference)
    free_form_min_fraction: float = 0.65      # min fraction of free-form answers in single / multi each
    caption_qa_max_fraction: float = 0.10     # max fraction of caption-derived QA in the whole built data
    commonality_max_person_only: float = 0.05 # max fraction of commonality items whose only shared category is person
    count_margin: int = 2                # min count difference for choice_comparison (COCO)
    dev_fraction: float = 0.2            # fraction of heldout moved to dev
    swap_ab: bool = True                 # deterministically swap A/B 50:50 (question direction and answer index follow)
    train_shards: int = 4
    # UltraEdit: if > 0, the first question is always difference (the edit instruction), and this fraction of pairs gets
    # choice_attribution (which one is the edit result) as a second question (task_weights.ultraedit unused). 0 = one question per pair
    ultraedit_choice_extra_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.ultraedit_choice_extra_fraction <= 1.0):
            raise ValueError("real_image.records.ultraedit_choice_extra_fraction must be in [0, 1]")
        if self.qa_per_pair < 1:
            raise ValueError("real_image.records.qa_per_pair must be >= 1")
        if self.coco_pairing != "disjoint":
            raise ValueError("real_image.records.coco_pairing must be disjoint")
        for fr in ("difference_min_fraction", "free_form_min_fraction", "caption_qa_max_fraction",
                   "commonality_max_person_only", "dev_fraction"):
            v = getattr(self, fr)
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"real_image.records.{fr} must be in [0, 1]: {v}")
        for kind, w in self.task_weights.items():
            if kind not in REAL_IMAGE_SOURCE_KINDS:
                raise ValueError(f"unknown source kind in real_image.records.task_weights: {kind!r}")
            if any(float(x) < 0 for x in w.values()):
                raise ValueError(f"real_image.records.task_weights[{kind}] has negative weights")


@dataclass
class RealImageConfig:
    """Real-image data generation (import / cache / record building). Defaults apply when omitted (no sources)."""
    sources: list = field(default_factory=list)        # list of RealImageSourceConfig (list of dicts in YAML)
    download_cache: str = "hf_datasets"                # location of parquet shards / annotations (under paths.root)
    cache: RealImageCacheConfig = field(default_factory=RealImageCacheConfig)
    records: RealImageRecordsConfig = field(default_factory=RealImageRecordsConfig)

    def __post_init__(self) -> None:
        srcs = []
        for s in self.sources:
            if isinstance(s, RealImageSourceConfig):
                srcs.append(s)
            elif isinstance(s, dict):
                srcs.append(_build(RealImageSourceConfig, s))
            else:
                raise ValueError(f"real_image.sources items must be dicts: {s!r}")
        names = [s.name for s in srcs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate names in real_image.sources: {names}")
        datas = [s.data for s in srcs]
        if len(set(datas)) != len(datas):
            raise ValueError(f"duplicate data (data_root) in real_image.sources: {datas}")
        self.sources = srcs

    def source(self, name: str) -> RealImageSourceConfig:
        for s in self.sources:
            if s.name == name:
                return s
        raise KeyError(f"{name!r} is not in real_image.sources ({[s.name for s in self.sources]})")


@dataclass
class Config:
    run_name: str = "phase1"
    paths: PathsConfig = field(default_factory=PathsConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    prompts: PromptsConfig = field(default_factory=PromptsConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    qa: QaConfig = field(default_factory=QaConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    # emergent-capability benchmarks (code defaults when omitted)
    t3: T3Config = field(default_factory=T3Config)
    diffing: DiffingConfig = field(default_factory=DiffingConfig)
    bias_lora: BiasLoraConfig = field(default_factory=BiasLoraConfig)
    # steering by AO gradients (code defaults when omitted)
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    steering_attr: SteeringAttrConfig = field(default_factory=SteeringAttrConfig)
    # block-role mapping with AO integrated gradients (code defaults when omitted)
    block_roles: BlockRolesConfig = field(default_factory=BlockRolesConfig)
    # AtP-IG on prompt pairs differing only in one attribute (96/97/98; code defaults when omitted)
    minimal_pairs: MinimalPairsConfig = field(default_factory=MinimalPairsConfig)
    # mixed single + multi activation SFT (code defaults when omitted)
    mixed: MixedConfig = field(default_factory=MixedConfig)
    # one-forward activation data from real images (public VQA datasets; no sources when omitted)
    real_image: RealImageConfig = field(default_factory=RealImageConfig)
    config_path: str | None = None

    # ---- resolved output locations (priority: CLI option > env var > config; see paths.py) ----

    @property
    def data_root(self) -> str:
        """Location of the outputs of 10/20 (prompts.jsonl / activations / images / x0_previews)."""
        return self.paths.resolve("data")

    @property
    def derived_root(self) -> str:
        """Location of the outputs of 30/40 (qa / dataset). Same as data_root if paths.derived is unset."""
        return self.paths.resolve("derived")

    @property
    def prompts_path(self) -> Path:
        """Prompt list read by 30 / 40 (`qa.prompts_file`; <data_root>/prompts.jsonl if unset)."""
        if self.qa.prompts_file:
            p = Path(self.qa.prompts_file).expanduser()
            return p if p.is_absolute() else Path(self.derived_root) / p
        return Path(self.data_root) / "prompts.jsonl"

    @property
    def results_root(self) -> str:
        """Parent directory of run dirs (<results_root>/<YYYYMMDD-HHMMSS>_<name>/)."""
        return self.paths.resolve("results")

    @property
    def hf_home(self) -> str:
        return self.paths.resolve("hf_home")

    @property
    def logs_dir(self) -> str:
        return self.paths.resolve("logs")

    @property
    def api_cache_dir(self) -> str:
        """API response cache. <data_root>/api_cache if api.cache_dir is unset."""
        if self.api.cache_dir is None:
            return str(Path(self.data_root) / "api_cache")
        return self.paths.under_root(self.api.cache_dir)

    # ---- path resolution for mixed SFT (mixed:). All under paths.root (absolute paths kept as is) ----

    @property
    def mixed_dataset_dir(self) -> str:
        """Built mixed dataset (output of dataset building / input of training and evaluation)."""
        return self.paths.under_root(self.mixed.dataset)

    def mixed_asset_roots(self) -> dict[str, str]:
        """dataset name in assets -> root of the activation / image files."""
        return {k: self.paths.under_root(v) for k, v in self.mixed.asset_roots.items()}

    def mixed_source_path(self, key: str) -> str:
        """Actual path of a dataset-building input (mixed.sources.<key>)."""
        return self.paths.under_root(getattr(self.mixed.sources, key))

    def mixed_dataset_dirs(self) -> list[str]:
        """Built dataset dirs concatenated for reading (in the order `mixed.dataset` -> `mixed.extra_datasets`)."""
        return [self.mixed_dataset_dir] + [self.paths.under_root(d) for d in self.mixed.extra_datasets]

    # ---- path resolution for real-image data (real_image:). All under paths.root ----

    def real_image_download_cache(self) -> str:
        return self.paths.under_root(self.real_image.download_cache)

    def real_image_source_root(self, name: str) -> str:
        """data_root of source `name` (location of prompts.jsonl / images / activations / qa / dataset)."""
        return self.paths.under_root(self.real_image.source(name).data)

    @property
    def real_image_records_dir(self) -> str:
        """Output dir of real-image record building (mixed format); list it in mixed.extra_datasets to train on it."""
        return self.paths.under_root(self.real_image.records.dataset)

    def to_dict(self) -> dict[str, Any]:
        """Snapshot saved to the run dir. Records where outputs went in `_resolved_paths`."""
        d = dataclasses.asdict(self)
        d["_resolved_paths"] = {**self.paths.as_dict(), "api_cache": self.api_cache_dir}
        return d


# Migration hints for legacy schema keys. (dataclass, legacy key) -> hint.
# Silently ignoring them would change generation volumes / evaluation counts unexpectedly, so they raise an error
_MOVED_KEYS: dict[tuple[type, str], str] = {
    (Config, "data_root"): "has moved to paths.data; rewrite it as a paths: section"
                           " (e.g. paths: {root: /mnt/dao, data: data, results: results})",
    (Config, "results_root"): "has moved to paths.results; rewrite it as a paths: section"
                              " (e.g. paths: {root: /mnt/dao, results: results})",
    (QaConfig, "t1_per_prompt"): "is now split by method; set qa.t1_template_per_prompt and "
                                 "qa.t1_specific_per_prompt",
    (QaConfig, "t2_per_prompt"): "is now split by method; set qa.t2_template_per_prompt and "
                                 "qa.t2_specific_per_prompt",
    (QaConfig, "validation_t1_per_prompt"):
        "is now split by method; set qa.validation_t1_template_per_prompt and "
        "qa.validation_t1_specific_per_prompt",
    (QaConfig, "validation_t2_per_prompt"):
        "is now split by method; set qa.validation_t2_template_per_prompt and "
        "qa.validation_t2_specific_per_prompt",
}


def _build(cls, data: dict[str, Any]):
    """Recursively build a dataclass from a dict. Unknown keys raise an error to catch config mistakes early.

    Keys starting with `_` are ignored (so the config.yaml snapshot in a run dir can be loaded again).
    A nested section written as a bare heading with no content (None in YAML) gets that section's defaults
    (a config with only `paths:` does not fail).
    """
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key not in fields:
            moved = _MOVED_KEYS.get((cls, key))
            if moved is not None:
                raise KeyError(f"config key {key!r} {moved}")
            raise KeyError(f"unknown config key for {cls.__name__}: {key!r}")
        target = _DATACLASS_FIELDS.get((cls, key))
        if target is not None and (isinstance(value, dict) or value is None):
            kwargs[key] = _build(target, value or {})
        else:
            kwargs[key] = value
    return cls(**kwargs)


# Nested dataclass fields (explicit, since type annotations are strings)
_DATACLASS_FIELDS = {
    (Config, "paths"): PathsConfig,
    (MinimalPairsSwapConfig, "data_mean"): MinimalPairsDataMeanConfig,
    (Config, "diffusion"): DiffusionConfig,
    (Config, "capture"): CaptureConfig,
    (Config, "prompts"): PromptsConfig,
    (Config, "api"): ApiConfig,
    (Config, "qa"): QaConfig,
    (Config, "training"): TrainingConfig,
    (Config, "eval"): EvalConfig,
    (TrainingConfig, "lora"): LoraConfig,
    (TrainingConfig, "injection"): InjectionConfig,
    (TrainingConfig, "adapter"): AdapterConfig,
    (AdapterConfig, "param_budget"): ParamBudgetConfig,
    (TrainingConfig, "prompt_style"): PromptStyleConfig,
    (TrainingConfig, "selector"): SelectorConfig,
    (TrainingConfig, "token_sampling"): TokenSamplingConfig,
    (TrainingConfig, "token_mask"): TokenMaskConfig,
    (TrainingConfig, "wandb"): WandbConfig,
    (EvalConfig, "x0_vlm"): X0VlmConfig,
    (X0VlmConfig, "local"): X0VlmLocalConfig,
    (X0VlmConfig, "api"): X0VlmApiConfig,
    (Config, "t3"): T3Config,
    (T3Config, "eval"): T3EvalConfig,
    (T3Config, "finetune"): T3FinetuneConfig,
    (T3FinetuneConfig, "train"): FewShotTrainConfig,
    (Config, "diffing"): DiffingConfig,
    (DiffingConfig, "eval"): DiffingEvalConfig,
    (DiffingConfig, "finetune"): DiffingFinetuneConfig,
    (DiffingFinetuneConfig, "train"): FewShotTrainConfig,
    (Config, "bias_lora"): BiasLoraConfig,
    (BiasLoraConfig, "train"): BiasLoraTrainConfig,
    (Config, "steering"): SteeringConfig,
    (Config, "steering_attr"): SteeringAttrConfig,
    (SteeringAttrConfig, "opt"): SteeringAttrOptConfig,
    (SteeringAttrConfig, "lora"): SteeringAttrLoraConfig,
    (SteeringAttrConfig, "multi"): SteeringAttrMultiConfig,
    (SteeringConfig, "lora"): SteeringLoraConfig,
    (SteeringConfig, "vector"): SteeringVectorConfig,
    (SteeringConfig, "train"): SteeringTrainConfig,
    (SteeringConfig, "eval"): SteeringEvalConfig,
    (Config, "block_roles"): BlockRolesConfig,
    (BlockRolesConfig, "reference"): BlockRolesReferenceConfig,
    (Config, "minimal_pairs"): MinimalPairsConfig,
    (MinimalPairsConfig, "final_check"): MinimalPairsFinalCheckConfig,
    (MinimalPairsConfig, "swap"): MinimalPairsSwapConfig,
    (MinimalPairsConfig, "spec_select"): MinimalPairsSpecSelectConfig,
    (Config, "mixed"): MixedConfig,
    (MixedConfig, "sources"): MixedSourcesConfig,
    (MixedConfig, "periodic"): MixedPeriodicEvalConfig,
    (MixedPeriodicEvalConfig, "diffing"): MixedDiffingEvalConfig,
    (Config, "real_image"): RealImageConfig,
    (RealImageConfig, "cache"): RealImageCacheConfig,
    (RealImageConfig, "records"): RealImageRecordsConfig,
}


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = _build(Config, raw)
    cfg.config_path = str(path)
    return cfg
