"""Loaders for public prompt collections.

- DiffusionDB (CC0): datasets>=4.0 dropped loading scripts, so metadata.parquet is fetched
  directly with hf_hub_download. Can be filtered by NSFW score.
- PartiPrompts (Apache 2.0, 1632 prompts): the repository is a single TSV, also fetched with
  hf_hub_download (datasets/dill do not work on Python 3.14).
- Midjourney / Lexica (SD prompts) / COCO captions / Conceptual Captions: each is a single
  parquet with a text column, read by the shared `_load_parquet_prompts`. They diversify
  prompt origins (real user prompts / photo captions / web alt-text) for a more realistic
  and diverse distribution.

All loaders apply `_usable` (<= 300 chars, >= 3 words, ASCII) and exclusion of already-seen
prompts; `exclude` is removed from the pool **before** sampling (so appended data does not
overlap previous rounds).
"""
from __future__ import annotations

import logging
import random
import re

logger = logging.getLogger(__name__)

_WS = re.compile(r"\s+")


def _clean(text: str) -> str:
    return _WS.sub(" ", text).strip()


def norm_text(text: str) -> str:
    """Deduplication key (whitespace-normalized, lowercased); also used for already-seen checks when appending."""
    return _clean(text).lower()


def _usable(text: str, min_words: int = 3, max_chars: int = 300) -> bool:
    if len(text) > max_chars or len(text.split()) < min_words:
        return False
    try:
        text.encode("ascii")
    except UnicodeEncodeError:
        return False  # non-English prompts are excluded
    return True


def load_diffusiondb_prompts(
    n: int, nsfw_threshold: float = 0.2, seed: int = 0, exclude: set[str] | None = None
) -> list[dict]:
    """Sample real user prompts from DiffusionDB.

    exclude: already-seen prompts (`norm_text` keys). Removed from the pool **before** sampling,
        so resampling with the same seed does not overlap previous rounds (required when appending).

    Returns: [{"text": str, "category": "diffusiondb", "underspecified": [], "nsfw_score": float}]
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="poloclub/diffusiondb", filename="metadata.parquet", repo_type="dataset"
    )
    df = pd.read_parquet(path, columns=["prompt", "image_nsfw"])
    df = df.dropna(subset=["prompt"])
    df = df[df["image_nsfw"] < nsfw_threshold]
    prompts = df["prompt"].map(_clean)
    mask = prompts.map(_usable)
    sub = pd.DataFrame({"prompt": prompts[mask], "nsfw": df.loc[mask, "image_nsfw"]})
    sub = sub.drop_duplicates(subset="prompt")
    n_pop = len(sub)
    if exclude:
        sub = sub[~sub["prompt"].map(norm_text).isin(exclude)]
    n_avail = len(sub)
    if n_avail > n:
        sub = sub.sample(n=n, random_state=seed)
    logger.info("DiffusionDB: sampled %d (pool after filtering %d -> after exclusion %d)",
                len(sub), n_pop, n_avail)
    return [
        {"text": r.prompt, "category": "diffusiondb", "underspecified": [],
         "nsfw_score": float(r.nsfw)}
        for r in sub.itertuples()
    ]


def load_parti_prompts(n: int, seed: int = 0, exclude: set[str] | None = None) -> list[dict]:
    """Sample PartiPrompts.

    exclude: already-seen prompts (`norm_text` keys). The pool has only 1407 prompts after
        filtering, so repeated appends exhaust it (the caller must fill any shortfall).
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id="nateraw/parti-prompts", filename="PartiPrompts.tsv", repo_type="dataset"
    )
    df = pd.read_csv(path, sep="\t").dropna(subset=["Prompt", "Category"])
    rows = [
        {"text": _clean(r.Prompt), "category": f"parti/{r.Category}",
         "underspecified": []}
        for r in df.itertuples()
        if _usable(_clean(r.Prompt))
    ]
    n_pop = len(rows)
    if exclude:
        rows = [r for r in rows if norm_text(r["text"]) not in exclude]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if n > len(rows):
        logger.warning("PartiPrompts: requested %d but the pool has only %d "
                       "(after exclusion); the caller must fill the shortfall", n, len(rows))
    logger.info("PartiPrompts: sampled %d (pool %d -> after exclusion %d)",
                min(n, len(rows)), n_pop, len(rows))
    return rows[:n]


# User-submitted prompt collections (Midjourney / Lexica) have no NSFW score, so a simple
# keyword filter is used. Generated images are later sent to a VLM/LLM, where explicit content
# is rejected by safety filters and wastes GPU time. Not exhaustive; it only removes obvious cases.
_NSFW_WORDS = frozenset("""
nsfw nude nudes naked topless nipple nipples porn porno pornographic hentai erotic erotica
sex sexy sexual lingerie underwear bikini cleavage boobs breasts butt buttocks ass genitals
penis vagina masturbat orgasm fetish bdsm bondage explicit xxx 18+ onlyfans camgirl stripper
""".split())


def _nsfw_free(text: str) -> bool:
    """True if no obvious NSFW word is present (word-level match to avoid substring false positives)."""
    words = {w.strip(".,!?;:()[]\"'") for w in text.lower().split()}
    return not (words & _NSFW_WORDS)


def _load_parquet_prompts(
    repo_id: str,
    filename: str,
    column: str,
    category: str,
    n: int,
    seed: int = 0,
    exclude: set[str] | None = None,
    nsfw_filter: bool = True,
) -> list[dict]:
    """Shared loader that samples prompts from a single parquet with a text column.

    exclude: already-seen prompts (`norm_text` keys), removed from the pool before sampling.
    nsfw_filter: True for user-submitted sets; unnecessary but harmless for captions (COCO/CC).
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    df = pd.read_parquet(path, columns=[column]).dropna(subset=[column])
    texts = df[column].map(_clean)
    mask = texts.map(_usable)
    if nsfw_filter:
        mask &= texts.map(_nsfw_free)
    sub = pd.Series(texts[mask].unique())
    n_pop = len(sub)
    if exclude:
        sub = sub[~sub.map(norm_text).isin(exclude)]
    n_avail = len(sub)
    if n_avail > n:
        sub = sub.sample(n=n, random_state=seed)
    elif n_avail < n:
        logger.warning("%s: requested %d but the pool has only %d (after exclusion); "
                       "the caller must fill the shortfall", category, n, n_avail)
    logger.info("%s: sampled %d (pool after filtering %d -> after exclusion %d)",
                category, len(sub), n_pop, n_avail)
    return [{"text": t, "category": category, "underspecified": []} for t in sub]


def load_midjourney_prompts(
    n: int, seed: int = 0, exclude: set[str] | None = None
) -> list[dict]:
    """Real Midjourney user prompts (succinctly/midjourney-prompts, ~246k)."""
    return _load_parquet_prompts(
        "succinctly/midjourney-prompts", "data/train-00000-of-00001.parquet",
        "text", "midjourney", n, seed, exclude, nsfw_filter=True,
    )


def load_lexica_prompts(n: int, seed: int = 0, exclude: set[str] | None = None) -> list[dict]:
    """Stable Diffusion prompts collected from Lexica (Gustavosta, ~82k)."""
    return _load_parquet_prompts(
        "Gustavosta/Stable-Diffusion-Prompts", "data/train.parquet",
        "Prompt", "lexica", n, seed, exclude, nsfw_filter=True,
    )


def load_coco_captions(n: int, seed: int = 0, exclude: set[str] | None = None) -> list[dict]:
    """COCO captions (~414k): natural-language descriptions of everyday photos."""
    return _load_parquet_prompts(
        "sentence-transformers/coco-captions", "pair/train-00000-of-00001.parquet",
        "caption1", "coco", n, seed, exclude, nsfw_filter=False,
    )


def load_conceptual_captions(
    n: int, seed: int = 0, exclude: set[str] | None = None
) -> list[dict]:
    """Conceptual Captions web alt-text (~2.67M in one shard; 5.34M in total)."""
    return _load_parquet_prompts(
        "google-research-datasets/conceptual_captions",
        "unlabeled/train-00000-of-00002.parquet",
        "caption", "conceptual", n, seed, exclude, nsfw_filter=False,
    )
