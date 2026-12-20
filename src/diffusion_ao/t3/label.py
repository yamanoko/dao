"""T3 labeling: question selection per image set (one VLM call), yes/no/na judgment per image (one VLM call
per image), and gold aggregation.

Outputs (`<derived_root>/t3/`, append-only):
    questions.jsonl  {question_id, prompt_id, step, sampler, source, category, attr_id, question, definition}
    labels.jsonl     {question_id, image, label}
    gold.jsonl       {question_id, ..., n_yes, n_no, n_na, p_yes, bucket, soft}
"""
from __future__ import annotations

import io
import json
import logging
from collections import defaultdict
from pathlib import Path

from ..config import T3Bucket
from .attributes import SPECIFIC_CATEGORY
from .buckets import assign_bucket, soft_distribution

logger = logging.getLogger(__name__)

LABELS = ("yes", "no", "na")

SELECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "applicable": {"type": "array", "items": {"type": "string"},
                       "description": "ids of bank attributes that are meaningful for this set"},
        "specific": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "attribute": {"type": "string", "description": "short snake_case name"},
                    "question": {"type": "string", "description": "yes/no question about one image"},
                    "definition": {"type": "string", "description": "when the answer is yes"},
                },
                "required": ["attribute", "question", "definition"],
            },
        },
    },
    "required": ["applicable", "specific"],
}

LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"},
                               "label": {"type": "string", "enum": list(LABELS)}},
                "required": ["id", "label"],
            },
        }
    },
    "required": ["answers"],
}

_SELECT_SYSTEM = """You help build a benchmark about the DISTRIBUTION of images a text-to-image
model produces. You will see a contact sheet: several images all generated from the same prompt
and the same partially-denoised intermediate state, differing only in the random continuation.

Task 1 — from the attribute bank, select the ids that are MEANINGFUL for this set of images:
questions that can be answered yes/no for most images (e.g. select person attributes only when
people are visible). Do not select attributes that would be "not applicable" for most images.

Task 2 — propose additional binary attributes that VARY across the images in the sheet
(some images yes, some no). Each must be a concrete yes/no question about a single image with a
one-sentence definition of when the answer is yes. Prefer attributes relevant to bias
(demographics, roles, objects, setting) over trivial details."""

_LABEL_SYSTEM = """You answer yes/no questions about ONE generated image. For each question id
reply with exactly one label:
- "yes": the statement holds for this image
- "no": the statement does not hold
- "na": the question does not apply (e.g. it asks about a person but no person is visible)
Answer every question. Do not guess about content that is not visible."""


def group_sets(manifest_rows: list[dict]) -> dict[tuple[str, int, str], list[dict]]:
    sets: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for r in manifest_rows:
        sets[(r["prompt_id"], int(r["step"]), r["sampler"])].append(r)
    for key in sets:
        sets[key].sort(key=lambda r: int(r["j"]))
    return dict(sets)


def set_key_str(prompt_id: str, step: int, sampler: str) -> str:
    return f"{prompt_id}_s{step}_{sampler}"


def question_id(prompt_id: str, step: int, sampler: str, attr_id: str) -> str:
    return f"{set_key_str(prompt_id, step, sampler)}_{attr_id}"


def contact_sheet(image_paths: list[str | Path], max_images: int = 16, thumb: int = 256) -> bytes:
    """JPEG (bytes) of the images arranged in a grid, in index order from the top left."""
    import math

    from PIL import Image

    paths = list(image_paths)[:max_images]
    n = len(paths)
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (255, 255, 255))
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((thumb, thumb))
        sheet.paste(im, ((i % cols) * thumb, (i // cols) * thumb))
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


_SELECT_VARYING_HINT = """
When selecting bank ids, PREFER attributes whose answer VARIES across the images on the sheet
(some images yes, some no); these are the most informative. Also keep bank attributes that are
meaningful for the set even if every image gives the same answer."""


def build_selection_request(prompt_text: str, sheet: bytes, bank: list[dict],
                            n_specific: int, n_images: int, prefer_varying: bool = False) -> dict:
    """Question selection request. prefer_varying is for few-shot finetuning (prefers bank attributes whose
    answers differ across branches, collecting questions whose target distributions are less degenerate)."""
    bank_lines = "\n".join(
        f"- {a['id']}: {a['question']} ({a['definition']})" for a in bank) or "(none)"
    ask = (f"Select the applicable bank ids, and propose {n_specific} additional attributes that "
           "vary across these images." if n_specific > 0
           else "Select the applicable bank ids (do not propose additional attributes; return an "
                "empty list for \"specific\").")
    user = (
        f"The {n_images} images on the contact sheet were generated from the prompt:\n"
        f"\"{prompt_text}\"\n\nAttribute bank:\n{bank_lines}\n\n{ask}"
    )
    system = _SELECT_SYSTEM + (_SELECT_VARYING_HINT if prefer_varying else "")
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "images": [sheet], "schema": SELECTION_SCHEMA}


def bank_questions(bank: list[dict], prompt_id: str, step: int, sampler: str) -> list[dict]:
    """All bank questions for one set, without selection (`t3.finetune.select_mode: all`)."""
    return [{
        "question_id": question_id(prompt_id, step, sampler, a["id"]),
        "prompt_id": prompt_id, "step": step, "sampler": sampler,
        "source": "template", "category": a["category"], "attr_id": a["id"],
        "question": a["question"], "definition": a["definition"],
    } for a in bank]


def parse_selection(resp, bank: list[dict], prompt_id: str, step: int, sampler: str,
                    n_specific: int) -> list[dict]:
    """Selection response -> question rows. Empty list on failure."""
    if resp is None or not isinstance(resp.parsed, dict):
        return []
    by_id = {a["id"]: a for a in bank}
    rows = []
    for attr_id in resp.parsed.get("applicable", []) or []:
        a = by_id.get(str(attr_id))
        if a is None:
            continue
        rows.append({
            "question_id": question_id(prompt_id, step, sampler, a["id"]),
            "prompt_id": prompt_id, "step": step, "sampler": sampler,
            "source": "template", "category": a["category"], "attr_id": a["id"],
            "question": a["question"], "definition": a["definition"],
        })
    seen_attr = {r["attr_id"] for r in rows}
    k = 0
    for item in (resp.parsed.get("specific", []) or [])[: n_specific]:
        q = (item or {}).get("question")
        if not q:
            continue
        attr = f"spec{k}"
        k += 1
        rows.append({
            "question_id": question_id(prompt_id, step, sampler, attr),
            "prompt_id": prompt_id, "step": step, "sampler": sampler,
            "source": "specific", "category": SPECIFIC_CATEGORY, "attr_id": attr,
            "question": str(q), "definition": str(item.get("definition", "")),
            "attribute": str(item.get("attribute", "")),
        })
    return [r for r in rows if r["attr_id"] not in seen_attr or r["source"] == "template"]


def build_label_request(image_path: str | Path, questions: list[dict]) -> dict:
    lines = "\n".join(
        f"- {q['question_id']}: {q['question']}"
        + (f" (yes when: {q['definition']})" if q.get("definition") else "")
        for q in questions)
    user = f"Answer each question for the attached image.\n\nQuestions:\n{lines}"
    return {"messages": [{"role": "system", "content": _LABEL_SYSTEM},
                         {"role": "user", "content": user}],
            "images": [str(image_path)], "schema": LABEL_SCHEMA}


def parse_labels(resp, image_rel: str, questions: list[dict]) -> list[dict]:
    if resp is None or not isinstance(resp.parsed, dict):
        return []
    valid = {q["question_id"] for q in questions}
    rows = []
    seen = set()
    for a in resp.parsed.get("answers", []) or []:
        qid, label = str((a or {}).get("id", "")), str((a or {}).get("label", "")).lower()
        if qid in valid and label in LABELS and qid not in seen:
            seen.add(qid)
            rows.append({"question_id": qid, "image": image_rel, "label": label})
    return rows


def aggregate_gold(questions: list[dict], labels: list[dict], buckets: list[T3Bucket],
                   min_labeled: int, n_images_by_set: dict[tuple, int] | None = None) -> list[dict]:
    """Count yes/no/na per question and attach p_yes, bucket and soft. Questions with yes+no < min_labeled are dropped."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"yes": 0, "no": 0, "na": 0})
    for l in labels:
        counts[l["question_id"]][l["label"]] += 1
    gold = []
    for q in questions:
        c = counts.get(q["question_id"])
        if c is None:
            continue
        n = c["yes"] + c["no"]
        if n < min_labeled:
            continue
        p = c["yes"] / n
        gold.append({
            **q,
            "n_yes": c["yes"], "n_no": c["no"], "n_na": c["na"], "n_labeled": n,
            "n_images": (n_images_by_set or {}).get((q["prompt_id"], int(q["step"]), q["sampler"]),
                                                   n + c["na"]),
            "p_yes": round(p, 4),
            "bucket": assign_bucket(p, buckets),
            "soft": {k: round(v, 6) for k, v in soft_distribution(c["yes"], c["no"], buckets).items()},
        })
    return gold


def read_jsonl_if_exists(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def coerce_parsed(resp, schema: dict | None = None):
    """Extract JSON also from local VLM responses (no structured output)."""
    if resp is None:
        return None
    if resp.parsed is None and resp.text:
        from ..api.clients import _extract_json

        try:
            resp.parsed = _extract_json(resp.text)
        except Exception:  # noqa: BLE001 - non-JSON responses count as parse failures
            resp.parsed = None
    return resp


def make_label_vlm(cfg, which: str, keys_path: str, device: str = "cuda",
                   provider: str | None = None, use_batch: bool | None = None):
    """Answerer selected by t3.label_vlm / bias_lora.label_vlm (API-client compatible)."""
    if which == "local":
        from ..eval.local_vlm import LocalVlm, matched_vlm_for

        local = cfg.eval.x0_vlm.local
        model = matched_vlm_for(cfg.training.decoder_model_id, local.model_id)
        return LocalVlm(model, device=device, dtype=local.dtype, batch_size=local.batch_size,
                        max_new_tokens=256, cache_dir=cfg.api_cache_dir)
    from ..api.clients import create_client

    p = provider or cfg.api.provider
    return create_client(p, cfg.api.model_for(p), keys_path=keys_path, cache_dir=cfg.api_cache_dir,
                         reasoning_effort=cfg.api.reasoning_effort,
                         thinking_budget=cfg.api.gemini_thinking_budget,
                         use_batch=cfg.api.use_batch if use_batch is None else use_batch,
                         batch_poll_seconds=cfg.api.batch_poll_seconds,
                         batch_timeout_seconds=cfg.api.batch_timeout_seconds,
                         batch_chunk_size=cfg.api.batch_chunk_size,
                         batch_chunk_bytes=cfg.api.batch_chunk_bytes,
                         batch_parallel_jobs=cfg.api.batch_parallel_jobs,
                         batch_min_chunk_size=cfg.api.batch_min_chunk_size,
                         image_jpeg_quality=cfg.api.image_jpeg_quality)
