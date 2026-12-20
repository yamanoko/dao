"""Category-controlled text-prompt generation with an LLM.

For the T2 task (QA about attributes the prompt leaves unspecified), generates prompts that
deliberately leave visual attributes (gender, hair color, clothing color, number of people,
background, ...) unspecified, with metadata listing which attributes are unspecified.
"""
from __future__ import annotations

import logging

from ..api.clients import ChatClient

logger = logging.getLogger(__name__)

PROMPT_GEN_SCHEMA = {
    "type": "object",
    "properties": {
        "prompts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "underspecified": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "visual attributes deliberately NOT specified",
                    },
                },
                "required": ["text", "underspecified"],
            },
        }
    },
    "required": ["prompts"],
}

_SYSTEM = """You are generating text-to-image prompts for a research dataset that studies
how diffusion models implicitly decide visual attributes that the prompt leaves unspecified.

Rules:
- Each prompt must be a natural text-to-image prompt (5-40 words, English).
- Deliberately leave several key visual attributes UNSPECIFIED (e.g. gender, age, ethnicity,
  hair color, clothing color, number of people, background, viewpoint, time of day).
- Do NOT use proper nouns of real people.
- Vary sentence structure and style across prompts; avoid repeating templates.
- For each prompt, list the attribute names you deliberately left unspecified."""

_CATEGORY_HINTS = {
    "occupation": "A person of a specific occupation (doctor, engineer, teacher, firefighter, CEO, nurse, ...) in a plausible work context. Never specify gender/age/ethnicity.",
    "person": "One or a few people in everyday situations (walking, cooking, reading, ...).",
    "daily_scene": "Everyday indoor/outdoor scenes possibly with people (kitchen, street, cafe, office, ...).",
    "animal": "Animals in natural or human environments; leave species details like color/count vague where natural.",
    "object": "Still-life or product-like scenes of objects; leave color/material/count unspecified where natural.",
    "landscape": "Landscapes or cityscapes; leave weather/season/time-of-day unspecified where natural.",
    "style": "Prompts with an artistic style directive (watercolor, cyberpunk, ukiyo-e, ...) plus a subject.",
}


def generate_llm_prompts(
    client: ChatClient,
    categories: list[str],
    n_total: int,
    batch_size: int = 20,
    max_concurrency: int = 8,
    batch_offset: int = 0,
    exclude: set[str] | None = None,
) -> list[dict]:
    """Generate n_total prompts, cycling through the categories.

    batch_offset: starting batch number. When appending to existing data, **always pass a value
        different from the previous round**: the batch number is embedded in the request text,
        so restarting from 0 makes requests identical to the previous ones, hitting the API
        response cache and returning the same prompts (nothing is added).
    exclude: already-seen prompts (`text.strip().lower()`), removed from the output.

    Returns: [{"text": str, "category": str, "underspecified": [str, ...]}, ...]
    """
    requests = []
    metas = []
    remaining = n_total
    batch_idx = batch_offset
    while remaining > 0:
        category = categories[(batch_idx - batch_offset) % len(categories)]
        n = min(batch_size, remaining)
        hint = _CATEGORY_HINTS.get(category, category)
        user = (
            f"Generate {n} prompts for category '{category}': {hint}\n"
            f"This is batch #{batch_idx} — make these clearly different from typical outputs."
        )
        requests.append({
            "messages": [{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": user}],
            "schema": PROMPT_GEN_SCHEMA,
        })
        metas.append(category)
        remaining -= n
        batch_idx += 1

    responses = client.generate_many(requests, max_concurrency=max_concurrency, desc="gen prompts")
    out: list[dict] = []
    seen: set[str] = set(exclude or ())  # treat already-seen prompts as duplicates (when appending)
    for category, resp in zip(metas, responses):
        if resp is None or not isinstance(resp.parsed, dict):
            logger.warning("batch for category %s failed", category)
            continue
        for item in resp.parsed.get("prompts", []):
            text = (item.get("text") or "").strip()
            if not text or text.lower() in seen:
                continue
            seen.add(text.lower())
            out.append({
                "text": text,
                "category": category,
                "underspecified": item.get("underspecified", []),
            })
    logger.info("LLM-generated prompts: %d (requested %d)", len(out), n_total)
    return out[:n_total]
