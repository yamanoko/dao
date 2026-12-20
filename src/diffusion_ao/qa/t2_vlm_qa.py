"""T2 specific QA: the VLM generates QA about attributes visible in the generated image but **not specified
in the prompt**.

The VLM gets the final image + the prompt and returns structured QA about unspecified attributes (gender,
hair color, clothing color, number of people, background, viewpoint, ...). Answers may be directly visible
or follow with certainty from visible evidence (wet streets and open umbrellas -> rain); questions whose
answer depends on interpretation are not allowed. Asking about what the prompt states could be answered
with T1-like information, so the prompt text is passed and questions are restricted to unspecified
attributes (unlike the template method `template_qa.py`, which shows only the image).

Questions are prompt-specific, so mix with the template method (ratio set by
`qa.t2_template_per_prompt` / `qa.t2_specific_per_prompt`).

Absence questions (asking whether something not shown is present; answer no / none) are forbidden by
default and requested (one each) only for a `qa.t2_absence_rate` fraction of requests chosen by a hash of
the prompt ID (kept small to avoid overfitting to the answer "No").
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SPECIFIC_KIND = "unspecified_attribute"

T2_SCHEMA = {
    "type": "object",
    "properties": {
        "qas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer_free": {"type": "string"},
                    "attribute": {"type": "string",
                                  "description": "attribute name, e.g. gender, hair_color, num_people"},
                    "is_absence": {"type": "boolean",
                                   "description": "true only for the requested absence question"},
                },
                "required": ["question", "answer_free", "attribute", "is_absence"],
            },
        }
    },
    "required": ["qas"],
}

_SYSTEM = """You create question-answer pairs about a generated image: attributes that are visible
in it, or that follow with certainty from what is visible, and that were NOT specified in the
text prompt used to generate it.

Rules:
- Only ask about attributes the prompt leaves unspecified (e.g. if the prompt says "a doctor",
  age/hair color/clothing color/background ARE valid topics; if it says "a woman in red", her
  gender and clothing color are NOT).
- Only include questions that have a definite answer: anyone who looks at the image carefully
  would arrive at the same answer. The answer may be directly visible, or it may follow with
  certainty from logical reasoning over visible evidence (e.g. "What is the weather like?" ->
  "It is raining" when the streets are wet and people hold open umbrellas; "What is the person's
  job?" -> "A chef" when they wear a chef's uniform and are cooking in a restaurant kitchen).
- Do NOT ask questions whose answer depends on how one looks at the image or could reasonably be
  answered in more than one way (e.g. a color between two named colors, an emotion or intent not
  clearly shown, a detail too small or too occluded to make out, subjective judgments).
- Do NOT create questions that can be answered by guessing from the question text alone,
  without the prompt or the image: the question must not contain or hint at its answer
  (e.g. "What color is the red car?"), and the answer must not be the obvious default that
  anyone would guess (e.g. "What color is the sky?" -> "blue", "How many heads does the
  person have?", or a yes/no question whose answer is implied by how it is phrased).
  Do not ask about things that are the same for almost every instance, such as how many
  eyes, ears, legs or horns a person or creature has, or the color of a lab coat or chef's
  uniform.
- Do NOT ask absence questions (asking whether something is present when it is not, so that
  the answer is "no", "none" or "not present"), unless the request explicitly asks for one.
  Set is_absence=false for every other question.
- Each QA has a free-form answer, as long as needed to state it precisely. A question may
  cover several attributes at once (e.g. the overall setting of the scene).
- attribute: a short snake_case attribute name (hair_color, clothing_color, num_people,
  background, viewpoint, time_of_day, ...). If the question covers several attributes,
  use one name that summarizes them (scene_setting, ...).
- Attributes may be local (an object's color) or global/diffuse (background, lighting,
  viewpoint, overall style) — both are welcome."""


_ABSENCE_REQUEST = (
    "\n\nExactly ONE of the question-answer pairs must be an absence question: ask about an "
    "object or attribute that commonly appears in this kind of scene but is clearly NOT present "
    "in this image (the answer states that it is absent). Set is_absence=true for that pair only."
)


def absence_selected(prompt_id: str, rate: float) -> bool:
    """Whether this prompt's request should include one absence question (deterministic per prompt).

    Uses a hash of the ID rather than randomness so the same prompts are chosen on refill and reruns.
    """
    if rate <= 0:
        return False
    h = int(hashlib.sha1(f"absence:{prompt_id}".encode()).hexdigest()[:8], 16)
    return h / 2**32 < rate


def build_t2_requests(
    prompt_recs: list[dict], image_paths: list[str | Path], n_qa: int,
    absence_rate: float = 0.0,
) -> list[dict]:
    requests = []
    for rec, img in zip(prompt_recs, image_paths):
        hints = ""
        if rec.get("underspecified"):
            hints = ("\nAttributes known to be deliberately unspecified: "
                     + ", ".join(rec["underspecified"]))
        user = (
            f"The attached image was generated from this prompt:\n\"{rec['text']}\"{hints}\n\n"
            f"Generate {n_qa} question-answer pairs about visible attributes that the prompt "
            f"does not specify."
        )
        if absence_selected(rec["id"], absence_rate):
            user += _ABSENCE_REQUEST
        requests.append({
            "messages": [{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": user}],
            "images": [str(img)],
            "schema": T2_SCHEMA,
        })
    return requests


def parse_t2_responses(
    prompt_recs: list[dict], responses: list, absence_rate: float = 0.0
) -> list[dict]:
    """Responses -> QA rows. Absence questions are kept (at most one per response) only for selected prompts."""
    out = []
    n_dropped = 0
    for rec, resp in zip(prompt_recs, responses):
        if resp is None or not isinstance(resp.parsed, dict):
            logger.warning("T2 QA generation failed: %s", rec["id"])
            continue
        allow_absence = absence_selected(rec["id"], absence_rate)
        for qa in resp.parsed.get("qas", []):
            if not qa.get("question") or not qa.get("answer_free"):
                continue
            is_absence = qa.get("is_absence") is True
            if is_absence:
                if not allow_absence:
                    n_dropped += 1
                    continue
                allow_absence = False  # at most one per response
            out.append({
                "prompt_id": rec["id"],
                "task": "t2",
                "kind": SPECIFIC_KIND,
                "q_id": None,
                "question": qa["question"],
                "answer_free": qa["answer_free"],
                "attribute": qa.get("attribute"),
                "is_absence": is_absence,
            })
    if n_dropped:
        logger.info("T2 specific QA: dropped %d unrequested absence questions", n_dropped)
    return out
