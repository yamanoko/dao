"""T1 specific QA: the LLM generates QA (both question and answer) about the prompt content.

Questions are prompt-specific, so training on these alone lets the decoder guess the answer from the
question text. Mix with the template method (`template_qa.py`; ratio set by
`qa.t1_template_per_prompt` / `qa.t1_specific_per_prompt`).

Questions are limited to what the prompt states, but the generated image is attached with the constraint
"do not use content that contradicts the image as an answer" (points where the T2I model did not follow the
prompt are never gold). Answers may be stated explicitly or follow with certainty from the prompt (no
questions whose answer depends on interpretation). QA guessable from the question alone is forbidden at
generation time and also dropped by the Blind filter (qa/blind_filter.py).
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SPECIFIC_KIND = "content"

T1_SCHEMA = {
    "type": "object",
    "properties": {
        "qas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer_free": {"type": "string"},
                },
                "required": ["question", "answer_free"],
            },
        }
    },
    "required": ["qas"],
}

_SYSTEM = """You create question-answer pairs about the CONTENT of a text-to-image prompt.
The image generated from the prompt is attached for reference.

Rules:
- Questions must be answerable from the prompt text alone (subject, attributes stated in the
  prompt, style, scene). Do not ask about attributes the prompt does not specify.
- Only include questions that have a definite answer: anyone who reads the prompt carefully
  would arrive at the same answer. The answer may be stated explicitly, or it may follow with
  certainty from logical reasoning over what the prompt states (e.g. "a goalkeeper diving to
  save a penalty" -> the sport involves a ball and a goal).
- Do NOT ask questions whose answer depends on interpretation or could reasonably be answered
  in more than one way (vague or subjective wording, details the prompt leaves open).
- Do NOT create a QA whose answer contradicts the attached image. If the image does not
  follow the prompt on some point (e.g. the prompt says "three apples" but the image shows
  two, or a stated color differs), do not ask about that point.
- Do NOT create questions that can be answered by guessing from the question text alone,
  without the prompt or the image: the question must not contain or hint at its answer
  (e.g. "What color is the red car?"), and the answer must not be the obvious default that
  anyone would guess (e.g. "What color is the sky?" -> "blue", or a yes/no question whose
  answer is implied by how it is phrased).
- Each QA has a free-form answer, as long as needed to state it precisely."""


def build_t1_requests(
    prompt_recs: list[dict], image_paths: list[str | Path], n_qa: int
) -> list[dict]:
    """Build content-QA generation requests for the LLM (one request per prompt).

    The generated image is attached so content contradicting it (points the model did not follow) is not used as an answer.
    """
    requests = []
    for rec, img in zip(prompt_recs, image_paths):
        user = (
            f"Text-to-image prompt:\n\"{rec['text']}\"\n\n"
            f"The attached image was generated from this prompt.\n\n"
            f"Generate {n_qa} question-answer pairs about the content of this prompt."
        )
        requests.append({
            "messages": [{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": user}],
            "images": [str(img)],
            "schema": T1_SCHEMA,
        })
    return requests


def parse_t1_responses(prompt_recs: list[dict], responses: list) -> list[dict]:
    out = []
    for rec, resp in zip(prompt_recs, responses):
        if resp is None or not isinstance(resp.parsed, dict):
            logger.warning("T1 QA generation failed: %s", rec["id"])
            continue
        for qa in resp.parsed.get("qas", []):
            if not qa.get("question") or not qa.get("answer_free"):
                continue
            out.append({
                "prompt_id": rec["id"],
                "task": "t1",
                "kind": SPECIFIC_KIND,
                "q_id": None,
                "question": qa["question"],
                "answer_free": qa["answer_free"],
                "attribute": None,
            })
    return out
