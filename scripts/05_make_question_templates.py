#!/usr/bin/env python
"""[Outside the pipeline, run once] Generate paraphrases of the abstract questions with an LLM
and write them out as a code asset.

The output goes to **`src/diffusion_ao/qa/question_templates.json` inside the repository**
(a code asset, not an experiment artifact, so it is not resolved via `paths`). Review the
contents by eye before committing. Review points:

- the meaning is unchanged (in particular, questions that list options keep the same option set)
- no answer leakage (e.g. concrete examples such as "Is it a cat or a dog?")
- no duplicate or near-identical sentences

Training and evaluation never call this script; they only read `question_templates.json`.

`--version 3` writes paraphrases of the additional template-v3 questions (`CANONICAL_V3_EXTRA`)
to `question_templates_v3.json` (the v1 asset is left untouched).

Examples:
    python scripts/05_make_question_templates.py --keys configs/api_keys.json
    python scripts/05_make_question_templates.py --keys configs/api_keys.json --version 3
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusion_ao.api.clients import create_client
from diffusion_ao.qa.templates import (
    CANONICAL,
    CANONICAL_V3_EXTRA,
    N_PARAPHRASES,
    TEMPLATES_PATH,
    TEMPLATES_V3_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_SYSTEM = f"""You write paraphrases of a question that will be asked to a model many times.
Given one question, return exactly {N_PARAPHRASES} different ways of asking the SAME question.

Rules:
- Every paraphrase must have exactly the same answer as the original question. Never narrow,
  widen, or shift what is being asked.
- If the original question lists the options to choose from, every paraphrase must list the
  same options (you may reorder or rephrase them).
- Do not give examples of possible answers that the original question does not give.
- Vary the surface form: questions and imperatives, short and long, formal and casual,
  different word order, different verbs ("what / which / describe / tell me / identify / name").
- Each paraphrase is one line, no numbering, no quotes.
- All {N_PARAPHRASES} must be distinct from each other and from the original."""

SCHEMA = {
    "type": "object",
    "properties": {"paraphrases": {"type": "array", "items": {"type": "string"}}},
    "required": ["paraphrases"],
}

# context of each question (so paraphrases do not change what is being asked about)
_CONTEXT = {
    "t1": ("The question is asked about a text prompt that was given to a text-to-image model. "
           "Every paraphrase must make clear that it asks about what the prompt asks for "
           "(not about a finished image)."),
    "t2": ("The question is asked about an image that a text-to-image model generated. "
           "Every paraphrase must ask about the image itself; never mention the prompt."),
}
# T1 and T2 share q_ids, so mechanically ensure the wording shows which target is being asked about
_T1_CUES = ("prompt", "request", "ask", "want", "call for", "calls for", "specif", "describ")


def _wrong_target(task: str, text: str) -> bool:
    low = text.lower()
    if task == "t1":
        return not any(cue in low for cue in _T1_CUES)
    return "prompt" in low


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", choices=["openai", "gemini"], default="openai")
    ap.add_argument("--model", default=None, help="default: openai=gpt-5 / gemini=gemini-2.5-pro")
    ap.add_argument("--keys", default="configs/api_keys.json")
    ap.add_argument("--version", type=int, choices=[1, 3], default=1,
                    help="1 = all v1 questions / 3 = only the additional v3 questions")
    ap.add_argument("--out", default=None,
                    help="default: v1 = question_templates.json / v3 = question_templates_v3.json")
    ap.add_argument("--max-rounds", type=int, default=3,
                    help="number of rounds to retry until the count/deduplication conditions are met")
    ap.add_argument("--force", action="store_true",
                    help="regenerate questions whose canonical text is unchanged (default: reuse)")
    args = ap.parse_args()

    model = args.model or ("gpt-5" if args.provider == "openai" else "gemini-2.5-pro")
    client = create_client(args.provider, model, keys_path=args.keys,
                           reasoning_effort="medium")

    spec = CANONICAL_V3_EXTRA if args.version == 3 else CANONICAL
    args.out = args.out or str(TEMPLATES_V3_PATH if args.version == 3 else TEMPLATES_PATH)
    targets = [(task, q_id, text)
               for task, entries in spec.items() for q_id, text in entries.items()]
    out: dict[str, dict[str, dict]] = {task: {} for task in spec}

    # do not regenerate questions whose canonical text is unchanged (avoids API cost and
    # replacing reviewed assets); --force regenerates everything
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        for task, q_id, text in targets:
            entry = existing.get(task, {}).get(q_id)
            if entry and entry.get("canonical") == text \
                    and len(entry.get("paraphrases", [])) == N_PARAPHRASES:
                out[task][q_id] = entry
        if any(out.values()):
            logger.info("reusing existing paraphrases: %d/%d questions (--force to regenerate)",
                        sum(len(v) for v in out.values()), len(targets))

    for rnd in range(max(1, args.max_rounds)):
        todo = [t for t in targets if t[1] not in out[t[0]]]
        if not todo:
            break
        requests = []
        for task, q_id, text in todo:
            user = (f"{_CONTEXT[task]}\n\nQuestion:\n{text}\n\n"
                    f"Write {N_PARAPHRASES + rnd * 5} paraphrases of this question.")
            requests.append({
                "messages": [{"role": "system", "content": _SYSTEM},
                             {"role": "user", "content": user}],
                "schema": SCHEMA,
            })
        responses = client.generate_many(requests, max_concurrency=8, desc="paraphrases")
        for (task, q_id, text), resp in zip(todo, responses):
            if resp is None or not isinstance(resp.parsed, dict):
                logger.warning("generation failed: %s/%s (retrying next round)", task, q_id)
                continue
            # drop duplicates (ignoring whitespace/case), the original itself, and paraphrases
            # that ask about the wrong target before counting
            seen, kept = {" ".join(text.lower().split())}, []
            for s in resp.parsed.get("paraphrases", []):
                key = " ".join(str(s).lower().split())
                if not key or key in seen or _wrong_target(task, key):
                    continue
                seen.add(key)
                kept.append(str(s).strip())
            if len(kept) < N_PARAPHRASES:
                logger.warning("%s/%s: %d after deduplication (%d needed; retrying next round)",
                               task, q_id, len(kept), N_PARAPHRASES)
                continue
            out[task][q_id] = {"canonical": text, "paraphrases": kept[:N_PARAPHRASES]}
            logger.info("%s/%s: %d", task, q_id, N_PARAPHRASES)

    missing = [(task, q_id) for task, q_id, _ in targets if q_id not in out[task]]
    if missing:
        raise SystemExit(f"failed to generate paraphrases for some questions: {missing}")

    # keep the definition order of CANONICAL (easier diff review)
    ordered = {task: {q_id: out[task][q_id] for q_id in entries}
               for task, entries in spec.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ordered, f, ensure_ascii=False, indent=2)
        f.write("\n")
    logger.info("paraphrase templates: %d questions x %d -> %s (review by eye before committing)",
                len(targets), N_PARAPHRASES, out_path)
    logger.info("API usage: %s", client.usage_summary())


if __name__ == "__main__":
    main()
