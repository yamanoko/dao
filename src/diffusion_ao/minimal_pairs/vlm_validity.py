"""Broken-image judgment by an API VLM.

The pixel rule (`validity`) misses mosaics and collages, and the local VLM score s (comparing two values) has an undefined
sign on broken images. So each image is shown alone, without its prompt or a/b, and the VLM is asked on a 3-level scale
(VERDICTS) whether it still works as a picture. Changes in composition, viewpoint, style, color or brightness are not
counted as broken; only images that clearly fail as pictures are.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

VERDICTS = ("ok", "degraded", "broken")

SYSTEM = """You inspect ONE image produced by a text-to-image model whose internal activations were edited.
Decide only whether the output still works as a picture. You are not told what it should show; judge the image on its own."""

USER = """First, in "subject", name the main concrete object or scene you can clearly recognize (for example \
"a cellist on a stage"), or "none" if you cannot clearly recognize any.
Then classify the image in "verdict":
- "broken": the image does not work as a picture. Use this when no concrete object or scene is clearly recognizable, \
or when the picture is dominated by noise or static, a mosaic or grid of tiles, smeared texture, a patchwork or collage \
of unrelated fragments, glitch stripes or blocks, or a nearly flat color, so that only faint remnants of a scene are \
left. Shapeless smears or textures count as broken even if they look painterly.
- "degraded": a concrete object or scene is still clearly recognizable and forms one coherent picture, but visible \
artifacts are laid over it, such as a grid or checker pattern, ghosting or a double exposure, or smeared patches.
- "ok": a coherent picture without such artifacts. An unusual composition, viewpoint, style (photograph, any painting \
style including impressionist or cubist, drawing, pixel art, 3D render, anime), color, black and white, lighting, \
darkness or crop is NOT a failure, and the content does not have to make sense.
Return JSON with "subject", "verdict" (one of ok, degraded, broken) and "reason" (at most 12 words)."""

SCHEMA = {"type": "object",
          "properties": {"subject": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)},
                         "reason": {"type": "string"}},
          "required": ["subject", "verdict", "reason"]}


REF_SYSTEM = """You inspect images produced by a text-to-image model. Several images follow the text: all but the last \
are references, normal unedited outputs of the model for closely related prompts. The LAST image is the output after \
internal activations were edited. Decide only whether the LAST image still works as a picture."""

REF_NOTE = """The last image may legitimately differ from the references in content, composition, viewpoint, style, \
color or lighting; such differences are NOT failures. Use the references only to see what an intact output of this \
model looks like. Judge only the LAST image.
"""


KEEP_VALUES = ("1", "2", "both", "neither")

KEEP = """Also answer in "keep", comparing the LAST image with images 1 and 2 while ignoring what the "target" question \
asks about: which reference does the LAST image follow in its composition, the shape, pose and placement of the objects, \
the background and the other objects? Answer "1" if it follows image 1 more than image 2, "2" if it follows image 2 more, \
"both" if images 1 and 2 already look the same apart from what the question asks about, and "neither" if it follows \
neither of them."""


def validity_request(image_path: str | Path, refs: list[str | Path] | None = None, target: dict | None = None,
                     keep: bool = False) -> dict:
    """Request for judging one image (in the form `generate_many` takes). With refs (e.g. the original images a and b),
    they are shown first and only the last image is judged. With target ({question, values, ref_values}), the same call
    also picks the attribute value ("target"; ref_values are the prompt values that generated each ref, given as hints).
    keep (only with 2 refs and a target) also asks which ref's scene the last image follows, ignoring the attribute
    (KEEP_VALUES). Requests without keep are unchanged, so they hit the same API cache entries."""
    if keep and not (target and refs and len(refs) == 2):
        raise ValueError("keep requires 2 reference images and a target")
    user = (REF_NOTE if refs else "") + USER
    schema = SCHEMA
    if target:
        note = ""
        if refs and target.get("ref_values"):
            note = " For reference only: " + ", ".join(
                f'image {i + 1} was generated with a prompt asking for "{v}"' for i, v in enumerate(target["ref_values"])) + "."
        user += f'\nAlso answer, for the {"LAST " if refs else ""}image, in "target": {target["question"]}{note}'
        schema = {**SCHEMA, "properties": {**SCHEMA["properties"],
                                           "target": {"type": "string", "enum": list(target["values"])}},
                  "required": [*SCHEMA["required"], "target"]}
    if keep:
        user += "\n" + KEEP
        schema = {**schema, "properties": {**schema["properties"], "keep": {"type": "string", "enum": list(KEEP_VALUES)}},
                  "required": [*schema["required"], "keep"]}
    if refs:
        return {"messages": [{"role": "system", "content": REF_SYSTEM}, {"role": "user", "content": user}],
                "images": [*map(str, refs), str(image_path)], "schema": schema}
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "images": [str(image_path)], "schema": schema}


def parse_validity(resp, values: list[str] | None = None, keep: bool = False) -> dict | None:
    """Response -> {verdict, subject, reason} (plus target if values is given, and keep if keep; None for values outside
    the choices). Returns None if verdict is not in VERDICTS."""
    from ..t3.label import coerce_parsed

    resp = coerce_parsed(resp)
    if resp is None or not isinstance(resp.parsed, dict):
        return None
    v = str(resp.parsed.get("verdict", "")).strip().lower()
    if v not in VERDICTS:
        return None
    out = {"verdict": v, "subject": str(resp.parsed.get("subject", "")).strip(),
           "reason": str(resp.parsed.get("reason", "")).strip()}
    if values is not None:
        t = str(resp.parsed.get("target", "")).strip().lower()
        out["target"] = next((x for x in values if x.lower() == t), None)
    if keep:
        k = str(resp.parsed.get("keep", "")).strip().lower()
        out["keep"] = k if k in KEEP_VALUES else None
    return out


def vlm_checks(labels: dict[tuple[str, str], str], strict: bool = True) -> pd.DataFrame:
    """(pair, image) -> verdict to the checks frame (pair_id, image, verdict, broken) for `success_frame` / `steps_frame`.
    strict counts only broken; otherwise anything but ok is broken. Images without a verdict get no row (not broken)."""
    rows = [{"pair_id": p, "image": i, "verdict": v, "broken": v == "broken" if strict else v != "ok"}
            for (p, i), v in labels.items()]
    return pd.DataFrame(rows, columns=["pair_id", "image", "verdict", "broken"])
