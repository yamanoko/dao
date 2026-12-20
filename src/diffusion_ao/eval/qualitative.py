"""Write qualitative evaluation samples (for manual inspection).

Picks a few QA from predictions.jsonl rows and generates **one document per comparison axis** under
`qualitative/`. An eval row is identified by (qa_id, stream, layer, step), so what can be read depends on
what is fixed and what varies:

| file | varied axis | fixed axes | what it shows |
|---|---|---|---|
| `by_qa.md` | qa_id (sample) | task/step/layer/stream | variation across samples under the same condition |
| `by_step.md` | task, step | qa_id (same prompt)/layer/stream | information flow during generation |
| `by_layer.md` | layer | qa_id/step/stream | which layer carries the information (only with several layers) |
| `by_stream.md` | stream | qa_id/step/layer | whether img or txt matters (only with several streams) |
| `samples.md` | - | - | index of the above (fixed conditions and counts) |

Each document contains (images are copied under the run dir, so it renders even after the run dir is
downloaded or moved):

- an overview table of comparison axis x variant (output summary and judgment)
- the prompt given to the image generation model and the generated images (final image + x0 prediction at the step)
- the Oracle's input text (activation placeholders collapsed to `<act×K>` for readability)
- the gold label (gold_free) and each variant's output and judgment (oracle / no_act / shuffled / x0_vlm / x0_vlm_api)

No numeric aggregation is done (and no interpretation is included in the template).
"""
from __future__ import annotations

import logging
import re
import shutil
from collections import OrderedDict, defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

# display order. Variants not listed are appended in alphabetical order.
VARIANT_ORDER = ("oracle", "no_act", "shuffled", "x0_vlm", "x0_vlm_api")

INDEX_NAME = "samples.md"
# max characters of model output shown in overview table cells (details are in each sample's section)
SUMMARY_CHARS = 48


def collapse_placeholders(text: str, placeholder: str = " ?", label: str = "act") -> str:
    """Collapse runs of activation placeholders into `<act×K>` for readability."""
    pattern = f"(?:{re.escape(placeholder)})+"
    return re.sub(
        pattern,
        lambda m: f"<{label}×{len(m.group(0)) // len(placeholder)}>",
        text,
    )


def _cell(value) -> str:
    """Flatten newlines and pipes for a markdown table cell."""
    if value is None:
        return "(none)"
    s = str(value).strip()
    if s == "":
        return "(empty)"
    return s.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _short_cell(value, limit: int = SUMMARY_CHARS) -> str:
    s = _cell(value)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _judge_mark(value) -> str:
    return "○" if value is True else "×" if value is False else "-"


def _variant_sort_key(variant: str) -> tuple[int, str]:
    return (VARIANT_ORDER.index(variant) if variant in VARIANT_ORDER else len(VARIANT_ORDER),
            variant)


def _sorted_values(values) -> list:
    uniq = {v for v in values if v is not None}
    try:
        return sorted(uniq)
    except TypeError:  # do not fail on axes with mixed types (unexpected)
        return sorted(uniq, key=str)


def _representative(values: list):
    """Representative value of a fixed axis (the middle value; for layers and steps, avoids the extremes)."""
    return values[len(values) // 2] if values else None


def _group_rows(rows: list[dict]) -> "OrderedDict[tuple, dict]":
    """Group variants by (qa_id, stream, layer, step).

    x0_vlm rows have no stream/layer (image baseline), so they are attached to every group with the same
    (qa_id, step) to be compared on the same page.
    """
    groups: "OrderedDict[tuple, dict]" = OrderedDict()
    floating: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("stream") is None or r.get("layer") is None:
            floating[(r.get("qa_id"), r.get("step"))].append(r)
            continue
        key = (r.get("qa_id"), r["stream"], r["layer"], r.get("step"))
        g = groups.setdefault(key, {"key": key, "head": r, "variants": {}})
        g["variants"][r.get("variant", "?")] = r
    for key, g in groups.items():
        qa_id, _, _, step = key
        for r in floating.get((qa_id, step), []):
            g["variants"].setdefault(r.get("variant", "?"), r)
    return groups


class _Axes:
    """Axes of the eval rows (qa_id / stream / layer / step), with representative values and indices."""

    def __init__(self, groups: "OrderedDict[tuple, dict]"):
        self.groups = groups
        keys = list(groups)
        self.qa_ids = _sorted_values(k[0] for k in keys)
        self.streams = _sorted_values(k[1] for k in keys)
        self.layers = _sorted_values(k[2] for k in keys)
        self.steps = _sorted_values(k[3] for k in keys)
        self.rep_stream = _representative(self.streams)
        self.rep_layer = _representative(self.layers)
        self.rep_step = _representative(self.steps)

        self.head_of: dict[str, dict] = {}
        for (qa_id, *_rest), g in groups.items():
            self.head_of.setdefault(qa_id, g["head"])
        self.tasks = _sorted_values(h.get("task") for h in self.head_of.values())

        self.qa_by_task: dict[str, list[str]] = {t: [] for t in self.tasks}
        self.qa_by_prompt: "OrderedDict[str, list[str]]" = OrderedDict()
        for qa_id in self.qa_ids:
            head = self.head_of[qa_id]
            self.qa_by_task.setdefault(head.get("task"), []).append(qa_id)
            self.qa_by_prompt.setdefault(head.get("prompt_id") or qa_id, []).append(qa_id)

    def get(self, qa_id, stream, layer, step) -> dict | None:
        return self.groups.get((qa_id, stream, layer, step))

    def qa_ids_interleaved(self) -> list[str]:
        """qa_ids interleaved by task (so the first few are not skewed toward one task)."""
        out: list[str] = []
        for i in range(max((len(v) for v in self.qa_by_task.values()), default=0)):
            for task in self.tasks:
                items = self.qa_by_task.get(task, [])
                if i < len(items):
                    out.append(items[i])
        return out


def _fixed_label(**kwargs) -> str:
    return ", ".join(f"{k}={v}" for k, v in kwargs.items() if v is not None)


def _pack(comparisons: list[dict], n_samples: int) -> list[dict]:
    """Pack up to n_samples groups, by comparison set (n_samples < 0 = all).

    A comparison over an axis loses its meaning if cut midway, so whole sets are taken and sets that do not
    fit are skipped (only the first set is included even if truncated).
    """
    kept = [c for c in comparisons if c["groups"]]
    if n_samples < 0:
        return kept
    out: list[dict] = []
    total = 0
    for c in kept:
        if total >= n_samples:
            break
        groups = c["groups"][: n_samples - total]
        if len(groups) < len(c["groups"]) and out:
            break  # do not add truncated, incomplete comparisons
        out.append({**c, "groups": groups})
        total += len(groups)
    return out


# ---- comparison document definitions -------------------------------------------

def _cmp_vary_qa(ax: _Axes, n_samples: int) -> list[dict]:
    """Fix task, step, layer and stream; vary qa_id (sample)."""
    fixed = _fixed_label(stream=ax.rep_stream, layer=ax.rep_layer, step=ax.rep_step)
    per_task = n_samples if n_samples < 0 else max(1, n_samples // max(1, len(ax.tasks)))
    comparisons = []
    for task in ax.tasks:
        groups = [g for g in (ax.get(qa, ax.rep_stream, ax.rep_layer, ax.rep_step)
                              for qa in ax.qa_by_task.get(task, [])) if g]
        if per_task >= 0:
            groups = groups[:per_task]
        comparisons.append({"heading": f"task={task} / {fixed}", "axis": "qa_id",
                            "groups": groups})
    return comparisons


def _cmp_vary_step(ax: _Axes, n_samples: int) -> list[dict]:
    """Fix qa_id (same prompt); vary task and step."""
    fixed = _fixed_label(stream=ax.rep_stream, layer=ax.rep_layer)
    comparisons = []
    for prompt_id, qa_ids in ax.qa_by_prompt.items():
        for qa_id in qa_ids:
            head = ax.head_of[qa_id]
            groups = [g for g in (ax.get(qa_id, ax.rep_stream, ax.rep_layer, s)
                                  for s in ax.steps) if g]
            comparisons.append({
                "heading": f"{qa_id} (prompt={prompt_id}, task={head.get('task')}) / {fixed}",
                "axis": "step", "groups": groups})
    return comparisons


def _cmp_vary_layer(ax: _Axes, n_samples: int) -> list[dict]:
    """Fix qa_id, step and stream; vary layer."""
    fixed = _fixed_label(stream=ax.rep_stream, step=ax.rep_step)
    comparisons = []
    for qa_id in ax.qa_ids_interleaved():
        head = ax.head_of[qa_id]
        groups = [g for g in (ax.get(qa_id, ax.rep_stream, l, ax.rep_step)
                              for l in ax.layers) if g]
        comparisons.append({"heading": f"{qa_id} (task={head.get('task')}) / {fixed}",
                            "axis": "layer", "groups": groups})
    return comparisons


def _cmp_vary_stream(ax: _Axes, n_samples: int) -> list[dict]:
    """Fix qa_id, layer and step; vary stream."""
    fixed = _fixed_label(layer=ax.rep_layer, step=ax.rep_step)
    comparisons = []
    for qa_id in ax.qa_ids_interleaved():
        head = ax.head_of[qa_id]
        groups = [g for g in (ax.get(qa_id, s, ax.rep_layer, ax.rep_step)
                              for s in ax.streams) if g]
        comparisons.append({"heading": f"{qa_id} (task={head.get('task')}) / {fixed}",
                            "axis": "stream", "groups": groups})
    return comparisons


# (file name, heading, description, comparison set builder, enabling condition)
DOCS = (
    ("by_qa.md", "Comparison across samples (vary qa_id)",
     "Fix task, step, layer and stream, and list outputs for different samples (QA).",
     _cmp_vary_qa, lambda ax: True),   # always write at least one, even in reduced runs with single-valued axes
    ("by_step.md", "Comparison across generation (vary task and step)",
     "Fix the QA of the same prompt, and list outputs as the activation step and task change.",
     _cmp_vary_step, lambda ax: len(ax.steps) > 1),
    ("by_layer.md", "Comparison across layers (vary layer)",
     "Fix qa_id, step and stream, and list outputs changing only the layer the activation is read from.",
     _cmp_vary_layer, lambda ax: len(ax.layers) > 1),
    ("by_stream.md", "Comparison across streams (vary stream)",
     "Fix qa_id, layer and step, and list outputs changing only the activation stream (img/txt/both).",
     _cmp_vary_stream, lambda ax: len(ax.streams) > 1),
)


# ---- rendering ------------------------------------------------------------------

def _copy_image(rel_path, data_root: Path, images_dir: Path, max_px: int = 512) -> str | None:
    """Copy an image under data_root to the run dir's qualitative/images/ (downscaled) and return its relative path.

    Saved as a JPEG with long side max_px (so the run dir can be downloaded and viewed, and stays small if
    tracked in git). Files PIL cannot open are copied as is.
    """
    if not rel_path:
        return None
    src = Path(rel_path)
    if not src.is_absolute():
        src = data_root / src
    if not src.exists():
        logger.warning("qualitative sample image not found: %s", src)
        return None
    images_dir.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        dst = images_dir / f"{src.stem}.jpg"
        if not dst.exists():
            with Image.open(src) as im:
                im = im.convert("RGB")
                im.thumbnail((max_px, max_px))
                im.save(dst, quality=85)
    except Exception as e:  # PIL not installed, non-image files, etc.: copy as is
        logger.debug("downscaling failed, copying as is (%s): %s", src, e)
        dst = images_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
    return f"images/{dst.name}"


def _axis_value(group: dict, axis: str) -> str:
    qa_id, stream, layer, step = group["key"]
    head = group["head"]
    if axis == "qa_id":
        return f"{qa_id} ({head.get('kind')})"
    if axis == "step":
        sigma = head.get("sigma")
        return f"step {step}" + (f" (σ={sigma:.3f})" if isinstance(sigma, (int, float)) else "")
    if axis == "layer":
        return f"layer {layer}"
    if axis == "stream":
        return f"stream {stream}"
    return str(group["key"])


def _variant_names(groups: list[dict]) -> list[str]:
    names: set[str] = set()
    for g in groups:
        names |= set(g["variants"])
    return sorted(names, key=_variant_sort_key)


def _overview_table(groups: list[dict], axis: str) -> list[str]:
    """Overview table of comparison axis x variant (with judgments). Details are in the following sections."""
    variants = _variant_names(groups)
    has_judge = any("judge_correct" in r for g in groups for r in g["variants"].values())
    lines = [f"| {axis} | gold | " + " | ".join(variants) + " |",
             "|---|---|" + "---|" * len(variants)]
    for g in groups:
        cells = []
        for name in variants:
            r = g["variants"].get(name)
            if r is None:
                cells.append("-")
                continue
            mark = f"{_judge_mark(r.get('judge_correct'))} " if has_judge else ""
            cells.append(mark + _short_cell(r.get("pred")))
        lines.append(f"| {_cell(_axis_value(g, axis))} | {_short_cell(g['head'].get('gold_free'))} |"
                     + " " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _sample_section(idx: int, group: dict, data_root: Path, images_dir: Path,
                    level: int = 3) -> list[str]:
    head = group["head"]
    variants = group["variants"]
    h = "#" * level
    lines: list[str] = []
    lines.append(
        f"{h} {idx}. {head.get('qa_id')} "
        f"(split={head.get('split')}, task={head.get('task')}, kind={head.get('kind')}, "
        f"stream={head.get('stream')}, layer={head.get('layer')}, step={head.get('step')}"
        + (f", sigma={head['sigma']:.3f}" if isinstance(head.get("sigma"), (int, float)) else "")
        + ")\n"
    )
    if head.get("prompt"):
        lines.append(f"- **Image generation prompt**: {_cell(head['prompt'])}")
    if head.get("prompt_id"):
        lines.append(f"- **prompt_id**: `{head['prompt_id']}`")
    lines.append("")

    x0 = _copy_image(head.get("x0_preview"), data_root, images_dir)
    final = _copy_image(head.get("image"), data_root, images_dir)
    if x0 or final:
        lines.append(f"| x0 prediction (step {head.get('step')}: when the activation was taken) | final generated image |")
        lines.append("|---|---|")
        lines.append(
            f"| {f'![x0]({x0})' if x0 else '(none)'} | {f'![final]({final})' if final else '(none)'} |"
        )
        lines.append("")

    lines.append("**Oracle input text** (`<act×K>` = activation injection position)\n")
    lines.append("```text")
    lines.append(str(head.get("input_text") or head.get("question", "")))
    lines.append("```\n")
    lines.append(f"**Gold label**: {_cell(head.get('gold_free'))}\n")

    has_judge = any("judge_correct" in r for r in variants.values())
    header = "| variant | model output |" + (" judgment |" if has_judge else "")
    lines.append(header)
    lines.append("|---|---|" + ("---|" if has_judge else ""))
    for name in sorted(variants, key=_variant_sort_key):
        r = variants[name]
        label = name
        if name == "shuffled" and r.get("act_source_qa_id"):
            label = f"shuffled<br>(act from: {r['act_source_qa_id']})"
        row = f"| {label} | {_cell(r.get('pred'))} |"
        if has_judge:
            row += f" {_judge_mark(r.get('judge_correct'))} |"
        lines.append(row)
    lines.append("")
    return lines


def _write_doc(path: Path, title: str, description: str, comparisons: list[dict],
               n_groups_total: int, data_root: Path, images_dir: Path, note: str = "") -> int:
    n_selected = sum(len(c["groups"]) for c in comparisons)
    lines = [f"# {title}\n", f"- {description}",
             f"- {n_selected} of {n_groups_total} groups (QA x stream x layer x step) selected"
             " deterministically (from the top after sorting)",
             f"- Index: [{INDEX_NAME}]({INDEX_NAME})"]
    if note:
        lines.append(f"- {note}")
    lines.append("")
    idx = 0
    for c in comparisons:
        lines.append(f"## {c['heading']}\n")
        lines += _overview_table(c["groups"], c["axis"])
        for g in c["groups"]:
            idx += 1
            lines += _sample_section(idx, g, data_root, images_dir, level=3)
    path.write_text("\n".join(lines), encoding="utf-8")
    return n_selected


def _write_index(path: Path, title: str, written: list[dict], ax: _Axes,
                 n_groups_total: int, n_samples: int, note: str) -> None:
    lines = [f"# {title}\n",
             f"- {n_groups_total} groups in total (QA x stream x layer x step). "
             f"Eval axes: qa_id {len(ax.qa_ids)} x stream {ax.streams} x layer {ax.layers}"
             f" x step {ax.steps}",
             f"- Up to {'all' if n_samples < 0 else f'{n_samples} groups'} per document,"
             " selected deterministically (`eval.qualitative_samples`)"]
    if note:
        lines.append(f"- {note}")
    lines.append("")
    lines.append("| document | varied axis | contents | groups |")
    lines.append("|---|---|---|---|")
    for d in written:
        lines.append(f"| [{d['file']}]({d['file']}) | {d['axis']} | {d['description']}"
                     f" | {d['n']} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_qualitative_samples(
    rows: list[dict],
    out_dir: str | Path,
    data_root: str | Path,
    n_samples: int = 24,
    title: str = "Qualitative evaluation samples",
    note: str = "",
) -> Path | None:
    """Write the comparison documents for manual inspection (+ image copies) to out_dir.

    Creates `by_qa.md` / `by_step.md` / `by_layer.md` / `by_stream.md` per comparison axis and returns the
    index `samples.md` (layer/stream only when there are two or more values).

    Args:
        rows: rows like predictions.jsonl (with input_text / prompt / image / x0_preview added by 60, the
            images and input text are included). judge_correct is shown if present.
        out_dir: output directory (e.g. <run dir>/qualitative)
        data_root: base directory of image paths (paths in rows are relative to data_root)
        n_samples: max number of sample groups **per document**. 0 = write nothing,
            negative = all (copies images for every eval sample, which uses disk space)

    Returns: path of the index `samples.md` (None if there are no rows)
    """
    out_dir = Path(out_dir)
    data_root = Path(data_root)
    if not rows or n_samples == 0:
        return None

    groups = _group_rows(rows)
    if not groups:
        return None
    ax = _Axes(groups)

    if n_samples < 0:
        logger.warning("writing all %d qualitative groups per document (copies every image and uses"
                       " disk space; setting a count via eval.qualitative_samples is recommended)",
                       len(groups))

    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    written: list[dict] = []
    for filename, doc_title, description, build, enabled in DOCS:
        if not enabled(ax):
            continue
        comparisons = _pack(build(ax, n_samples), n_samples)
        if not comparisons:
            continue
        n = _write_doc(out_dir / filename, f"{title} — {doc_title}", description,
                       comparisons, len(groups), data_root, images_dir, note=note)
        written.append({"file": filename, "description": description,
                        "axis": comparisons[0]["axis"], "n": n})

    if not written:
        return None
    index = out_dir / INDEX_NAME
    _write_index(index, title, written, ax, len(groups), n_samples, note)
    logger.info("qualitative samples %s -> %s", ", ".join(f"{d['file']}:{d['n']} groups" for d in written), index)
    return index
