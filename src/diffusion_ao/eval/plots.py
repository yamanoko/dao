"""Plots of evaluation results (accuracy curves over timestep x method = crossover figure)."""
from __future__ import annotations

from collections import defaultdict


def accuracy_curve_plot(rows: list[dict], title: str = "QA accuracy vs timestep"):
    """rows: list of {"variant","step","accuracy","n"} -> matplotlib Figure.

    x axis is the step index (smaller = earlier = noisier). One line per method.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_variant: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append((r["step"], r["accuracy"]))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    # x0_vlm = local VLM of the same scale as the AO decoder (main baseline (a)),
    # x0_vlm_api = API VLM (reference value at a different scale; dashed line)
    # x0_vlm_prompt / prompt_llm = baselines given the generation prompt (129)
    markers = {"oracle": "o", "x0_vlm": "s", "x0_vlm_api": "D", "no_act": "^", "shuffled": "v",
               "x0_vlm_prompt": "X", "prompt_llm": "P"}
    for variant, pts in sorted(by_variant.items()):
        pts = sorted(pts)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker=markers.get(variant, "."), label=variant,
                linestyle="--" if variant == "x0_vlm_api" else "-")
    ax.set_xlabel("denoising step index (early -> late)")
    ax.set_ylabel("LLM-judge accuracy")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(title)
    return fig


def grouped_bar_plot(rows: list[dict], x_key: str, series_key: str, value_key: str,
                     title: str = "", ylabel: str | None = None,
                     ylim: tuple[float, float] | None = (0, 1)):
    """Bar chart of value_key with x_key (x-axis groups) x series_key (colors)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    xs = sorted({str(r[x_key]) for r in rows})
    series = sorted({str(r[series_key]) for r in rows})
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(xs) + 2), 4.5))
    width = 0.8 / max(1, len(series))
    for si, s in enumerate(series):
        vals = []
        for x in xs:
            v = [r[value_key] for r in rows
                 if str(r[x_key]) == x and str(r[series_key]) == s and r.get(value_key) is not None]
            vals.append(float(v[0]) if v else float("nan"))
        pos = np.arange(len(xs)) + (si - (len(series) - 1) / 2) * width
        ax.bar(pos, vals, width=width, label=s)
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels(xs, rotation=20, ha="right")
    ax.set_ylabel(ylabel or value_key)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    ax.set_title(title)
    return fig


def calibration_plot(rows: list[dict], x_key: str = "p_yes", y_key: str = "expected_p",
                     series_key: str = "variant", title: str = "calibration"):
    """Scatter of observed yes rate (x) vs the predicted distribution's expected yes rate (y). The diagonal is perfect calibration."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    for s in sorted({str(r.get(series_key)) for r in rows}):
        pts = [(float(r[x_key]), float(r[y_key])) for r in rows
               if str(r.get(series_key)) == s and r.get(x_key) is not None and r.get(y_key) is not None]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=12, alpha=0.6, label=s)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("empirical yes-rate (VLM labels)")
    ax.set_ylabel("expected yes-rate from option distribution")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title)
    return fig
