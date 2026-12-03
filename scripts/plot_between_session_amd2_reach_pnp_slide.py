from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_control_v4 import collect_between_session_rows as collect_control_between_session_rows
from plot_control_v4 import ROOT
from plot_reaching_v3 import collect_between_session_rows as collect_reaching_between_session_rows


OUTPUT_DIR = ROOT / "Prepro" / "plots" / "between_session_090326"


def _axis_limits(first: List[float], second: List[float], floor_at_zero: bool = True) -> Tuple[float, float]:
    values = np.asarray(first + second, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (0.0, 1.0)
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if floor_at_zero:
        vmin = min(0.0, vmin)
    span = vmax - vmin
    pad = 0.12 * span if span > 0 else max(abs(vmax) * 0.12, 0.2)
    low = 0.0 if floor_at_zero else vmin - pad
    return low, vmax + pad


def _plot_session_scatter(
    ax: plt.Axes,
    rows: List[Dict[str, object]],
    x_key: str,
    y_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
) -> List[Dict[str, object]]:
    colors = {"pos": "#2F80ED", "neg": "#D9534F", "": "#777777"}
    markers = {"pos": "o", "neg": "^", "": "s"}
    labels = {"pos": "MEP+", "neg": "MEP-", "": "Unknown"}
    plotted_rows: List[Dict[str, object]] = []
    all_x: List[float] = []
    all_y: List[float] = []

    for group in ("pos", "neg", ""):
        xs: List[float] = []
        ys: List[float] = []
        for row in rows:
            if row.get("mep_group") != group:
                continue
            x_val = float(row.get(x_key, float("nan")))
            y_val = float(row.get(y_key, float("nan")))
            if not (np.isfinite(x_val) and np.isfinite(y_val)):
                continue
            xs.append(x_val)
            ys.append(y_val)
            plotted_rows.append({
                "subject_id": row.get("subject_id", ""),
                "mep_group": labels[group],
                "panel": title,
                "session_1": x_val,
                "session_2": y_val,
            })
        if xs:
            ax.scatter(
                xs,
                ys,
                marker=markers[group],
                s=58,
                color=colors[group],
                alpha=0.84,
                edgecolor="black",
                linewidth=0.45,
                label=f"{labels[group]} n={len(xs)}",
            )
            all_x.extend(xs)
            all_y.extend(ys)

    low, high = _axis_limits(all_x, all_y)
    tick_locator = MaxNLocator(nbins=5, min_n_ticks=4)
    ticks = tick_locator.tick_values(low, high)
    ticks = ticks[(ticks >= low) & (ticks <= high)]
    ax.plot([low, high], [low, high], "k:", linewidth=1.0)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    return plotted_rows


def plot_between_session_amd2_reach_pnp_slide(output_path: Path) -> None:
    control_rows = collect_control_between_session_rows(reached_only=True)
    valid_control_subjects = {
        str(row.get("subject_id", ""))
        for row in control_rows
        if np.isfinite(float(row.get("amd2_session_1", float("nan"))))
        and np.isfinite(float(row.get("amd2_session_2", float("nan"))))
    }
    reaching_rows = [
        row
        for row in collect_reaching_between_session_rows()
        if str(row.get("subject_id", "")) in valid_control_subjects
    ]

    fig = plt.figure(figsize=(8.5, 11))
    axes = [
        fig.add_axes((0.105, 0.690, 0.34, 0.197)),
        fig.add_axes((0.565, 0.690, 0.34, 0.197)),
    ]
    export_rows: List[Dict[str, object]] = []
    export_rows.extend(_plot_session_scatter(
        axes[0],
        control_rows,
        "amd2_session_1",
        "amd2_session_2",
        "Control AMD2",
        "Session 1 P AMD2",
        "Session 2 P AMD2",
    ))
    export_rows.extend(_plot_session_scatter(
        axes[1],
        reaching_rows,
        "p_over_np_without_session_1",
        "p_over_np_without_session_2",
        "Reaching P/NP without support",
        "Session 1 P/NP",
        "Session 2 P/NP",
    ))

    fig.suptitle("Between-session AMD2 and reaching P/NP", fontsize=15, y=0.965)
    fig.text(
        0.5,
        0.315,
        "Both panels use the same participants with valid reached-only control AMD2: MEP+ n=14, MEP- n=8.",
        ha="center",
        fontsize=9,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)

    with output_path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["subject_id", "mep_group", "panel", "session_1", "session_2"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(export_rows)


def main() -> None:
    plot_between_session_amd2_reach_pnp_slide(OUTPUT_DIR / "between_session_amd2_reaching_pnp_without_support.png")
    print(f"Saved between-session combined slide to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
