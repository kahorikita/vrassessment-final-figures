from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from plot_control_v4 import (
    CS_SUBJECTS,
    ROOT,
    _control_metric_mean,
    _p_stars,
    _plot_linear_fit,
    get_control_sessions,
    load_clinical_groups,
    load_fm_p_scores,
    spearmanr,
)
from plot_reaching_v3 import load_grouped_support_normalized_values


OUTPUT_DIR = ROOT / "Prepro" / "plots" / "fm_holm_090226"


def _holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan, dtype=float)
    finite_idx = np.where(np.isfinite(p))[0]
    if finite_idx.size == 0:
        return adjusted
    finite_p = p[finite_idx]
    order = np.argsort(finite_p)
    sorted_p = finite_p[order]
    m = sorted_p.size
    sorted_adj = np.empty(m, dtype=float)
    running = 0.0
    for idx, p_value in enumerate(sorted_p):
        running = max(running, (m - idx) * p_value)
        sorted_adj[idx] = min(running, 1.0)
    adjusted[finite_idx[order]] = sorted_adj
    return adjusted


def _spearman(x_values: Sequence[float], y_values: Sequence[float]) -> Tuple[float, float, int]:
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if spearmanr is None or int(np.sum(mask)) < 3:
        return float("nan"), float("nan"), int(np.sum(mask))
    result = spearmanr(x[mask], y[mask], nan_policy="omit")
    return float(result.statistic), float(result.pvalue), int(np.sum(mask))


def _collect_control_points() -> Dict[str, List[Dict[str, object]]]:
    fm_scores = load_fm_p_scores()
    clinical_groups = load_clinical_groups()
    metric_specs = [
        ("control_amd2", "Control AMD2", "AMD2"),
        ("control_initial_direction_error", "Control initial direction error", "InitDirError"),
        ("control_endpoint_angular_deviation", "Control endpoint angular deviation", "EndpointAngularDeviation"),
        ("control_sparc", "Control SPARC", "SPARC"),
    ]
    points = {key: [] for key, _, _ in metric_specs}
    for sid in CS_SUBJECTS:
        group = clinical_groups.get(sid)
        if group not in {"pos", "neg"} or sid not in fm_scores:
            continue
        p_session = get_control_sessions(sid)[1]
        for key, label, metric_key in metric_specs:
            value = _control_metric_mean(sid, p_session, metric_key)
            points[key].append({
                "metric_key": key,
                "metric_label": label,
                "subject_id": sid,
                "group": "MEP+" if group == "pos" else "MEP-",
                "fm_ue_paretic": fm_scores[sid],
                "value": value,
            })
    return points


def _collect_reaching_points() -> Dict[str, List[Dict[str, object]]]:
    fm_scores = load_fm_p_scores()
    grouped = load_grouped_support_normalized_values()
    specs: List[Tuple[str, str, Callable[[Dict[str, object]], float]]] = [
        ("reaching_y_without_support_inside_box", "Reaching Y without support", lambda row: float(row["range_y_inside_box"][3])),
        ("reaching_pnp_without_support_inside_box", "Reaching P/NP without support", lambda row: float(row["ratio_p_over_np_without_support_inside_box"])),
    ]
    points = {key: [] for key, _, _ in specs}
    for group_key, group_label in (("pos", "MEP+"), ("neg", "MEP-")):
        for row in grouped[group_key]:
            sid = str(row["subject_id"])
            if sid not in fm_scores:
                continue
            for key, label, getter in specs:
                points[key].append({
                    "metric_key": key,
                    "metric_label": label,
                    "subject_id": sid,
                    "group": group_label,
                    "fm_ue_paretic": fm_scores[sid],
                    "value": getter(row),
                })
    return points


def collect_metric_points() -> List[Tuple[str, str, List[Dict[str, object]]]]:
    control_points = _collect_control_points()
    reaching_points = _collect_reaching_points()
    order = [
        ("control_amd2", "Control AMD2"),
        ("reaching_pnp_without_support_inside_box", "Reaching P/NP without support"),
    ]
    merged = {**control_points, **reaching_points}
    return [(key, label, merged[key]) for key, label in order]


def write_points_csv(metric_points: Sequence[Tuple[str, str, List[Dict[str, object]]]], output_path: Path) -> None:
    fieldnames = ["metric_key", "metric_label", "subject_id", "group", "fm_ue_paretic", "value"]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for _, _, points in metric_points:
            for row in points:
                writer.writerow(row)


def write_results_csv(metric_points: Sequence[Tuple[str, str, List[Dict[str, object]]]], output_path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    raw_p_values: List[float] = []
    for key, label, points in metric_points:
        x = [float(row["fm_ue_paretic"]) for row in points]
        y = [float(row["value"]) for row in points]
        rho, raw_p, n = _spearman(x, y)
        raw_p_values.append(raw_p)
        rows.append({
            "metric_key": key,
            "metric_label": label,
            "n": n,
            "spearman_rho": rho,
            "raw_p": raw_p,
        })

    holm_p = _holm_adjust(raw_p_values)
    for row, adjusted in zip(rows, holm_p):
        row["holm_p"] = adjusted
        row["holm_stars"] = _p_stars(adjusted) if np.isfinite(adjusted) else ""
        row["holm_significant_0.05"] = bool(np.isfinite(adjusted) and adjusted < 0.05)

    fieldnames = [
        "metric_key",
        "metric_label",
        "n",
        "spearman_rho",
        "raw_p",
        "holm_p",
        "holm_stars",
        "holm_significant_0.05",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_correlations(
    metric_points: Sequence[Tuple[str, str, List[Dict[str, object]]]],
    results: Sequence[Dict[str, object]],
    output_path: Path,
    show_grid: bool = True,
) -> None:
    result_by_key = {str(row["metric_key"]): row for row in results}
    colors = {"MEP+": "#2F80ED", "MEP-": "#D9534F"}
    markers = {"MEP+": "o", "MEP-": "^"}
    fig = plt.figure(figsize=(8.5, 11))
    axes = [
        fig.add_axes((0.105, 0.690, 0.34, 0.197)),
        fig.add_axes((0.565, 0.690, 0.34, 0.197)),
    ]
    for ax, (key, label, points) in zip(axes, metric_points):
        all_x: List[float] = []
        all_y: List[float] = []
        for group in ("MEP+", "MEP-"):
            xs: List[float] = []
            ys: List[float] = []
            for row in points:
                if row["group"] != group:
                    continue
                x = float(row["fm_ue_paretic"])
                y = float(row["value"])
                if np.isfinite(x) and np.isfinite(y):
                    xs.append(x)
                    ys.append(y)
            ax.scatter(xs, ys, marker=markers[group], s=58, color=colors[group], alpha=0.82, edgecolor="black", linewidth=0.45, label=f"{group} n={len(xs)}")
            all_x.extend(xs)
            all_y.extend(ys)

        _plot_linear_fit(ax, all_x, all_y, "#333333", linestyle="--", linewidth=1.2)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("FM-UE paretic side", fontsize=8)
        ax.set_ylabel("Metric value", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)
        if show_grid:
            ax.grid(True, alpha=0.28)
        else:
            ax.grid(False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0.0, 69.0)
        ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 66])
        finite_y = np.asarray(all_y, dtype=float)
        finite_y = finite_y[np.isfinite(finite_y)]
        if finite_y.size:
            ymin = float(np.nanmin(finite_y))
            ymax = float(np.nanmax(finite_y))
            span = ymax - ymin
            pad = 0.14 * span if span > 0 else max(abs(ymax) * 0.14, 0.1)
            floor_zero = key != "control_sparc"
            ax.set_ylim(max(0.0, ymin - pad) if floor_zero else ymin - pad, ymax + pad)
        ax.legend(frameon=False, fontsize=8, loc="best")

    fig.suptitle("FM-UE correlations with AMD2 and reaching P/NP", fontsize=15, y=0.965)
    fig.text(
        0.5,
        0.315,
        "Spearman correlations across stroke participants. Reaching P/NP uses primary inside-box Y.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(output_path, dpi=220)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def plot_stats_table(results: Sequence[Dict[str, object]], output_path: Path) -> None:
    table_rows: List[List[str]] = []
    for row in results:
        rho = float(row["spearman_rho"])
        raw_p = float(row["raw_p"])
        holm_p = float(row["holm_p"])
        table_rows.append([
            str(row["metric_label"]),
            str(row["n"]),
            f"{rho:.3f}" if np.isfinite(rho) else "n/a",
            f"{raw_p:.3g}{_p_stars(raw_p)}" if np.isfinite(raw_p) else "n/a",
            f"{holm_p:.3g}{row['holm_stars']}" if np.isfinite(holm_p) else "n/a",
        ])

    fig = plt.figure(figsize=(8.5, 3.6))
    fig.suptitle("FM-UE correlation statistics", fontsize=15, y=0.90)
    ax = fig.add_axes((0.07, 0.27, 0.86, 0.48))
    ax.axis("off")
    table = ax.table(
        cellText=table_rows,
        colLabels=["Metric", "n", "Spearman rho", "Raw p", "Holm p"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.36, 0.10, 0.18, 0.18, 0.18],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.7)
    for (row_idx, _), cell in table.get_celld().items():
        cell.set_edgecolor("#BDBDBD")
        cell.set_linewidth(0.6)
        if row_idx == 0:
            cell.set_facecolor("#EFEFEF")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("white")
    fig.text(0.5, 0.10, "Holm correction is applied across these two Spearman tests.", ha="center", fontsize=8.5)
    fig.savefig(output_path, dpi=220)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def write_methods_note(output_path: Path) -> None:
    output_path.write_text(
        "FM-UE Holm-corrected correlation analysis\n"
        "========================================\n\n"
        "This analysis tests two Spearman correlations with FM-UE paretic-side score:\n"
        "1. Control AMD2, paretic-side control session.\n"
        "2. Reaching P/NP without support, primary inside-box depth metric.\n\n"
        "Holm correction is applied across the two raw Spearman p-values as one family.\n",
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metric_points = collect_metric_points()
    write_points_csv(metric_points, OUTPUT_DIR / "fm_holm_correlation_points.csv")
    results = write_results_csv(metric_points, OUTPUT_DIR / "fm_holm_correlation_results.csv")
    plot_correlations(metric_points, results, OUTPUT_DIR / "fm_holm_correlations.png")
    plot_correlations(metric_points, results, OUTPUT_DIR / "fm_holm_correlations_no_grid.png", show_grid=False)
    plot_stats_table(results, OUTPUT_DIR / "fm_holm_correlation_stats.png")
    write_methods_note(OUTPUT_DIR / "fm_holm_methods.txt")
    print(f"Saved FM Holm-corrected correlations to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
