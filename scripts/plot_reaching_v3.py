from __future__ import annotations

import csv
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from plot_control_v4 import _format_corr, _plot_linear_fit, load_clinical_groups, load_fm_p_scores

try:
    from scipy.stats import kruskal, mannwhitneyu, norm, rankdata, wilcoxon  # type: ignore
except Exception:  # pragma: no cover
    kruskal = None
    mannwhitneyu = None
    norm = None
    rankdata = None
    wilcoxon = None


ROOT = Path(__file__).resolve().parents[2]
PREPRO_DIR = ROOT / "Prepro"
CSV_PATH = ROOT / "ExpStroke_data.csv"
OUTPUT_DIR = PREPRO_DIR / "plots" / "reaching_v3"
DATED_OUTPUT_DIR = OUTPUT_DIR / "081326"
REACHING_BOX_HEIGHT_YLIM = (-0.02, 0.02)

EXAMPLE_SUBJECTS = ["ID023", "ID025", "ID032", "ID026"]
DEFAULT_FOUR_SESSIONS = ("S001", "S002", "S003", "S004")
REACHING_SESSION_OVERRIDES = {
    "ID033": ("S001", "S002", "S005", "S006"),
}

CS_SUBJECTS = [
    "ID024", "ID025", "ID026", "ID027", "ID030",
    "ID031", "ID032", "ID033", "ID034", "ID035",
    "ID036", "ID038", "ID039", "ID041", "ID042",
    "ID057", "ID058", "ID064", "ID066", "ID067",
    "ID068", "ID069", "ID070", "ID071", "ID073",
    "ID074", "ID075", "ID076",
]
OC_SUBJECTS = [
    "ID023", "ID048", "ID050", "ID051", "ID054",
    "ID055", "ID056", "ID059", "ID061", "ID062",
    "ID063", "ID072",
]


def sync_dated_output(output_dir: Path = OUTPUT_DIR, dated_output_dir: Path = DATED_OUTPUT_DIR) -> None:
    """Copy only the current requested reaching-task outputs into the dated folder."""
    dated_output_dir.mkdir(parents=True, exist_ok=True)
    keep_names = {
        "fm_primary_inside_box_2x2.csv",
        "fm_primary_inside_box_2x2.png",
        "pnp_ratio_inside_box_primary.csv",
        "pnp_ratio_inside_box_primary_summary.csv",
        "pnp_ratio_inside_box_primary.png",
        "pnp_ratio_inside_box_primary.svg",
        "expstroke_mep_group_differences_p_inside_box_y_only.png",
        "expstroke_mep_group_differences_p_inside_box_y_only.svg",
        "reaching_inside_box_y_and_pnp_2x2.png",
        "reaching_inside_box_y_and_pnp_2x2.svg",
        "reaching_inside_box_y_and_pnp_2x2_stats.png",
        "reaching_inside_box_y_and_pnp_2x2_stats.svg",
        "reaching_inside_box_y_and_pnp_2x2_stats.csv",
    }
    for name in keep_names:
        path = output_dir / name
        if path.exists():
            shutil.copy2(path, dated_output_dir / path.name)

BETWEEN_SESSION_MAP = [
    ("ID024", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID025", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID026", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID027", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID030", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID031", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID032", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID034", "S001", "S002", "S003", "S004", "S009", "S008", "S007", "S010"),
    ("ID036", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID038", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID039", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID041", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID042", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID057", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID058", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID064", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID066", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID067", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID068", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID069", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID071", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID073", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID074", "S001", "S002", "S003", "S004", "S005", "S006", "S007", "S008"),
    ("ID075", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
    ("ID076", "S001", "S002", "S003", "S004", "S007", "S008", "S009", "S010"),
]


def get_reaching_sessions(subject_id: str) -> Tuple[str, str, str, str]:
    return REACHING_SESSION_OVERRIDES.get(subject_id, DEFAULT_FOUR_SESSIONS)


def side_labels_for_group(group: str) -> Tuple[str, str]:
    """Return labels for the reference and comparison sides."""
    if group == "older_control":
        return "D", "ND"
    return "NP", "P"


def load_subject_payload(subject_id: str, prepro_dir: Path = PREPRO_DIR) -> Optional[Dict[str, object]]:
    path = prepro_dir / f"{subject_id}_rea.pkl"
    if not path.exists():
        return None
    with path.open("rb") as fh:
        return pickle.load(fh)


def trial_y_distance(payload: Dict[str, object], session: str, trial_idx: int) -> float:
    """Return positive vertical reach distance for one trial, with the start at Y=0."""
    session_data = payload.get("data", {}).get(session, {})
    if not isinstance(session_data, dict):
        return float("nan")
    traces = session_data.get("C", [])
    onsets = session_data.get("imoveonset", [])
    if trial_idx >= len(traces) or traces[trial_idx] is None:
        return float("nan")
    xy = np.asarray(traces[trial_idx], dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2:
        return float("nan")
    onset = onsets[trial_idx] if trial_idx < len(onsets) else np.nan
    start = int(onset) if np.isfinite(onset) and 0 <= int(onset) < len(xy) else 0
    seg = xy[start:, :2]
    valid = np.isfinite(seg).all(axis=1)
    seg = seg[valid]
    if seg.size == 0:
        return float("nan")
    return float(max(np.nanmax(seg[:, 1]), 0.0))


def trial_y_distance_inside_box(payload: Dict[str, object], session: str, trial_idx: int) -> float:
    """Return max hand_z while raw hand_y height is inside the reaching box."""
    session_data = payload.get("data", {}).get(session, {})
    if not isinstance(session_data, dict):
        return float("nan")
    tables = session_data.get("tables", [])
    onsets = session_data.get("imoveonset", [])
    if trial_idx >= len(tables) or tables[trial_idx] is None:
        return float("nan")
    table = tables[trial_idx]
    if not all(col in table for col in ("hand_y", "hand_z")):
        return float("nan")
    hand_y = np.asarray(table["hand_y"], dtype=float)
    hand_z = np.asarray(table["hand_z"], dtype=float)
    onset = onsets[trial_idx] if trial_idx < len(onsets) else np.nan
    start = int(onset) if np.isfinite(onset) and 0 <= int(onset) < len(hand_z) else 0
    hand_y = hand_y[start:]
    hand_z = hand_z[start:]
    y_min, y_max = REACHING_BOX_HEIGHT_YLIM
    valid = np.isfinite(hand_y) & np.isfinite(hand_z) & (hand_y >= y_min) & (hand_y <= y_max)
    if not np.any(valid):
        return float("nan")
    return float(max(np.nanmax(hand_z[valid]), 0.0))


def session_range_y(payload: Dict[str, object], session: str, trials: Sequence[int] = range(4, 9)) -> float:
    selected = [trial_y_distance(payload, session, idx) for idx in trials]
    selected = [value for value in selected if np.isfinite(value)]
    if not selected:
        return float("nan")
    return float(np.nanmean(selected))


def session_range_y_inside_box(payload: Dict[str, object], session: str, trials: Sequence[int] = range(4, 9)) -> float:
    selected = [trial_y_distance_inside_box(payload, session, idx) for idx in trials]
    selected = [value for value in selected if np.isfinite(value)]
    if not selected:
        return float("nan")
    return float(np.nanmean(selected))


def session_range_mean(payload: Dict[str, object], session: str) -> float:
    return session_range_y(payload, session)


def four_session_values(subject_id: str) -> Optional[Dict[str, object]]:
    payload = load_subject_payload(subject_id)
    if payload is None:
        return None
    sessions = get_reaching_sessions(subject_id)
    y_values = [session_range_y(payload, session) for session in sessions]
    y_inside_box_values = [session_range_y_inside_box(payload, session) for session in sessions]
    if not all(np.isfinite(y_values)):
        return None
    ratios = [y_values[1] / y_values[0], y_values[3] / y_values[2]]
    ratios_inside_box = [
        y_inside_box_values[1] / y_inside_box_values[0] if y_inside_box_values[0] else float("nan"),
        y_inside_box_values[3] / y_inside_box_values[2] if y_inside_box_values[2] else float("nan"),
    ]
    return {
        "subject_id": subject_id,
        "sessions": sessions,
        "range_y": y_values,
        "range_y_inside_box": y_inside_box_values,
        "ratio": ratios,
        "ratio_inside_box": ratios_inside_box,
        "mean_d_nd_with_support": float(np.nanmean([y_values[0], y_values[2]])),
        "mean_d_nd_without_support": float(np.nanmean([y_values[1], y_values[3]])),
        "mean_d_nd_with_support_inside_box": float(np.nanmean([y_inside_box_values[0], y_inside_box_values[2]])),
        "mean_d_nd_without_support_inside_box": float(np.nanmean([y_inside_box_values[1], y_inside_box_values[3]])),
    }


def support_normalized_values(subject_id: str) -> Optional[Dict[str, object]]:
    """Return comparison/reference distance ratios for with- and without-support conditions."""
    values = four_session_values(subject_id)
    if values is None:
        return None
    y_values = values["range_y"]
    np_with, np_without, p_with, p_without = [float(value) for value in y_values]
    if np_with == 0 or np_without == 0:
        return None
    return {
        **values,
        "ratio_p_over_np_with_support": p_with / np_with,
        "ratio_p_over_np_without_support": p_without / np_without,
        "mean_d_nd_with_support": float(np.nanmean([np_with, p_with])),
        "mean_d_nd_without_support": float(np.nanmean([np_without, p_without])),
        "ratio_p_over_np_with_support_inside_box": (
            float(values["range_y_inside_box"][2]) / float(values["range_y_inside_box"][0])
            if float(values["range_y_inside_box"][0]) else float("nan")
        ),
        "ratio_p_over_np_without_support_inside_box": (
            float(values["range_y_inside_box"][3]) / float(values["range_y_inside_box"][1])
            if float(values["range_y_inside_box"][1]) else float("nan")
        ),
    }


def oc_mean_for_condition(row: Dict[str, object], condition: str, y_key: str = "range_y") -> float:
    """Return one older-control subject value: mean of D and ND for a support condition."""
    suffix = "_inside_box" if y_key == "range_y_inside_box" else ""
    key = f"mean_d_nd_with_support{suffix}" if condition == "With" else f"mean_d_nd_without_support{suffix}"
    if key in row:
        return float(row[key])
    range_y = row.get(y_key, [])
    idx_pair = (0, 2) if condition == "With" else (1, 3)
    values = [float(range_y[idx]) for idx in idx_pair if idx < len(range_y) and np.isfinite(float(range_y[idx]))]
    return float(np.nanmean(values)) if values else float("nan")


def oc_mean_without_over_with_ratio(row: Dict[str, object], y_key: str = "range_y") -> float:
    with_value = oc_mean_for_condition(row, "With", y_key)
    without_value = oc_mean_for_condition(row, "Without", y_key)
    if not (np.isfinite(with_value) and np.isfinite(without_value)) or with_value == 0:
        return float("nan")
    return without_value / with_value


def load_grouped_four_session_values() -> Dict[str, List[Dict[str, object]]]:
    clinical_groups = load_clinical_groups(CSV_PATH)
    grouped: Dict[str, List[Dict[str, object]]] = {"pos": [], "neg": [], "older_control": []}
    for sid in CS_SUBJECTS:
        group = clinical_groups.get(sid)
        if group not in {"pos", "neg"}:
            continue
        values = four_session_values(sid)
        if values is not None:
            grouped[group].append(values)
    for sid in OC_SUBJECTS:
        values = four_session_values(sid)
        if values is not None:
            grouped["older_control"].append(values)
    return grouped


def load_grouped_support_normalized_values() -> Dict[str, List[Dict[str, object]]]:
    clinical_groups = load_clinical_groups(CSV_PATH)
    grouped: Dict[str, List[Dict[str, object]]] = {"pos": [], "neg": [], "older_control": []}
    for sid in CS_SUBJECTS:
        group = clinical_groups.get(sid)
        if group not in {"pos", "neg"}:
            continue
        values = support_normalized_values(sid)
        if values is not None:
            grouped[group].append(values)
    for sid in OC_SUBJECTS:
        values = support_normalized_values(sid)
        if values is not None:
            grouped["older_control"].append(values)
    return grouped


def export_four_session_summary(output_path: Path, grouped: Dict[str, List[Dict[str, object]]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "subject_id", "group", "session_1", "session_2", "session_3", "session_4",
            "range_y_session_1", "range_y_session_2", "range_y_session_3", "range_y_session_4",
            "range_y_inside_box_session_1", "range_y_inside_box_session_2",
            "range_y_inside_box_session_3", "range_y_inside_box_session_4",
            "ratio_np", "ratio_p", "ratio_inside_box_np", "ratio_inside_box_p",
            "mean_d_nd_with_support", "mean_d_nd_without_support",
            "mean_d_nd_with_support_inside_box", "mean_d_nd_without_support_inside_box",
        ])
        for group, rows in grouped.items():
            for row in rows:
                sessions = row["sessions"]
                y_values = row["range_y"]
                y_inside_box_values = row["range_y_inside_box"]
                ratios = row["ratio"]
                ratios_inside_box = row["ratio_inside_box"]
                writer.writerow([
                    row["subject_id"],
                    group,
                    *sessions,
                    *y_values,
                    *y_inside_box_values,
                    *ratios,
                    *ratios_inside_box,
                    row.get("mean_d_nd_with_support", ""),
                    row.get("mean_d_nd_without_support", ""),
                    row.get("mean_d_nd_with_support_inside_box", ""),
                    row.get("mean_d_nd_without_support_inside_box", ""),
                ])


def export_support_normalized_summary(output_path: Path, grouped: Dict[str, List[Dict[str, object]]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "subject_id", "group", "reference_side", "comparison_side",
            "reference_with_session", "reference_without_session",
            "comparison_with_session", "comparison_without_session",
            "reference_with_distance", "reference_without_distance",
            "comparison_with_distance", "comparison_without_distance",
            "reference_with_distance_inside_box", "reference_without_distance_inside_box",
            "comparison_with_distance_inside_box", "comparison_without_distance_inside_box",
            "comparison_over_reference_with_support",
            "comparison_over_reference_without_support",
            "comparison_over_reference_with_support_inside_box",
            "comparison_over_reference_without_support_inside_box",
            "mean_d_nd_with_support",
            "mean_d_nd_without_support",
            "mean_d_nd_with_support_inside_box",
            "mean_d_nd_without_support_inside_box",
        ])
        for group, rows in grouped.items():
            reference_side, comparison_side = side_labels_for_group(group)
            for row in rows:
                writer.writerow([
                    row["subject_id"],
                    group,
                    reference_side,
                    comparison_side,
                    *row["sessions"],
                    *row["range_y"],
                    *row["range_y_inside_box"],
                    row["ratio_p_over_np_with_support"],
                    row["ratio_p_over_np_without_support"],
                    row.get("ratio_p_over_np_with_support_inside_box", ""),
                    row.get("ratio_p_over_np_without_support_inside_box", ""),
                    row.get("mean_d_nd_with_support", ""),
                    row.get("mean_d_nd_without_support", ""),
                    row.get("mean_d_nd_with_support_inside_box", ""),
                    row.get("mean_d_nd_without_support_inside_box", ""),
                ])


def _plot_lines_with_mean(ax: object, values: np.ndarray, labels: Tuple[str, str], ylabel: str, colors: Tuple[str, str], ylim: Tuple[float, float]) -> None:
    x = np.array([1.0, 2.0])
    for row in values:
        if np.isfinite(row).all():
            ax.plot(x, row, color="#AFAFAF", linewidth=0.8, alpha=0.75)
    if values.size:
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        for idx, (m, s) in enumerate(zip(mean, std), start=1):
            ax.errorbar(idx, m, s, fmt="o", color=colors[idx - 1], ecolor=colors[idx - 1], capsize=4, markersize=7, linewidth=1.5)
    ax.set_xlim(0.5, 2.5)
    ax.set_ylim(*ylim)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", alpha=0.25)


def _p_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def _format_paired_p_value(first: np.ndarray, second: np.ndarray) -> str:
    if wilcoxon is None or first.size == 0 or second.size == 0:
        return "p=n/a"
    try:
        result = wilcoxon(first, second)
    except ValueError:
        return "p=n/a"
    return f"p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _format_group_p_value(pos_vals: np.ndarray, neg_vals: np.ndarray) -> str:
    if mannwhitneyu is None or pos_vals.size == 0 or neg_vals.size == 0:
        return "p=n/a"
    try:
        result = mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
    except ValueError:
        return "p=n/a"
    return f"p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _format_kruskal_p_value(*groups: np.ndarray) -> str:
    if kruskal is None or any(group.size == 0 for group in groups):
        return "p=n/a"
    try:
        result = kruskal(*groups)
    except ValueError:
        return "p=n/a"
    return f"p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _kruskal_p_value(*groups: np.ndarray) -> float:
    if kruskal is None or any(group.size == 0 for group in groups):
        return float("nan")
    try:
        result = kruskal(*groups)
    except ValueError:
        return float("nan")
    return float(result.pvalue)


def _holm_adjust(p_values: List[float]) -> List[float]:
    indexed = sorted([(idx, p_value) for idx, p_value in enumerate(p_values) if np.isfinite(p_value)], key=lambda item: item[1])
    adjusted = [float("nan")] * len(p_values)
    running_max = 0.0
    m = len(indexed)
    for rank, (idx, p_value) in enumerate(indexed):
        value = min(1.0, (m - rank) * p_value)
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def _dunn_holm_posthoc_rows(group_labels: List[str], group_arrays: List[np.ndarray]) -> List[Dict[str, object]]:
    if norm is None or rankdata is None or any(arr.size == 0 for arr in group_arrays):
        return []
    finite_arrays = [np.asarray(arr, dtype=float).reshape(-1) for arr in group_arrays]
    finite_arrays = [arr[np.isfinite(arr)] for arr in finite_arrays]
    if any(arr.size == 0 for arr in finite_arrays):
        return []
    combined = np.concatenate(finite_arrays)
    ranks = rankdata(combined)
    n_total = combined.size
    _, tie_counts = np.unique(combined, return_counts=True)
    tie_term = float(np.sum(tie_counts**3 - tie_counts)) / (12.0 * (n_total - 1)) if n_total > 1 else 0.0
    variance_base = (n_total * (n_total + 1) / 12.0) - tie_term
    if variance_base <= 0:
        return []

    rank_means: List[float] = []
    offset = 0
    for arr in finite_arrays:
        group_ranks = ranks[offset : offset + arr.size]
        rank_means.append(float(np.nanmean(group_ranks)))
        offset += arr.size

    pair_rows: List[Dict[str, object]] = []
    raw_p_values: List[float] = []
    for first_idx in range(len(finite_arrays)):
        for second_idx in range(first_idx + 1, len(finite_arrays)):
            first = finite_arrays[first_idx]
            second = finite_arrays[second_idx]
            denom = np.sqrt(variance_base * (1.0 / first.size + 1.0 / second.size))
            if denom <= 0:
                p_value = float("nan")
                z_value = float("nan")
            else:
                z_value = (rank_means[first_idx] - rank_means[second_idx]) / denom
                p_value = float(2.0 * norm.sf(abs(z_value)))
            raw_p_values.append(p_value)
            pair_rows.append({
                "comparison": f"{group_labels[first_idx]} vs {group_labels[second_idx]}",
                "z": z_value,
                "raw_p": p_value,
            })

    adjusted = _holm_adjust(raw_p_values)
    for row, adjusted_p in zip(pair_rows, adjusted):
        row["holm_p"] = adjusted_p
        row["stars"] = _p_stars(adjusted_p)
    return pair_rows


def _format_posthoc_summary(group_labels: List[str], group_arrays: List[np.ndarray]) -> str:
    rows = _dunn_holm_posthoc_rows(group_labels, group_arrays)
    if not rows:
        return "Post-hoc: n.s."
    lines = ["Post-hoc Holm:"]
    for row in rows:
        holm_p = float(row.get("holm_p", float("nan")))
        p_text = f"{holm_p:.3g}" if np.isfinite(holm_p) else "n/a"
        lines.append(f"{row['comparison']}: p={p_text}{row.get('stars', '')}")
    return "\n".join(lines)


def _add_stats_above_axis(ax: object, primary_text: str, posthoc_text: str = "", fontsize: float = 6.8) -> None:
    text = primary_text if not posthoc_text else f"{primary_text}\n{posthoc_text}"
    ax.text(
        0.5,
        1.03,
        text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        linespacing=1.08,
        clip_on=False,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#BDBDBD", "alpha": 0.94},
    )


def load_reaching_metric_group_columns(
    grouped: Dict[str, List[Dict[str, object]]],
    y_key: str = "range_y",
    ratio_key: str = "ratio",
    label_suffix: str = "",
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    specs = [
        (f"Reaching - NP distance ratio{label_suffix}", (ratio_key, 0)),
        (f"Reaching - P distance ratio{label_suffix}", (ratio_key, 1)),
        (f"Reaching - NP Y range - With support{label_suffix}", (y_key, 0)),
        (f"Reaching - NP Y range - Without support{label_suffix}", (y_key, 1)),
        (f"Reaching - P Y range - With support{label_suffix}", (y_key, 2)),
        (f"Reaching - P Y range - Without support{label_suffix}", (y_key, 3)),
    ]
    output: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for label, key in specs:
        arrays = []
        for group in ("pos", "neg"):
            values: List[float] = []
            for row in grouped[group]:
                if isinstance(key, tuple):
                    raw = row[key[0]][key[1]]
                else:
                    raw = row[key]
                value = float(raw)
                if np.isfinite(value):
                    values.append(value)
            arrays.append(np.array(values, dtype=float))
        if arrays[0].size and arrays[1].size:
            output.append((label, arrays[0], arrays[1]))
    return output


def load_reaching_side_group_columns(
    grouped: Dict[str, List[Dict[str, object]]],
    side: str,
    y_key: str = "range_y",
) -> List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]:
    """Load reaching Y-range values for one stroke side plus older-control mean(D,ND)."""
    side = side.upper()
    if side == "NP":
        side_indices = (0, 1)
    elif side == "P":
        side_indices = (2, 3)
    else:
        raise ValueError("side must be 'P' or 'NP'")
    oc_side = "mean(D,ND)"

    output: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for condition_label, range_idx in (("With support", side_indices[0]), ("Without support", side_indices[1])):
        arrays: List[np.ndarray] = []
        for group in ("pos", "neg", "older_control"):
            values: List[float] = []
            for row in grouped[group]:
                if group == "older_control":
                    value = oc_mean_for_condition(row, "With" if condition_label == "With support" else "Without", y_key)
                else:
                    value = float(row[y_key][range_idx])
                if np.isfinite(value):
                    values.append(value)
            arrays.append(np.array(values, dtype=float))
        if all(arr.size for arr in arrays):
            output.append((condition_label, oc_side, arrays[0], arrays[1], arrays[2]))
    return output


def load_reaching_ratio_group_columns(
    grouped: Dict[str, List[Dict[str, object]]],
    y_key: str = "range_y",
    ratio_key: str = "ratio",
) -> List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Load without/with reaching ratios for MEP+/MEP-/OC comparisons."""
    specs = [
        ("NP without / NP with", ("ratio", 0)),
        ("P without / P with", ("ratio", 1)),
    ]
    output: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for condition_label, key in specs:
        arrays: List[np.ndarray] = []
        for group in ("pos", "neg", "older_control"):
            values: List[float] = []
            for row in grouped[group]:
                if group == "older_control":
                    value = oc_mean_without_over_with_ratio(row, y_key)
                elif isinstance(key, tuple):
                    value = float(row[ratio_key][key[1]])
                else:
                    value = float(row[key])
                if np.isfinite(value):
                    values.append(value)
            arrays.append(np.array(values, dtype=float))
        if all(arr.size for arr in arrays):
            output.append((condition_label, arrays[0], arrays[1], arrays[2]))
    return output


def load_reaching_support_pairs(
    grouped: Dict[str, List[Dict[str, object]]],
    y_key: str = "range_y",
    label_suffix: str = "",
) -> List[Tuple[str, Dict[str, Dict[str, np.ndarray]]]]:
    specs = [
        (f"Reaching - NP or OC mean(D,ND) Y range{label_suffix}", ((y_key, 0), (y_key, 1))),
        (f"Reaching - P or OC mean(D,ND) Y range{label_suffix}", ((y_key, 2), (y_key, 3))),
    ]
    output: List[Tuple[str, Dict[str, Dict[str, np.ndarray]]]] = []
    for label, keys in specs:
        values: Dict[str, Dict[str, List[float]]] = {
            "pos": {"With": [], "Without": []},
            "neg": {"With": [], "Without": []},
            "older_control": {"With": [], "Without": []},
        }
        for group in ("pos", "neg", "older_control"):
            for row in grouped[group]:
                pair: List[float] = []
                for key in keys:
                    if group == "older_control" and isinstance(key, tuple):
                        raw = oc_mean_for_condition(row, "With" if key[1] in {0, 2} else "Without", y_key)
                    elif isinstance(key, tuple):
                        raw = row[key[0]][key[1]]
                    else:
                        raw = row[key]
                    pair.append(float(raw))
                if np.isfinite(pair).all():
                    values[group]["With"].append(pair[0])
                    values[group]["Without"].append(pair[1])
        arr_values = {
            group: {condition: np.array(condition_values, dtype=float) for condition, condition_values in group_values.items()}
            for group, group_values in values.items()
        }
        if all(arr_values[group][condition].size > 0 for group in ("pos", "neg", "older_control") for condition in ("With", "Without")):
            output.append((label, arr_values))
    return output


def _draw_distance_ratio_pair(
    ax: object,
    title: str,
    side_label: str,
    with_height: float,
    without_height: float,
    ratio_text: str,
    colors: Tuple[str, str],
) -> None:
    dark = "#2E4057"
    ax.set_title(title, fontsize=13, weight="bold", pad=8)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9)
    ax.axis("off")

    x_positions = [3.0, 7.0]
    heights = [with_height, without_height]
    labels = ["With support", "Without support"]
    for x, height, label, color in zip(x_positions, heights, labels, colors):
        ax.add_patch(plt.Rectangle((x - 0.55, 1.0), 1.1, 6.6, facecolor="#F8FAFC", edgecolor=dark, linewidth=1.0))
        ax.add_patch(plt.Rectangle((x - 0.42, 1.0), 0.84, height, facecolor=color, edgecolor=dark, linewidth=0.9, alpha=0.55))
        ax.plot([x, x], [1.0, 1.0 + height], color=color, linewidth=4.0, solid_capstyle="round")
        ax.scatter([x], [1.0 + height], s=42, color=dark, zorder=5)
        ax.text(x, 0.45, label, ha="center", va="top", fontsize=9, color=dark)
        ax.text(x, 8.05, f"{side_label} distance", ha="center", va="bottom", fontsize=8.5, color=dark)

    _draw_arrow = ax.annotate
    _draw_arrow("", xy=(6.25, 4.35), xytext=(3.75, 4.35), arrowprops={"arrowstyle": "->", "color": dark, "linewidth": 1.5})
    ax.text(5.0, 4.75, "compare", ha="center", va="bottom", fontsize=8.5, color=dark)
    ax.text(
        5.0,
        8.55,
        ratio_text,
        ha="center",
        va="top",
        fontsize=10,
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "#D8DEE9", "alpha": 0.96, "pad": 4},
    )


def plot_reaching_distance_ratio_method_explanation(output_path: Path) -> None:
    """Explain reaching distance-ratio normalization used for the group figures."""
    dark = "#2E4057"
    blue = "#4C78A8"
    red = "#E45756"
    green = "#54A24B"
    gray = "#8C99A6"

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5))
    axes_arr = axes.reshape(-1)

    _draw_distance_ratio_pair(
        axes_arr[0],
        "NP distance ratio",
        "NP",
        with_height=5.9,
        without_height=4.8,
        ratio_text="NP_without / NP_with",
        colors=(blue, blue),
    )
    _draw_distance_ratio_pair(
        axes_arr[1],
        "P distance ratio",
        "P",
        with_height=5.2,
        without_height=3.1,
        ratio_text="P_without / P_with",
        colors=(red, red),
    )

    ax = axes_arr[2]
    ax.set_title("Older controls", fontsize=13, weight="bold", pad=8)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9)
    ax.axis("off")
    for x, label, height_d, height_nd in [(3.0, "With support", 5.6, 6.2), (7.0, "Without support", 5.0, 5.4)]:
        ax.add_patch(plt.Rectangle((x - 0.75, 1.0), 0.58, height_d, facecolor=green, edgecolor=dark, linewidth=0.8, alpha=0.45))
        ax.add_patch(plt.Rectangle((x + 0.17, 1.0), 0.58, height_nd, facecolor=gray, edgecolor=dark, linewidth=0.8, alpha=0.45))
        mean_height = float(np.mean([height_d, height_nd]))
        ax.plot([x - 0.95, x + 0.95], [1.0 + mean_height, 1.0 + mean_height], color=dark, linewidth=2.2)
        ax.text(x, 0.45, label, ha="center", va="top", fontsize=9, color=dark)
    ax.annotate("", xy=(6.25, 4.35), xytext=(3.75, 4.35), arrowprops={"arrowstyle": "->", "color": dark, "linewidth": 1.5})
    ax.text(
        5.0,
        8.86,
        "OC ratio = mean(D,ND)_without / mean(D,ND)_with",
        ha="center",
        va="top",
        fontsize=10,
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "#D8DEE9", "alpha": 0.96, "pad": 4},
    )

    ax = axes_arr[3]
    ax.set_title("How to read the ratio", fontsize=13, weight="bold", pad=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    lines = [
        ("Ratio = 1.0", "same distance with and without support"),
        ("Ratio < 1.0", "shorter distance without support"),
        ("Ratio > 1.0", "longer distance without support"),
    ]
    y = 0.76
    for heading, text in lines:
        ax.text(0.05, y, heading, fontsize=12, weight="bold", color=dark, ha="left")
        ax.text(0.05, y - 0.09, text, fontsize=10.5, color="#4A5568", ha="left")
        y -= 0.22
    ax.axhline(0.11, xmin=0.05, xmax=0.95, color="#D8DEE9", linewidth=1.0)
    ax.text(
        0.05,
        0.015,
        "Each participant contributes one ratio per side.\nFor OC, D and ND are averaged before the ratio is calculated.",
        fontsize=10,
        color=dark,
        ha="left",
        va="bottom",
    )

    fig.suptitle("Reaching-task distance ratio", fontsize=18, weight="bold", y=0.98)
    fig.text(
        0.5,
        0.018,
        "Distance is the reaching Y range. Ratios compare without-support distance to with-support distance within the same side.",
        ha="center",
        fontsize=9.5,
        color=dark,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_example_trajectories(output_path: Path) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(12, 12), sharex=True, sharey=True)
    light_blue = "#9CC7F3"
    dark_blue = "#1A1A70"
    light_red = "#F2A7A7"
    dark_red = "#8C141F"
    for row, sid in enumerate(EXAMPLE_SUBJECTS):
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        sessions = DEFAULT_FOUR_SESSIONS
        colors = [light_blue, light_blue, dark_blue, dark_blue] if row == 0 else [light_red, light_red, dark_red, dark_red]
        data = payload.get("data", {})
        for col, session in enumerate(sessions):
            ax = axes[row, col]
            ax.set_title(f"{sid} {session}")
            session_data = data.get(session, {}) if isinstance(data, dict) else {}
            traces = session_data.get("C", []) if isinstance(session_data, dict) else []
            onsets = session_data.get("imoveonset", []) if isinstance(session_data, dict) else []
            for tr in range(4, 9):
                if tr >= len(traces) or traces[tr] is None:
                    continue
                xy = np.asarray(traces[tr], dtype=float)
                if xy.ndim != 2 or xy.shape[1] < 2:
                    continue
                onset = onsets[tr] if tr < len(onsets) else np.nan
                start = int(onset) if np.isfinite(onset) and int(onset) < len(xy) else 0
                seg = xy[start:, :2]
                valid = np.isfinite(seg).all(axis=1)
                seg = seg[valid]
                if seg.size == 0:
                    continue
                imax = int(np.nanargmax(seg[:, 1])) + 1
                ax.plot(seg[:imax, 0], seg[:imax, 1], color=colors[col], linewidth=1.4, alpha=0.85)
            ax.add_patch(plt.Circle((0, 0), 0.01, edgecolor="black", facecolor="black", linewidth=1.0))
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(-0.2, 0.2)
            ax.set_ylim(-0.01, 0.5)
            ax.grid(True, alpha=0.25)
    fig.suptitle("Reaching trajectories", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_subject_p_side_trajectories(output_path: Path, subject_id: str = "ID075") -> None:
    payload = load_subject_payload(subject_id)
    if payload is None:
        raise ValueError(f"No reaching data found for {subject_id}")
    sessions = get_reaching_sessions(subject_id)
    session_specs = [
        (sessions[2], "P with support", "#2F80ED"),
        (sessions[3], "P without support", "#D9534F"),
    ]
    trial_indices = range(4, 9)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 6.4), sharex=True, sharey=True)
    all_segments: List[np.ndarray] = []
    panel_distance_texts: List[str] = []

    for ax, (session, title, color) in zip(axes, session_specs):
        session_data = payload.get("data", {}).get(session, {})
        traces = session_data.get("C", []) if isinstance(session_data, dict) else []
        onsets = session_data.get("imoveonset", []) if isinstance(session_data, dict) else []
        trial_distances: List[Tuple[int, float]] = []

        for trial_idx in trial_indices:
            if trial_idx >= len(traces) or traces[trial_idx] is None:
                continue
            xy = np.asarray(traces[trial_idx], dtype=float)
            if xy.ndim != 2 or xy.shape[1] < 2:
                continue
            onset = onsets[trial_idx] if trial_idx < len(onsets) else np.nan
            start = int(onset) if np.isfinite(onset) and 0 <= int(onset) < len(xy) else 0
            seg = xy[start:, :2]
            valid = np.isfinite(seg).all(axis=1)
            seg = seg[valid]
            if seg.size == 0:
                continue
            all_segments.append(seg)
            distance = trial_y_distance(payload, session, trial_idx)
            trial_distances.append((trial_idx + 1, distance))
            ax.plot(seg[:, 0], seg[:, 1], color=color, linewidth=1.45, alpha=0.55)

        finite_distances = [distance for _, distance in trial_distances if np.isfinite(distance)]
        distance_lines = [f"Trial {trial}: {distance:.3f} m" for trial, distance in trial_distances if np.isfinite(distance)]
        if finite_distances:
            distance_lines.append(f"Mean: {float(np.nanmean(finite_distances)):.3f} m")
        distance_text = "\n".join(distance_lines)
        panel_distance_texts.append(f"{title}: Y distance=max(+Y), start=0\n{distance_text}")
        ax.set_title(f"{title} ({session})")
        ax.add_patch(plt.Circle((0, 0), 0.01, edgecolor="black", facecolor="white", linewidth=1.2, zorder=3))
        ax.set_xlabel("X position (m)")
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Y position (m)")

    if all_segments:
        points = np.vstack(all_segments)
        xmin, xmax = float(np.nanmin(points[:, 0])), float(np.nanmax(points[:, 0]))
        ymin, ymax = float(np.nanmin(points[:, 1])), float(np.nanmax(points[:, 1]))
        xpad = max(0.02, 0.12 * (xmax - xmin))
        ypad = max(0.03, 0.12 * (ymax - ymin))
        for ax in axes:
            ax.set_xlim(xmin - xpad, xmax + xpad)
            ax.set_ylim(ymin - ypad, ymax + ypad)

    fig.suptitle(f"{subject_id} P-side reaching trajectories", fontsize=15)
    for x_pos, distance_text in zip((0.28, 0.74), panel_distance_texts):
        fig.text(
            x_pos,
            0.12,
            distance_text,
            ha="center",
            va="center",
            fontsize=8.2,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.95, "pad": 4.0},
        )
    fig.text(0.5, 0.025, "Panels show trials 5-9, matching the reaching distance-ratio analysis window.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.31, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_np_p_summary(output_path: Path, grouped: Dict[str, List[Dict[str, object]]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    specs = [
        ("Stroke participants", grouped["pos"] + grouped["neg"], ("NP", "P"), ("#F2A7A7", "#8C141F")),
        ("Older controls", grouped["older_control"], ("D", "ND"), ("#9CC7F3", "#1A1A70")),
    ]
    for row_idx, (title, rows, labels, colors) in enumerate(specs):
        ratio = np.array([row["ratio"] for row in rows], dtype=float)
        y_values = np.array([[row["range_y"][0], row["range_y"][2]] for row in rows], dtype=float)
        axes[row_idx, 0].set_title(f"{title} ratio")
        _plot_lines_with_mean(axes[row_idx, 0], ratio, labels, "Ratio", colors, (0, 1.6))
        axes[row_idx, 1].set_title(f"{title} range")
        range_labels = (f"{labels[0]}w", f"{labels[1]}w")
        _plot_lines_with_mean(axes[row_idx, 1], y_values, range_labels, "Y range", colors, (0, 0.6))
    fig.suptitle("Reaching NP/P summary", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_mep_group_summary(output_path: Path, grouped: Dict[str, List[Dict[str, object]]]) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10, 11))
    specs = [
        ("MEP positive", grouped["pos"], ("NP", "P"), ("#F2A7A7", "#8C141F")),
        ("MEP negative", grouped["neg"], ("NP", "P"), ("#F2A7A7", "#8C141F")),
        ("Older controls", grouped["older_control"], ("D", "ND"), ("#9CC7F3", "#1A1A70")),
    ]
    for row_idx, (title, rows, labels, colors) in enumerate(specs):
        ratio = np.array([row["ratio"] for row in rows], dtype=float)
        y_values = np.array([[row["range_y"][0], row["range_y"][2]] for row in rows], dtype=float)
        axes[row_idx, 0].set_title(f"{title} ratio n={len(rows)}")
        _plot_lines_with_mean(axes[row_idx, 0], ratio, labels, "Ratio", colors, (0, 1.6))
        axes[row_idx, 1].set_title(f"{title} range n={len(rows)}")
        range_labels = (f"{labels[0]}w", f"{labels[1]}w")
        _plot_lines_with_mean(axes[row_idx, 1], y_values, range_labels, "Y range", colors, (0, 0.6))
    fig.suptitle("Reaching by MEP group from ExpStroke_data.csv", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _support_ratio_array(rows: List[Dict[str, object]], inside_box: bool = False) -> np.ndarray:
    with_key = "ratio_p_over_np_with_support_inside_box" if inside_box else "ratio_p_over_np_with_support"
    without_key = "ratio_p_over_np_without_support_inside_box" if inside_box else "ratio_p_over_np_without_support"
    return np.array(
        [
            [row[with_key], row[without_key]]
            for row in rows
        ],
        dtype=float,
    )


def plot_support_normalized_summary(output_path: Path, grouped: Dict[str, List[Dict[str, object]]], inside_box: bool = False) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharey=True)
    specs = [
        ("MEP positive", "pos", grouped["pos"], ("#9CC7F3", "#2F80ED")),
        ("MEP negative", "neg", grouped["neg"], ("#F2A7A7", "#D9534F")),
        ("Older controls", "older_control", grouped["older_control"], ("#BDBDBD", "#555555")),
    ]
    all_values = np.concatenate([_support_ratio_array(rows, inside_box).reshape(-1) for _, _, rows, _ in specs if rows])
    finite = all_values[np.isfinite(all_values)] if all_values.size else np.array([])
    if finite.size:
        ymax = float(np.nanmax(finite))
        ymin = float(np.nanmin(finite))
        span = ymax - ymin
        pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 0.2)
        ylim = (max(0.0, ymin - pad), ymax + pad)
    else:
        ylim = (0.0, 1.5)

    for ax, (title, group, rows, colors) in zip(axes, specs):
        values = _support_ratio_array(rows, inside_box)
        reference_side, comparison_side = side_labels_for_group(group)
        ratio_label = f"{comparison_side} / {reference_side} distance ratio"
        _plot_lines_with_mean(ax, values, ("With", "Without"), ratio_label, colors, ylim)
        ax.set_title(f"{title} {comparison_side}/{reference_side} n={len(rows)}")
        if values.size:
            first = values[:, 0]
            second = values[:, 1]
            mask = np.isfinite(first) & np.isfinite(second)
            ax.text(0.5, 0.96, _format_paired_p_value(first[mask], second[mask]), transform=ax.transAxes, ha="center", va="top", fontsize=9)
        ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0, alpha=0.8)

    suffix = " inside box" if inside_box else ""
    fig.suptitle(f"Reaching side distance ratio by support condition{suffix}", fontsize=15)
    note = "Y uses only samples inside the reconstructed box. " if inside_box else ""
    fig.text(0.5, 0.01, note + "Stroke ratio = P/NP. Older-control ratio = ND/D. With: S003/S001; Without: S004/S002. ID033 uses S005/S001 and S006/S002.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_and_plot_primary_inside_box_pnp_ratios(output_dir: Path, grouped: Dict[str, List[Dict[str, object]]]) -> None:
    group_specs = [
        ("MEP+", "pos", "#9CC7F3"),
        ("MEP-", "neg", "#F2A7A7"),
        ("OC", "older_control", "#BDBDBD"),
    ]
    conditions = [
        ("with_support", "With support", "ratio_p_over_np_with_support_inside_box"),
        ("without_support", "Without support", "ratio_p_over_np_without_support_inside_box"),
    ]

    subject_rows: List[Dict[str, object]] = []
    for group_label, group_key, _ in group_specs:
        reference_side, comparison_side = side_labels_for_group(group_key)
        for row in grouped[group_key]:
            subject_rows.append({
                "subject_id": row["subject_id"],
                "group": group_label,
                "ratio_label": f"{comparison_side}/{reference_side}",
                "with_support_pnp_ratio_inside_box": row["ratio_p_over_np_with_support_inside_box"],
                "without_support_pnp_ratio_inside_box": row["ratio_p_over_np_without_support_inside_box"],
            })

    subject_csv = output_dir / "pnp_ratio_inside_box_primary.csv"
    with subject_csv.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "subject_id",
            "group",
            "ratio_label",
            "with_support_pnp_ratio_inside_box",
            "without_support_pnp_ratio_inside_box",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(subject_rows)

    summary_rows: List[Dict[str, object]] = []
    values_by_condition: Dict[str, Dict[str, np.ndarray]] = {}
    for condition_key, condition_label, row_key in conditions:
        values_by_condition[condition_label] = {}
        for group_label, group_key, _ in group_specs:
            values = np.array([float(row[row_key]) for row in grouped[group_key]], dtype=float)
            values = values[np.isfinite(values)]
            values_by_condition[condition_label][group_label] = values
            summary_rows.append({
                "condition": condition_label,
                "group": group_label,
                "n": int(values.size),
                "mean": float(np.nanmean(values)) if values.size else "",
                "sd": float(np.nanstd(values, ddof=1)) if values.size > 1 else "",
                "sem": float(np.nanstd(values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else "",
                "median": float(np.nanmedian(values)) if values.size else "",
            })

    summary_csv = output_dir / "pnp_ratio_inside_box_primary_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["condition", "group", "n", "mean", "sd", "sem", "median"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8), sharey=True)
    rng = np.random.default_rng(20260811)
    all_values = np.concatenate([
        values
        for condition_values in values_by_condition.values()
        for values in condition_values.values()
        if values.size
    ])
    if all_values.size:
        ymin = float(np.nanmin(all_values))
        ymax = float(np.nanmax(all_values))
        span = ymax - ymin
        pad = 0.15 * span if span > 0 else max(abs(ymax) * 0.15, 0.2)
        ylim = (max(0.0, ymin - pad), ymax + pad)
    else:
        ylim = (0.0, 1.5)

    for ax, (_, condition_label, _) in zip(axes, conditions):
        data = [values_by_condition[condition_label][group_label] for group_label, _, _ in group_specs]
        colors = [color for _, _, color in group_specs]
        median_colors = ["#2F7FC1", "#C95858", "#6F6F6F"]
        box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for median in box["medians"]:
            median.set_visible(False)
        for idx, (values, color) in enumerate(zip(data, colors), start=1):
            if values.size:
                jitter = rng.normal(0, 0.045, size=values.size)
                ax.scatter(np.full(values.size, idx) + jitter, values, s=24, alpha=0.72, color=color, edgecolor="white", linewidth=0.35, zorder=3)
                median_value = float(np.nanmedian(values))
                ax.plot(
                    [idx - 0.22, idx + 0.22],
                    [median_value, median_value],
                    color=median_colors[idx - 1],
                    linewidth=2.2,
                    solid_capstyle="round",
                    zorder=4,
                )
        ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0)
        ax.set_ylim(*ylim)
        ax.set_title(condition_label, fontsize=11)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([
            f"{group_label}\nn={len(values_by_condition[condition_label][group_label])}"
            for group_label, _, _ in group_specs
        ])
        ax.set_ylabel("P/NP ratio" if ax is axes[0] else "")
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Primary reaching P/NP ratio inside box by support condition", fontsize=14)
    fig.text(0.5, 0.01, "Primary Y = max hand_z while hand_y is inside the +/-2 cm box. Colored horizontal lines show group median.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    fig.savefig(output_dir / "pnp_ratio_inside_box_primary.png", dpi=220, bbox_inches="tight")
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_dir / "pnp_ratio_inside_box_primary.svg", bbox_inches="tight")
    plt.close(fig)


def export_and_plot_primary_inside_box_fm_correlations(
    output_dir: Path,
    grouped: Dict[str, List[Dict[str, object]]],
    csv_path: Path = CSV_PATH,
) -> None:
    fm_scores = load_fm_p_scores(csv_path)
    panel_specs = [
        ("P Y with support", "p_y_with_inside_box", lambda row: float(row["range_y_inside_box"][2])),
        ("P Y without support", "p_y_without_inside_box", lambda row: float(row["range_y_inside_box"][3])),
        ("P/NP with support", "pnp_with_inside_box", lambda row: float(row["ratio_p_over_np_with_support_inside_box"])),
        ("P/NP without support", "pnp_without_inside_box", lambda row: float(row["ratio_p_over_np_without_support_inside_box"])),
    ]
    group_specs = [
        ("MEP+", "pos", "#2F80ED", "o"),
        ("MEP-", "neg", "#D9534F", "^"),
    ]

    point_rows: List[Dict[str, object]] = []
    for group_label, group_key, _, _ in group_specs:
        for row in grouped[group_key]:
            sid = str(row["subject_id"])
            if sid not in fm_scores:
                continue
            out_row: Dict[str, object] = {
                "subject_id": sid,
                "group": group_label,
                "fm_ue_paretic": fm_scores[sid],
            }
            for _, key, getter in panel_specs:
                out_row[key] = getter(row)
            point_rows.append(out_row)

    csv_out = output_dir / "fm_primary_inside_box_2x2.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["subject_id", "group", "fm_ue_paretic"] + [key for _, key, _ in panel_specs]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(point_rows)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.4), squeeze=False)
    axes_arr = axes.reshape(-1)
    for ax, (title, key, _) in zip(axes_arr, panel_specs):
        all_x: List[float] = []
        all_y: List[float] = []
        for group_label, _, color, marker in group_specs:
            xs: List[float] = []
            ys: List[float] = []
            for row in point_rows:
                if row["group"] != group_label:
                    continue
                x_value = float(row["fm_ue_paretic"])
                y_value = float(row[key])
                if np.isfinite(x_value) and np.isfinite(y_value):
                    xs.append(x_value)
                    ys.append(y_value)
            ax.scatter(xs, ys, marker=marker, s=58, color=color, alpha=0.82, edgecolor="black", linewidth=0.45, label=f"{group_label} n={len(xs)}")
            all_x.extend(xs)
            all_y.extend(ys)

        _plot_linear_fit(ax, all_x, all_y, "#333333", linestyle="--", linewidth=1.2)
        x_arr = np.array(all_x, dtype=float)
        y_arr = np.array(all_y, dtype=float)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("FM-UE paretic side")
        ax.set_ylabel("Inside-box Y" if "Y" in title else "Inside-box P/NP ratio")
        ax.grid(True, alpha=0.28)
        ax.text(0.04, 0.96, _format_corr(x_arr, y_arr), transform=ax.transAxes, va="top", fontsize=9)
        if x_arr.size:
            ax.set_xlim(max(0, float(np.nanmin(x_arr)) - 4), float(np.nanmax(x_arr)) + 5)
        finite_y = y_arr[np.isfinite(y_arr)]
        if finite_y.size:
            ymin = float(np.nanmin(finite_y))
            ymax = float(np.nanmax(finite_y))
            span = ymax - ymin
            pad = 0.14 * span if span > 0 else max(abs(ymax) * 0.14, 0.1)
            ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
        ax.legend(frameon=False, fontsize=8, loc="best")

    fig.suptitle("FM-UE correlation with primary reaching inside-box metrics", fontsize=15)
    fig.text(0.5, 0.012, "Primary Y = max hand_z while hand_y is inside the +/-2 cm box. Lines show combined linear fit; text shows Spearman correlation.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(output_dir / "fm_primary_inside_box_2x2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _support_y_range_arrays(rows: List[Dict[str, object]], y_key: str = "range_y") -> Tuple[np.ndarray, np.ndarray]:
    np_values = np.array(
        [[row[y_key][0], row[y_key][1]] for row in rows],
        dtype=float,
    )
    p_values = np.array(
        [[row[y_key][2], row[y_key][3]] for row in rows],
        dtype=float,
    )
    return np_values, p_values


def plot_support_y_range_summary(output_path: Path, grouped: Dict[str, List[Dict[str, object]]], y_key: str = "range_y") -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10, 11), sharey=True)
    specs = [
        ("MEP positive", "pos", grouped["pos"], ("#9CC7F3", "#2F80ED")),
        ("MEP negative", "neg", grouped["neg"], ("#F2A7A7", "#D9534F")),
        ("Older controls", "older_control", grouped["older_control"], ("#BDBDBD", "#555555")),
    ]
    all_values: List[float] = []
    for _, _, rows, _ in specs:
        np_values, p_values = _support_y_range_arrays(rows, y_key)
        all_values.extend(np_values.reshape(-1).tolist())
        all_values.extend(p_values.reshape(-1).tolist())
    finite = np.array(all_values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size:
        ymax = float(np.nanmax(finite))
        ymin = float(np.nanmin(finite))
        span = ymax - ymin
        pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 0.05)
        ylim = (max(0.0, ymin - pad), ymax + pad)
    else:
        ylim = (0.0, 0.6)

    for row_idx, (title, group, rows, colors) in enumerate(specs):
        np_values, p_values = _support_y_range_arrays(rows, y_key)
        reference_side, comparison_side = side_labels_for_group(group)
        for col_idx, (side_label, values) in enumerate(((reference_side, np_values), (comparison_side, p_values))):
            ax = axes[row_idx, col_idx]
            _plot_lines_with_mean(ax, values, ("With", "Without"), "Y range", colors, ylim)
            ax.set_title(f"{title} {side_label} n={len(rows)}")
            if values.size:
                first = values[:, 0]
                second = values[:, 1]
                mask = np.isfinite(first) & np.isfinite(second)
                ax.text(0.5, 0.96, _format_paired_p_value(first[mask], second[mask]), transform=ax.transAxes, ha="center", va="top", fontsize=9)

    inside_box = y_key == "range_y_inside_box"
    suffix = " inside box" if inside_box else ""
    fig.suptitle(f"Reaching Y range by support condition{suffix}", fontsize=15)
    note = "Y uses only samples inside the reconstructed box. " if inside_box else ""
    fig.text(0.5, 0.01, note + "Stroke labels: NP/P. Older-control labels: D/ND. With: S001/S003. Without: S002/S004. ID033 uses S005/S006 for P.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fm_p_vs_support_ratios(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
    csv_path: Path = CSV_PATH,
    ratio_key: str = "ratio",
) -> None:
    fm_scores = load_fm_p_scores(csv_path)
    metric_specs = [
        ("P without / P with", (ratio_key, 1)),
    ]
    fig, ax = plt.subplots(1, 1, figsize=(6.7, 4.8))
    axes = [ax]
    colors = {"pos": "#2F80ED", "neg": "#D9534F"}
    markers = {"pos": "o", "neg": "^"}
    labels = {"pos": "MEP+", "neg": "MEP-"}
    all_y: List[float] = []

    for ax, (title, metric_spec) in zip(axes, metric_specs):
        all_x_panel: List[float] = []
        all_y_panel: List[float] = []
        for group in ("pos", "neg"):
            xs: List[float] = []
            ys: List[float] = []
            for row in grouped[group]:
                sid = str(row["subject_id"])
                if sid not in fm_scores:
                    continue
                y_value = float(row[metric_spec[0]][metric_spec[1]])
                if not np.isfinite(y_value):
                    continue
                xs.append(fm_scores[sid])
                ys.append(y_value)
            ax.scatter(xs, ys, marker=markers[group], s=58, color=colors[group], alpha=0.82, edgecolor="black", linewidth=0.45, label=f"{labels[group]} n={len(xs)}")
            all_x_panel.extend(xs)
            all_y_panel.extend(ys)
            all_y.extend(ys)
        _plot_linear_fit(ax, all_x_panel, all_y_panel, "#333333", linestyle="--", linewidth=1.2)
        x_arr = np.array(all_x_panel, dtype=float)
        y_arr = np.array(all_y_panel, dtype=float)
        ax.set_title(title)
        ax.set_xlabel("FM-UE paretic side")
        ax.set_ylabel("Without / with distance ratio")
        ax.grid(True, alpha=0.28)
        ax.text(0.04, 0.96, _format_corr(x_arr, y_arr), transform=ax.transAxes, va="top", fontsize=9)
        if x_arr.size:
            ax.set_xlim(max(0, float(np.nanmin(x_arr)) - 4), float(np.nanmax(x_arr)) + 5)
        ax.legend(frameon=False, fontsize=8, loc="best")

    y_arr = np.array(all_y, dtype=float)
    y_arr = y_arr[np.isfinite(y_arr)]
    if y_arr.size:
        ymin = float(np.nanmin(y_arr))
        ymax = float(np.nanmax(y_arr))
        span = ymax - ymin
        pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 0.2)
        for ax in axes:
            ax.set_ylim(max(0.0, ymin - pad), ymax + pad)

    suffix = " inside box" if ratio_key == "ratio_inside_box" else ""
    fig.suptitle(f"FM-UE paretic-side score vs reaching without/with ratio{suffix}", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_expstroke_group_differences(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
    csv_path: Path = CSV_PATH,
    y_key: str = "range_y",
    ratio_key: str = "ratio",
) -> None:
    inside_box = y_key == "range_y_inside_box"
    columns = load_reaching_metric_group_columns(
        grouped,
        y_key=y_key,
        ratio_key=ratio_key,
        label_suffix=" inside box" if inside_box else "",
    )
    if not columns:
        raise ValueError("No reaching metric columns found")

    ncols = 4
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    axes_arr = np.asarray(axes).reshape(-1)
    rng = np.random.default_rng(34567)
    pos_color = "#9CC7F3"
    neg_color = "#F2A7A7"

    for ax, (label, pos_vals, neg_vals) in zip(axes_arr, columns):
        data = [pos_vals, neg_vals]
        box = ax.boxplot(data, positions=[1, 2], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], [pos_color, neg_color]):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for idx, vals in enumerate(data, start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=22, alpha=0.8, color="#2E4057", linewidths=0)
            ax.errorbar(idx, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="o", color="black", ecolor="black", capsize=4, markersize=4, linewidth=1.1)

        all_vals = np.concatenate(data)
        ymin = float(np.nanmin(all_vals))
        ymax = float(np.nanmax(all_vals))
        span = ymax - ymin
        pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 1.0)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_title(label, fontsize=9)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"MEP+ n={len(pos_vals)}", f"MEP- n={len(neg_vals)}"], fontsize=8)
        ax.text(0.5, 0.96, _format_group_p_value(pos_vals, neg_vals), transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)

    for ax in axes_arr[len(columns):]:
        ax.axis("off")

    suffix = " inside box" if inside_box else ""
    fig.suptitle(f"Reaching support metrics by MEP group{suffix}", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_reaching_side_group_stats(output_path: Path, columns: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "condition",
            "oc_side",
            "mep_pos_n",
            "mep_pos_mean",
            "mep_pos_sd",
            "mep_neg_n",
            "mep_neg_mean",
            "mep_neg_sd",
            "oc_n",
            "oc_mean",
            "oc_sd",
            "kruskal_wallis_p",
            "stars",
        ])
        for condition_label, oc_side, pos_vals, neg_vals, oc_vals in columns:
            p_value = _kruskal_p_value(pos_vals, neg_vals, oc_vals)
            writer.writerow([
                condition_label,
                oc_side,
                int(pos_vals.size),
                float(np.nanmean(pos_vals)),
                float(np.nanstd(pos_vals)),
                int(neg_vals.size),
                float(np.nanmean(neg_vals)),
                float(np.nanstd(neg_vals)),
                int(oc_vals.size),
                float(np.nanmean(oc_vals)),
                float(np.nanstd(oc_vals)),
                p_value if np.isfinite(p_value) else "",
                _p_stars(p_value),
            ])


def export_reaching_side_group_posthoc(output_path: Path, columns: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["condition", "oc_side", "test", "comparison", "z", "raw_p", "holm_p", "stars"])
        for condition_label, oc_side, pos_vals, neg_vals, oc_vals in columns:
            rows = _dunn_holm_posthoc_rows(["MEP+", "MEP-", "OC"], [pos_vals, neg_vals, oc_vals])
            for row in rows:
                writer.writerow([
                    condition_label,
                    oc_side,
                    "Dunn post-hoc with Holm correction",
                    row["comparison"],
                    row["z"],
                    row["raw_p"],
                    row["holm_p"],
                    row["stars"],
                ])


def plot_expstroke_side_group_differences(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
    side: str,
    y_key: str = "range_y",
) -> None:
    side = side.upper()
    columns = load_reaching_side_group_columns(grouped, side, y_key=y_key)
    if not columns:
        raise ValueError(f"No reaching {side} group columns found")
    export_reaching_side_group_stats(output_path.with_suffix(".csv"), columns)
    export_reaching_side_group_posthoc(output_path.with_name(f"{output_path.stem}_posthoc.csv"), columns)

    ncols = min(3, len(columns))
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.8 * nrows), squeeze=False)
    axes_arr = axes.reshape(-1)
    rng = np.random.default_rng(45678)
    colors = ["#9CC7F3", "#F2A7A7", "#BDBDBD"]

    all_arrays = [arr for _, _, pos_vals, neg_vals, oc_vals in columns for arr in (pos_vals, neg_vals, oc_vals)]
    all_vals = np.concatenate(all_arrays)
    ymin = float(np.nanmin(all_vals))
    ymax = float(np.nanmax(all_vals))
    span = ymax - ymin
    pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 1.0)
    base_ylim = (max(0.0, ymin - pad), ymax + pad)
    ylim = base_ylim

    for ax, (condition_label, oc_side, pos_vals, neg_vals, oc_vals) in zip(axes_arr, columns):
        data = [pos_vals, neg_vals, oc_vals]
        box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for idx, vals in enumerate(data, start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=18, alpha=0.45, color="#2E4057", linewidths=0)
            ax.errorbar(idx, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="D", color="black", ecolor="black", capsize=5, markersize=7, linewidth=1.4, markerfacecolor="white", markeredgewidth=1.4)
        ax.set_ylim(*ylim)
        ax.set_title(condition_label, fontsize=10, pad=50)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"MEP+ n={len(pos_vals)}", f"MEP- n={len(neg_vals)}", f"OC mean\nn={len(oc_vals)}"], fontsize=8)
        ax.set_ylabel("Y range")
        _add_stats_above_axis(
            ax,
            f"Kruskal-Wallis {_format_kruskal_p_value(pos_vals, neg_vals, oc_vals)}",
            _format_posthoc_summary(["MEP+", "MEP-", "OC"], data),
            fontsize=6.7,
        )
        ax.grid(True, axis="y", alpha=0.25)

    for ax in axes_arr[len(columns):]:
        ax.axis("off")

    inside_box = y_key == "range_y_inside_box"
    suffix = " inside box" if inside_box else ""
    fig.suptitle(f"Reaching {side} metrics by MEP group and OC{suffix}", fontsize=15)
    prefix = "Y uses only samples inside the reconstructed box. " if inside_box else ""
    note = prefix + "Stats: Kruskal-Wallis non-parametric one-way ANOVA across MEP+, MEP-, and OC. OC values are subject-level mean(D,ND). Stars: * p<0.05, ** p<0.01, *** p<0.001."
    fig.text(0.5, 0.01, note, ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0.08, 1, 0.88], h_pad=4.8, w_pad=1.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_expstroke_side_original_vs_inside_box_2x2(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
    side: str,
) -> None:
    side = side.upper()
    original_columns = load_reaching_side_group_columns(grouped, side, y_key="range_y")
    inside_columns = load_reaching_side_group_columns(grouped, side, y_key="range_y_inside_box")
    if not original_columns or not inside_columns:
        raise ValueError(f"No reaching {side} original/inside-box columns found")

    column_lookup = {
        ("Original Y", condition): (condition, pos_vals, neg_vals, oc_vals)
        for condition, _, pos_vals, neg_vals, oc_vals in original_columns
    }
    column_lookup.update({
        ("Inside-box Y", condition): (condition, pos_vals, neg_vals, oc_vals)
        for condition, _, pos_vals, neg_vals, oc_vals in inside_columns
    })

    panel_order = [
        ("Original Y", "With support"),
        ("Original Y", "Without support"),
        ("Inside-box Y", "With support"),
        ("Inside-box Y", "Without support"),
    ]
    all_arrays = [
        arr
        for row_label, condition in panel_order
        for arr in column_lookup[(row_label, condition)][1:]
    ]
    all_vals = np.concatenate(all_arrays)
    ymin = float(np.nanmin(all_vals))
    ymax = float(np.nanmax(all_vals))
    span = ymax - ymin
    pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 1.0)
    base_ylim = (max(0.0, ymin - pad), ymax + pad)
    ylim = base_ylim

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.2), squeeze=False)
    rng = np.random.default_rng(20260810)
    colors = ["#9CC7F3", "#F2A7A7", "#BDBDBD"]
    for ax, (row_label, condition) in zip(axes.reshape(-1), panel_order):
        _, pos_vals, neg_vals, oc_vals = column_lookup[(row_label, condition)]
        data = [pos_vals, neg_vals, oc_vals]
        box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for idx, vals in enumerate(data, start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=22, alpha=0.58, color="#2E4057", linewidths=0)
            ax.errorbar(idx, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="D", color="black", ecolor="black", capsize=5, markersize=7, linewidth=1.4, markerfacecolor="white", markeredgewidth=1.4)
        ax.set_ylim(*ylim)
        ax.set_title(f"{row_label}: {condition}", fontsize=11, pad=50)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"MEP+\nn={len(pos_vals)}", f"MEP-\nn={len(neg_vals)}", f"OC mean\nn={len(oc_vals)}"], fontsize=8)
        ax.set_ylabel("Y range")
        _add_stats_above_axis(
            ax,
            f"Kruskal-Wallis {_format_kruskal_p_value(pos_vals, neg_vals, oc_vals)}",
            _format_posthoc_summary(["MEP+", "MEP-", "OC"], data),
            fontsize=6.8,
        )
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(f"Reaching {side}: original Y vs inside-box Y", fontsize=15)
    fig.text(0.5, 0.012, "Rows compare original and inside-box Y. Columns compare with-support and without-support conditions.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 0.90], h_pad=4.8, w_pad=1.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_expstroke_p_inside_box_y_only(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
) -> None:
    """Plot P-side inside-box Y with and without support using median-only boxplots."""
    inside_columns = load_reaching_side_group_columns(grouped, "P", y_key="range_y_inside_box")
    if not inside_columns:
        raise ValueError("No reaching P inside-box columns found")

    column_lookup = {
        condition: (pos_vals, neg_vals, oc_vals)
        for condition, _, pos_vals, neg_vals, oc_vals in inside_columns
    }
    panel_order = ["With support", "Without support"]
    all_vals = np.concatenate([arr for condition in panel_order for arr in column_lookup[condition]])
    ymin = float(np.nanmin(all_vals))
    ymax = float(np.nanmax(all_vals))
    span = ymax - ymin
    pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 1.0)
    ylim = (max(0.0, ymin - pad), ymax + pad)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.8), sharey=True)
    rng = np.random.default_rng(20260901)
    colors = ["#9CC7F3", "#F2A7A7", "#BDBDBD"]
    median_colors = ["#2F7FC1", "#C95858", "#6F6F6F"]
    group_labels = ["MEP+", "MEP-", "OC"]

    for ax, condition in zip(axes, panel_order):
        data = list(column_lookup[condition])
        box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for median in box["medians"]:
            median.set_visible(False)
        for idx, vals in enumerate(data, start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=22, alpha=0.58, color="#2E4057", linewidths=0, zorder=3)
            median_value = float(np.nanmedian(vals))
            ax.plot(
                [idx - 0.22, idx + 0.22],
                [median_value, median_value],
                color=median_colors[idx - 1],
                linewidth=2.2,
                solid_capstyle="round",
                zorder=4,
            )
        ax.set_ylim(*ylim)
        ax.set_title(f"Inside-box Y: {condition}", fontsize=11)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"{label}\nn={len(vals)}" for label, vals in zip(group_labels, data)], fontsize=8)
        ax.set_ylabel("Y distance" if ax is axes[0] else "")
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Reaching P-side inside-box Y by MEP group and OC", fontsize=14)
    fig.text(0.5, 0.01, "Inside-box Y = max hand_z while hand_y is inside the +/-2 cm box. Colored horizontal lines show group median.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_reaching_inside_box_y_and_pnp_2x2(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
) -> None:
    """Combine P-side inside-box Y and inside-box P/NP ratio on one 2x2 page."""
    group_specs = [
        ("MEP+", "pos", "#9CC7F3", "#2F7FC1"),
        ("MEP-", "neg", "#F2A7A7", "#C95858"),
        ("OC", "older_control", "#BDBDBD", "#6F6F6F"),
    ]
    group_labels = [label for label, _, _, _ in group_specs]
    fill_colors = [color for _, _, color, _ in group_specs]
    median_colors = [color for _, _, _, color in group_specs]
    pnp_group_specs = group_specs[:2]
    pnp_group_labels = [label for label, _, _, _ in pnp_group_specs]
    pnp_fill_colors = [color for _, _, color, _ in pnp_group_specs]
    pnp_median_colors = [color for _, _, _, color in pnp_group_specs]
    rng = np.random.default_rng(20260902)

    y_columns = load_reaching_side_group_columns(grouped, "P", y_key="range_y_inside_box")
    y_lookup = {
        condition: (pos_vals, neg_vals, oc_vals)
        for condition, _, pos_vals, neg_vals, oc_vals in y_columns
    }
    ratio_lookup = {
        "With support": tuple(
            np.array(
                [float(row["ratio_p_over_np_with_support_inside_box"]) for row in grouped[group_key]],
                dtype=float,
            )
            for _, group_key, _, _ in pnp_group_specs
        ),
        "Without support": tuple(
            np.array(
                [float(row["ratio_p_over_np_without_support_inside_box"]) for row in grouped[group_key]],
                dtype=float,
            )
            for _, group_key, _, _ in pnp_group_specs
        ),
    }
    ratio_lookup = {
        condition: tuple(values[np.isfinite(values)] for values in arrays)
        for condition, arrays in ratio_lookup.items()
    }

    def ylim_for(groups: Sequence[Sequence[np.ndarray]]) -> Tuple[float, float]:
        all_vals = np.concatenate([arr for data in groups for arr in data if len(arr)])
        ymin = float(np.nanmin(all_vals))
        ymax = float(np.nanmax(all_vals))
        span = ymax - ymin
        pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 0.1)
        return max(0.0, ymin - pad), ymax + pad

    y_ylim = ylim_for([y_lookup["With support"], y_lookup["Without support"]])
    ratio_ylim = ylim_for([ratio_lookup["With support"], ratio_lookup["Without support"]])

    fig = plt.figure(figsize=(8.5, 11))
    axes = [
        fig.add_axes((0.105, 0.690, 0.34, 0.197)),
        fig.add_axes((0.565, 0.690, 0.34, 0.197)),
        fig.add_axes((0.105, 0.420, 0.34, 0.197)),
        fig.add_axes((0.565, 0.420, 0.34, 0.197)),
    ]
    panels = [
        (axes[0], "Inside-box Y: With support", y_lookup["With support"], y_ylim, "Y distance", False, group_labels, fill_colors, median_colors),
        (axes[1], "Inside-box Y: Without support", y_lookup["Without support"], y_ylim, "", False, group_labels, fill_colors, median_colors),
        (axes[2], "P/NP ratio: With support", ratio_lookup["With support"], ratio_ylim, "P/NP ratio", True, pnp_group_labels, pnp_fill_colors, pnp_median_colors),
        (axes[3], "P/NP ratio: Without support", ratio_lookup["Without support"], ratio_ylim, "", True, pnp_group_labels, pnp_fill_colors, pnp_median_colors),
    ]

    for ax, title, data_tuple, ylim, ylabel, draw_reference, panel_group_labels, panel_fill_colors, panel_median_colors in panels:
        data = list(data_tuple)
        positions = list(range(1, len(data) + 1))
        box = ax.boxplot(data, positions=positions, widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], panel_fill_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for median in box["medians"]:
            median.set_visible(False)
        for idx, vals in enumerate(data, start=1):
            if len(vals) == 0:
                continue
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=22, alpha=0.58, color="#2E4057", linewidths=0, zorder=3)
            median_value = float(np.nanmedian(vals))
            ax.plot(
                [idx - 0.22, idx + 0.22],
                [median_value, median_value],
                color=panel_median_colors[idx - 1],
                linewidth=2.2,
                solid_capstyle="round",
                zorder=4,
            )
        if draw_reference:
            ax.axhline(1.0, color="#333333", linestyle=":", linewidth=1.0)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(positions)
        ax.set_xticklabels([f"{label}\nn={len(vals)}" for label, vals in zip(panel_group_labels, data)], fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Reaching inside-box Y and P/NP ratio by MEP group and OC", fontsize=15)
    fig.text(
        0.5,
        0.315,
        "Inside-box Y = max hand_z while hand_y is inside the +/-2 cm box. Colored horizontal lines show group median.",
        ha="center",
        fontsize=9,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def plot_reaching_inside_box_y_and_pnp_2x2_stats(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
) -> None:
    """Save the statistics for the combined reaching 2x2 figure as a separate table."""
    y_columns = load_reaching_side_group_columns(grouped, "P", y_key="range_y_inside_box")
    y_lookup = {
        condition: (pos_vals, neg_vals, oc_vals)
        for condition, _, pos_vals, neg_vals, oc_vals in y_columns
    }
    ratio_lookup = {
        "With support": tuple(
            np.array([float(row["ratio_p_over_np_with_support_inside_box"]) for row in grouped[group_key]], dtype=float)
            for group_key in ("pos", "neg")
        ),
        "Without support": tuple(
            np.array([float(row["ratio_p_over_np_without_support_inside_box"]) for row in grouped[group_key]], dtype=float)
            for group_key in ("pos", "neg")
        ),
    }
    ratio_lookup = {
        condition: tuple(values[np.isfinite(values)] for values in arrays)
        for condition, arrays in ratio_lookup.items()
    }

    rows: List[Dict[str, str]] = []
    for condition in ("With support", "Without support"):
        data = list(y_lookup[condition])
        posthoc = {
            str(row["comparison"]): f"{float(row['holm_p']):.3g}{row.get('stars', '')}" if np.isfinite(float(row["holm_p"])) else "n/a"
            for row in _dunn_holm_posthoc_rows(["MEP+", "MEP-", "OC"], data)
        }
        rows.append({
            "Panel": f"Inside-box Y: {condition}",
            "Overall test": f"Kruskal-Wallis {_format_kruskal_p_value(*data)}",
            "MEP+ vs MEP-": posthoc.get("MEP+ vs MEP-", "n/a"),
            "MEP+ vs OC": posthoc.get("MEP+ vs OC", "n/a"),
            "MEP- vs OC": posthoc.get("MEP- vs OC", "n/a"),
        })

    for condition in ("With support", "Without support"):
        pos_vals, neg_vals = ratio_lookup[condition]
        rows.append({
            "Panel": f"P/NP ratio: {condition}",
            "Overall test": f"Mann-Whitney {_format_group_p_value(pos_vals, neg_vals)}",
            "MEP+ vs MEP-": _format_group_p_value(pos_vals, neg_vals).replace("p=", ""),
            "MEP+ vs OC": "not plotted",
            "MEP- vs OC": "not plotted",
        })

    csv_path = output_path.with_suffix(".csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["Panel", "Overall test", "MEP+ vs MEP-", "MEP+ vs OC", "MEP- vs OC"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    fig = plt.figure(figsize=(8.5, 4.3))
    fig.suptitle("Reaching inside-box Y and P/NP statistics", fontsize=15, y=0.92)
    ax = fig.add_axes((0.04, 0.20, 0.92, 0.60))
    ax.axis("off")
    table_data = [[row[field] for field in ["Panel", "Overall test", "MEP+ vs MEP-", "MEP+ vs OC", "MEP- vs OC"]] for row in rows]
    table = ax.table(
        cellText=table_data,
        colLabels=["Panel", "Overall test", "MEP+ vs MEP-", "MEP+ vs OC", "MEP- vs OC"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.26, 0.25, 0.16, 0.16, 0.16],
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
    fig.text(
        0.5,
        0.07,
        "Inside-box Y rows use Kruskal-Wallis with Dunn-Holm pairwise p-values. P/NP rows compare only MEP+ vs MEP-.",
        ha="center",
        fontsize=8.5,
    )
    fig.savefig(output_path, dpi=220)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def export_and_plot_inside_box_difference_summary(output_dir: Path, grouped: Dict[str, List[Dict[str, object]]]) -> None:
    conditions = [
        ("NP with support", 0),
        ("NP without support", 1),
        ("P with support", 2),
        ("P without support", 3),
    ]
    group_specs = [
        ("MEP+", "pos", "#9CC7F3"),
        ("MEP-", "neg", "#F2A7A7"),
        ("OC", "older_control", "#BDBDBD"),
    ]
    rows: List[Dict[str, object]] = []
    plot_values: Dict[Tuple[str, str], np.ndarray] = {}
    for group_label, group_key, _ in group_specs:
        for condition_label, idx in conditions:
            values: List[float] = []
            for row in grouped[group_key]:
                original = float(row["range_y"][idx])
                inside_box = float(row["range_y_inside_box"][idx])
                if np.isfinite(original) and np.isfinite(inside_box):
                    values.append(original - inside_box)
            arr = np.array(values, dtype=float)
            plot_values[(group_label, condition_label)] = arr
            rows.append({
                "group": group_label,
                "condition": condition_label,
                "n": int(arr.size),
                "n_changed": int(np.sum(np.abs(arr) > 1e-9)),
                "mean_difference_original_minus_inside_box": float(np.nanmean(arr)) if arr.size else "",
                "sd": float(np.nanstd(arr, ddof=1)) if arr.size > 1 else "",
                "sem": float(np.nanstd(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else "",
                "median_difference": float(np.nanmedian(arr)) if arr.size else "",
                "max_difference": float(np.nanmax(arr)) if arr.size else "",
            })

    csv_path = output_dir / "inside_box_original_difference_by_group_condition.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(1, 1, figsize=(12.5, 5.8))
    rng = np.random.default_rng(20260810)
    x_centers = np.arange(len(conditions), dtype=float) * 1.55 + 1.0
    offsets = [-0.34, 0.0, 0.34]
    all_vals: List[float] = []
    for group_idx, (group_label, _, color) in enumerate(group_specs):
        means: List[float] = []
        sems: List[float] = []
        xs: List[float] = []
        for condition_label, _ in conditions:
            arr = plot_values[(group_label, condition_label)]
            x = x_centers[len(xs)] + offsets[group_idx]
            xs.append(x)
            finite = arr[np.isfinite(arr)]
            all_vals.extend(finite.tolist())
            means.append(float(np.nanmean(finite)) if finite.size else float("nan"))
            sems.append(float(np.nanstd(finite, ddof=1) / np.sqrt(finite.size)) if finite.size > 1 else 0.0)
            if finite.size:
                jitter = rng.normal(0, 0.035, size=finite.size)
                ax.scatter(np.full(finite.size, x) + jitter, finite, s=22, color=color, alpha=0.7, edgecolor="white", linewidth=0.35, zorder=3)
        ax.bar(xs, means, width=0.28, color=color, alpha=0.45, edgecolor="black", linewidth=0.8, label=group_label, zorder=2)
        ax.errorbar(xs, means, yerr=sems, fmt="none", color="black", ecolor="black", capsize=4, linewidth=1.0, zorder=4)

    finite_all = np.array(all_vals, dtype=float)
    finite_all = finite_all[np.isfinite(finite_all)]
    ymax = float(np.nanmax(finite_all)) if finite_all.size else 0.01
    ymin = float(np.nanmin(finite_all)) if finite_all.size else 0.0
    span = ymax - ymin
    pad = 0.16 * span if span > 0 else 0.01
    ax.axhline(0, color="black", linewidth=0.9, linestyle=":")
    ax.set_ylim(min(0.0, ymin - pad), ymax + pad)
    ax.set_xticks(x_centers)
    ax.set_xticklabels([label.replace(" support", "\nsupport") for label, _ in conditions], fontsize=9)
    ax.set_ylabel("Original Y - inside-box Y")
    ax.set_title("Y distance outside reconstructed box by group and condition", fontsize=14)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)
    fig.text(0.5, 0.01, "Each dot is one participant. Bars show mean difference; error bars show SEM.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    fig.savefig(output_dir / "inside_box_original_difference_by_group_condition.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def export_reaching_ratio_group_stats(output_path: Path, columns: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "condition",
            "stroke_ratio",
            "oc_ratio",
            "mep_pos_n",
            "mep_pos_mean",
            "mep_pos_sd",
            "mep_neg_n",
            "mep_neg_mean",
            "mep_neg_sd",
            "oc_n",
            "oc_mean",
            "oc_sd",
            "kruskal_wallis_p",
            "stars",
        ])
        for condition_label, pos_vals, neg_vals, oc_vals in columns:
            p_value = _kruskal_p_value(pos_vals, neg_vals, oc_vals)
            writer.writerow([
                condition_label,
                "without/with within side",
                "mean(D,ND) without / mean(D,ND) with",
                int(pos_vals.size),
                float(np.nanmean(pos_vals)),
                float(np.nanstd(pos_vals)),
                int(neg_vals.size),
                float(np.nanmean(neg_vals)),
                float(np.nanstd(neg_vals)),
                int(oc_vals.size),
                float(np.nanmean(oc_vals)),
                float(np.nanstd(oc_vals)),
                p_value if np.isfinite(p_value) else "",
                _p_stars(p_value),
            ])


def export_reaching_ratio_group_posthoc(output_path: Path, columns: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["condition", "stroke_ratio", "oc_ratio", "test", "comparison", "z", "raw_p", "holm_p", "stars"])
        for condition_label, pos_vals, neg_vals, oc_vals in columns:
            rows = _dunn_holm_posthoc_rows(["MEP+", "MEP-", "OC"], [pos_vals, neg_vals, oc_vals])
            for row in rows:
                writer.writerow([
                    condition_label,
                    "without/with within side",
                    "mean(D,ND) without / mean(D,ND) with",
                    "Dunn post-hoc with Holm correction",
                    row["comparison"],
                    row["z"],
                    row["raw_p"],
                    row["holm_p"],
                    row["stars"],
                ])


def plot_expstroke_ratio_group_differences(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
    y_key: str = "range_y",
    ratio_key: str = "ratio",
) -> None:
    columns = load_reaching_ratio_group_columns(grouped, y_key=y_key, ratio_key=ratio_key)
    if not columns:
        raise ValueError("No reaching ratio group columns found")
    export_reaching_ratio_group_stats(output_path.with_suffix(".csv"), columns)
    export_reaching_ratio_group_posthoc(output_path.with_name(f"{output_path.stem}_posthoc.csv"), columns)

    fig, axes = plt.subplots(1, len(columns), figsize=(4.7 * len(columns), 5.2), squeeze=False)
    axes_arr = axes.reshape(-1)
    rng = np.random.default_rng(56789)
    colors = ["#9CC7F3", "#F2A7A7", "#BDBDBD"]
    all_vals = np.concatenate([arr for _, pos_vals, neg_vals, oc_vals in columns for arr in (pos_vals, neg_vals, oc_vals)])
    ymin = float(np.nanmin(all_vals))
    ymax = float(np.nanmax(all_vals))
    span = ymax - ymin
    pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 0.2)
    base_ylim = (max(0.0, ymin - pad), ymax + pad)
    ylim = base_ylim

    for ax, (condition_label, pos_vals, neg_vals, oc_vals) in zip(axes_arr, columns):
        data = [pos_vals, neg_vals, oc_vals]
        box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for idx, vals in enumerate(data, start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=24, alpha=0.8, color="#2E4057", linewidths=0)
            ax.errorbar(idx, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="o", color="black", ecolor="black", capsize=4, markersize=4, linewidth=1.1)
        ax.set_ylim(*ylim)
        ax.set_title(condition_label, fontsize=10, pad=50)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"MEP+\nn={len(pos_vals)}", f"MEP-\nn={len(neg_vals)}", f"OC mean\nn={len(oc_vals)}"], fontsize=8)
        ax.set_ylabel("Distance ratio")
        _add_stats_above_axis(
            ax,
            f"Kruskal-Wallis {_format_kruskal_p_value(pos_vals, neg_vals, oc_vals)}",
            _format_posthoc_summary(["MEP+", "MEP-", "OC"], data),
            fontsize=6.7,
        )
        ax.grid(True, axis="y", alpha=0.25)

    inside_box = y_key == "range_y_inside_box"
    suffix = " inside box" if inside_box else ""
    fig.suptitle(f"Reaching without/with distance ratios by MEP group and OC{suffix}", fontsize=15)
    prefix = "Y uses only samples inside the reconstructed box. " if inside_box else ""
    note = prefix + "Stats: Kruskal-Wallis non-parametric one-way ANOVA across MEP+, MEP-, and OC. Stroke ratio=without/with within side; OC ratio=mean(D,ND) without / mean(D,ND) with. Stars: * p<0.05, ** p<0.01, *** p<0.001."
    fig.text(0.5, 0.01, note, ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0.10, 1, 0.86], h_pad=4.8, w_pad=1.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_expstroke_support_condition_differences(
    output_path: Path,
    grouped: Dict[str, List[Dict[str, object]]],
    y_key: str = "range_y",
) -> None:
    inside_box = y_key == "range_y_inside_box"
    pairs = load_reaching_support_pairs(grouped, y_key=y_key, label_suffix=" inside box" if inside_box else "")
    if not pairs:
        raise ValueError("No reaching support-condition metric pairs found")

    ncols = 3
    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows))
    axes_arr = np.asarray(axes).reshape(-1)
    rng = np.random.default_rng(45678)
    colors = {"pos": "#9CC7F3", "neg": "#F2A7A7", "older_control": "#BDBDBD"}
    positions = {
        ("pos", "With"): 1.0,
        ("pos", "Without"): 2.0,
        ("neg", "With"): 3.4,
        ("neg", "Without"): 4.4,
        ("older_control", "With"): 5.8,
        ("older_control", "Without"): 6.8,
    }
    xtick_groups = [
        ("pos", "MEP+"),
        ("neg", "MEP-"),
        ("older_control", "Older"),
    ]

    for ax, (label, values) in zip(axes_arr, pairs):
        all_vals: List[float] = []
        for group in ("pos", "neg", "older_control"):
            with_vals = values[group]["With"]
            without_vals = values[group]["Without"]
            for with_val, without_val in zip(with_vals, without_vals):
                ax.plot([positions[(group, "With")], positions[(group, "Without")]], [with_val, without_val], color=colors[group], alpha=0.35, linewidth=0.9)
            for condition, vals in (("With", with_vals), ("Without", without_vals)):
                xpos = positions[(group, condition)]
                jitter = rng.normal(0, 0.04, size=len(vals))
                ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=22, color="#2E4057", alpha=0.78, linewidths=0)
                ax.errorbar(xpos, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="o", color="black", ecolor="black", capsize=4, markersize=4, linewidth=1.1)
                all_vals.extend(vals.tolist())

        pos_with = values["pos"]["With"]
        pos_without = values["pos"]["Without"]
        neg_with = values["neg"]["With"]
        neg_without = values["neg"]["Without"]
        older_with = values["older_control"]["With"]
        older_without = values["older_control"]["Without"]
        text = (
            f"With group {_format_group_p_value(pos_with, neg_with)}\n"
            f"Without group {_format_group_p_value(pos_without, neg_without)}\n"
            f"MEP+ with-vs-without {_format_paired_p_value(pos_with, pos_without)}\n"
            f"MEP- with-vs-without {_format_paired_p_value(neg_with, neg_without)}\n"
            f"Older with-vs-without {_format_paired_p_value(older_with, older_without)}"
        )
        ymin = float(np.nanmin(all_vals))
        ymax = float(np.nanmax(all_vals))
        span = ymax - ymin
        pad = 0.16 * span if span > 0 else max(abs(ymax) * 0.16, 1.0)
        ax.set_ylim(max(0.0, ymin - pad), ymax + pad)
        ax.set_title(label, fontsize=9)
        xticks = [positions[(group, condition)] for group, _ in xtick_groups for condition in ("With", "Without")]
        xticklabels = [
            f"{group_label} {condition}\nn={len(values[group][condition])}"
            for group, group_label in xtick_groups
            for condition in ("With", "Without")
        ]
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=7)
        ax.text(0.5, 0.98, text, transform=ax.transAxes, ha="center", va="top", fontsize=6.4)
        ax.axvline(2.7, color="#888888", linewidth=0.8, alpha=0.35)
        ax.axvline(5.1, color="#888888", linewidth=0.8, alpha=0.35)
        ax.grid(True, axis="y", alpha=0.25)

    for ax in axes_arr[len(pairs):]:
        ax.axis("off")

    suffix = " inside box" if inside_box else ""
    fig.suptitle(f"Reaching with/without support metrics by group{suffix}", fontsize=15)
    prefix = "Y uses only samples inside the reconstructed box. " if inside_box else ""
    fig.text(0.5, 0.01, prefix + "OC Y-range panels use one value per subject: mean(D,ND) for the matching support condition.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0.04, 1, 0.985])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def collect_between_session_rows() -> List[Dict[str, object]]:
    clinical_groups = load_clinical_groups(CSV_PATH)
    rows: List[Dict[str, object]] = []
    for sid, *sessions in BETWEEN_SESSION_MAP:
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        means = [session_range_mean(payload, session) for session in sessions]
        if not all(np.isfinite(means)):
            continue
        row = {
            "subject_id": sid,
            "mep_group": clinical_groups.get(sid) or "",
            "sessions": sessions,
            "range_mean": means,
            "p_y_with_session_1": means[2],
            "p_y_without_session_1": means[3],
            "p_y_with_session_2": means[6],
            "p_y_without_session_2": means[7],
            "ratio_p_session_1": means[3] / means[2],
            "ratio_np_session_1": means[1] / means[0],
            "ratio_p_session_2": means[7] / means[6],
            "ratio_np_session_2": means[5] / means[4],
            "p_over_np_with_session_1": means[2] / means[0],
            "p_over_np_without_session_1": means[3] / means[1],
            "p_over_np_with_session_2": means[6] / means[4],
            "p_over_np_without_session_2": means[7] / means[5],
        }
        rows.append(row)
    return rows


def export_between_session_results(output_path: Path, rows: List[Dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "subject_id", "mep_group",
            "session_1_np_a", "session_1_np_b", "session_1_p_a", "session_1_p_b",
            "session_2_np_a", "session_2_np_b", "session_2_p_a", "session_2_p_b",
            "p_y_with_session_1", "p_y_without_session_1",
            "p_y_with_session_2", "p_y_without_session_2",
            "ratio_p_session_1", "ratio_np_session_1", "ratio_p_session_2", "ratio_np_session_2",
            "p_over_np_with_session_1", "p_over_np_without_session_1",
            "p_over_np_with_session_2", "p_over_np_without_session_2",
        ])
        for row in rows:
            writer.writerow([
                row["subject_id"],
                row["mep_group"],
                *row["sessions"],
                row["p_y_with_session_1"],
                row["p_y_without_session_1"],
                row["p_y_with_session_2"],
                row["p_y_without_session_2"],
                row["ratio_p_session_1"],
                row["ratio_np_session_1"],
                row["ratio_p_session_2"],
                row["ratio_np_session_2"],
                row["p_over_np_with_session_1"],
                row["p_over_np_without_session_1"],
                row["p_over_np_with_session_2"],
                row["p_over_np_without_session_2"],
            ])


def plot_between_session_analysis(output_path: Path, rows: List[Dict[str, object]]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.2))
    axes_arr = axes.reshape(-1)
    colors = {"pos": "#2F80ED", "neg": "#D9534F", "": "#777777"}
    markers = {"pos": "o", "neg": "^", "": "s"}
    labels = {"pos": "MEP+", "neg": "MEP-", "": "Unknown"}
    panel_specs = [
        (
            axes_arr[0],
            "NP without / NP with",
            ("ratio_np_session_1",),
            ("ratio_np_session_2",),
            "Session 1 NP without/with ratio",
            "Session 2 NP without/with ratio",
            "ratio",
        ),
        (
            axes_arr[1],
            "P without / P with",
            ("ratio_p_session_1",),
            ("ratio_p_session_2",),
            "Session 1 P without/with ratio",
            "Session 2 P without/with ratio",
            "ratio",
        ),
        (
            axes_arr[2],
            "P Y distance with support",
            ("p_y_with_session_1",),
            ("p_y_with_session_2",),
            "Session 1 P with-support Y distance",
            "Session 2 P with-support Y distance",
            "distance",
        ),
        (
            axes_arr[3],
            "P Y distance without support",
            ("p_y_without_session_1",),
            ("p_y_without_session_2",),
            "Session 1 P without-support Y distance",
            "Session 2 P without-support Y distance",
            "distance",
        ),
    ]
    for ax, title, x_keys, y_keys, xlabel, ylabel, value_type in panel_specs:
        all_vals: List[float] = []
        for group in ("pos", "neg", ""):
            xs: List[float] = []
            ys: List[float] = []
            for row in rows:
                if row["mep_group"] != group:
                    continue
                xs.extend([row[key] for key in x_keys])
                ys.extend([row[key] for key in y_keys])
            if xs:
                ax.scatter(xs, ys, marker=markers[group], s=58, color=colors[group], alpha=0.84, edgecolor="black", linewidth=0.45, label=f"{labels[group]} n={len(xs)}")
                all_vals.extend(xs)
                all_vals.extend(ys)
        finite = np.array(all_vals, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            upper = max(1.2, float(np.nanmax(finite)) * 1.08)
        else:
            upper = 1.2
        if value_type == "distance" and finite.size:
            upper = max(0.1, float(np.nanmax(finite)) * 1.12)
        ax.plot([0, upper], [0, upper], "k:", linewidth=1.0)
        ax.set_xlim(0, upper)
        ax.set_ylim(0, upper)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.28)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Reaching between-session without/with ratios and P Y distance", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_original_vs_inside_box_image_pair(
    original_path: Path,
    inside_box_path: Path,
    output_path: Path,
    title: str,
) -> None:
    if not original_path.exists() or not inside_box_path.exists():
        return
    original = plt.imread(original_path)
    inside_box = plt.imread(inside_box_path)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.5))
    for ax, image, label in zip(axes, (original, inside_box), ("Original Y", "Inside-box Y")):
        ax.imshow(image)
        ax.set_title(label, fontsize=16, weight="bold")
        ax.axis("off")
    fig.suptitle(title, fontsize=18, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_original_vs_inside_box_comparisons(output_dir: Path) -> None:
    pairs = [
        ("support_y_range_summary.png", "support_y_range_summary_inside_box.png", "support_y_range_summary_original_vs_inside_box.png", "Reaching Y Range: Original vs Inside Box"),
        ("support_normalized_summary.png", "support_normalized_summary_inside_box.png", "support_normalized_summary_original_vs_inside_box.png", "Reaching P/NP Ratio: Original vs Inside Box"),
        ("fm_p_vs_support_ratios.png", "fm_p_vs_support_ratios_inside_box.png", "fm_p_vs_support_ratios_original_vs_inside_box.png", "FM-UE vs Reaching Ratio: Original vs Inside Box"),
        ("expstroke_mep_group_differences.png", "expstroke_mep_group_differences_inside_box.png", "expstroke_mep_group_differences_original_vs_inside_box.png", "MEP Group Metrics: Original vs Inside Box"),
        ("expstroke_mep_group_differences_p.png", "expstroke_mep_group_differences_p_inside_box.png", "expstroke_mep_group_differences_p_original_vs_inside_box.png", "P-Side Y Metrics: Original vs Inside Box"),
        ("expstroke_mep_group_differences_np.png", "expstroke_mep_group_differences_np_inside_box.png", "expstroke_mep_group_differences_np_original_vs_inside_box.png", "NP-Side Y Metrics: Original vs Inside Box"),
        ("expstroke_mep_group_differences_pnp_ratio.png", "expstroke_mep_group_differences_pnp_ratio_inside_box.png", "expstroke_mep_group_differences_pnp_ratio_original_vs_inside_box.png", "Without/With Ratios: Original vs Inside Box"),
        ("expstroke_support_condition_differences.png", "expstroke_support_condition_differences_inside_box.png", "expstroke_support_condition_differences_original_vs_inside_box.png", "Support-Condition Differences: Original vs Inside Box"),
    ]
    for original_name, inside_box_name, output_name, title in pairs:
        plot_original_vs_inside_box_image_pair(
            output_dir / original_name,
            output_dir / inside_box_name,
            output_dir / output_name,
            title,
        )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grouped = load_grouped_four_session_values()
    support_grouped = load_grouped_support_normalized_values()
    export_four_session_summary(OUTPUT_DIR / "four_session_summary.csv", grouped)
    export_support_normalized_summary(OUTPUT_DIR / "support_normalized_summary.csv", support_grouped)
    plot_example_trajectories(OUTPUT_DIR / "example_trajectories.png")
    plot_np_p_summary(OUTPUT_DIR / "np_p_summary.png", grouped)
    plot_mep_group_summary(OUTPUT_DIR / "mep_group_summary.png", grouped)
    plot_support_normalized_summary(OUTPUT_DIR / "support_normalized_summary.png", support_grouped)
    plot_support_y_range_summary(OUTPUT_DIR / "support_y_range_summary.png", support_grouped)
    plot_support_normalized_summary(OUTPUT_DIR / "support_normalized_summary_inside_box.png", support_grouped, inside_box=True)
    export_and_plot_primary_inside_box_pnp_ratios(OUTPUT_DIR, support_grouped)
    export_and_plot_primary_inside_box_fm_correlations(OUTPUT_DIR, support_grouped)
    plot_support_y_range_summary(OUTPUT_DIR / "support_y_range_summary_inside_box.png", support_grouped, y_key="range_y_inside_box")
    plot_reaching_distance_ratio_method_explanation(OUTPUT_DIR / "reaching_distance_ratio_method_explanation.png")
    plot_fm_p_vs_support_ratios(OUTPUT_DIR / "fm_p_vs_support_ratios.png", support_grouped)
    plot_fm_p_vs_support_ratios(OUTPUT_DIR / "fm_p_vs_support_ratios_inside_box.png", support_grouped, ratio_key="ratio_inside_box")
    plot_expstroke_group_differences(OUTPUT_DIR / "expstroke_mep_group_differences.png", support_grouped)
    plot_expstroke_group_differences(
        OUTPUT_DIR / "expstroke_mep_group_differences_inside_box.png",
        support_grouped,
        y_key="range_y_inside_box",
        ratio_key="ratio_inside_box",
    )
    plot_expstroke_side_group_differences(OUTPUT_DIR / "expstroke_mep_group_differences_p.png", support_grouped, "P")
    plot_expstroke_side_group_differences(OUTPUT_DIR / "expstroke_mep_group_differences_np.png", support_grouped, "NP")
    plot_expstroke_side_group_differences(
        OUTPUT_DIR / "expstroke_mep_group_differences_p_inside_box.png",
        support_grouped,
        "P",
        y_key="range_y_inside_box",
    )
    plot_expstroke_side_group_differences(
        OUTPUT_DIR / "expstroke_mep_group_differences_np_inside_box.png",
        support_grouped,
        "NP",
        y_key="range_y_inside_box",
    )
    plot_expstroke_side_original_vs_inside_box_2x2(
        OUTPUT_DIR / "expstroke_mep_group_differences_p_original_vs_inside_box_2x2.png",
        support_grouped,
        "P",
    )
    plot_expstroke_p_inside_box_y_only(
        OUTPUT_DIR / "expstroke_mep_group_differences_p_inside_box_y_only.png",
        support_grouped,
    )
    plot_reaching_inside_box_y_and_pnp_2x2(
        OUTPUT_DIR / "reaching_inside_box_y_and_pnp_2x2.png",
        support_grouped,
    )
    plot_reaching_inside_box_y_and_pnp_2x2_stats(
        OUTPUT_DIR / "reaching_inside_box_y_and_pnp_2x2_stats.png",
        support_grouped,
    )
    plot_expstroke_side_original_vs_inside_box_2x2(
        OUTPUT_DIR / "expstroke_mep_group_differences_np_original_vs_inside_box_2x2.png",
        support_grouped,
        "NP",
    )
    export_and_plot_inside_box_difference_summary(OUTPUT_DIR, support_grouped)
    plot_expstroke_ratio_group_differences(OUTPUT_DIR / "expstroke_mep_group_differences_pnp_ratio.png", support_grouped)
    plot_expstroke_ratio_group_differences(
        OUTPUT_DIR / "expstroke_mep_group_differences_pnp_ratio_inside_box.png",
        support_grouped,
        y_key="range_y_inside_box",
        ratio_key="ratio_inside_box",
    )
    plot_expstroke_support_condition_differences(OUTPUT_DIR / "expstroke_support_condition_differences.png", support_grouped)
    plot_expstroke_support_condition_differences(
        OUTPUT_DIR / "expstroke_support_condition_differences_inside_box.png",
        support_grouped,
        y_key="range_y_inside_box",
    )
    between_rows = collect_between_session_rows()
    export_between_session_results(OUTPUT_DIR / "between_session_analysis.csv", between_rows)
    plot_between_session_analysis(OUTPUT_DIR / "between_session_analysis.png", between_rows)
    plot_original_vs_inside_box_comparisons(OUTPUT_DIR)
    sync_dated_output()
    print(f"Saved reaching_v3 plots to {OUTPUT_DIR}")
    print(f"Copied reaching_v3 outputs to {DATED_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
