from __future__ import annotations

import csv
import pickle
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

try:
    from scipy.io import loadmat  # type: ignore
except Exception:  # pragma: no cover
    loadmat = None

try:
    from scipy.stats import chi2_contingency, fisher_exact, kruskal, mannwhitneyu, norm, rankdata, spearmanr, wilcoxon  # type: ignore
except Exception:  # pragma: no cover
    chi2_contingency = None
    fisher_exact = None
    kruskal = None
    mannwhitneyu = None
    norm = None
    rankdata = None
    spearmanr = None
    wilcoxon = None

ROOT = Path(__file__).resolve().parents[2]
PREPRO_DIR = ROOT / "Prepro"
CSV_PATH = ROOT / "ExpStroke_data.csv"
OC_CSV_PATH = ROOT / "ExpOC_data.csv"
OUTPUT_DIR = PREPRO_DIR / "plots" / "control_v4"
DATED_OUTPUT_DIR = OUTPUT_DIR / "072926"

EXAMPLE_SUBJECTS = ["ID023", "ID025", "ID024", "ID026"]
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
CONTROL_SESSION_OVERRIDES = {
    "ID033": ("S001", "S003"),
    "ID074": ("S003", "S004"),
}
CONTROL_XTICK_LABELS = ["NP", "P"]
BETWEEN_SESSION_MAP = [
    ("ID024", "S001", "S002", "S004", "S005"),
    ("ID025", "S001", "S002", "S003", "S004"),
    ("ID026", "S001", "S002", "S004", "S005"),
    ("ID027", "S001", "S002", "S003", "S004"),
    ("ID030", "S001", "S002", "S004", "S005"),
    ("ID031", "S001", "S002", "S004", "S005"),
    ("ID032", "S001", "S002", "S004", "S005"),
    ("ID034", "S001", "S002", "S004", "S005"),
    ("ID036", "S001", "S002", "S003", "S004"),
    ("ID038", "S001", "S002", "S003", "S004"),
    ("ID039", "S001", "S002", "S004", "S005"),
    ("ID041", "S001", "S002", "S003", "S004"),
    ("ID042", "S001", "S002", "S004", "S005"),
    ("ID057", "S001", "S002", "S003", "S004"),
    ("ID058", "S001", "S002", "S004", "S005"),
    ("ID064", "S001", "S002", "S003", "S004"),
    ("ID066", "S001", "S002", "S003", "S004"),
    ("ID067", "S001", "S002", "S004", "S005"),
    ("ID068", "S001", "S002", "S004", "S005"),
    ("ID069", "S001", "S002", "S004", "S005"),
    ("ID074", "S001", "S002", "S003", "S004"),
    ("ID076", "S001", "S002", "S004", "S005"),
]
ENDPOINT_TARGET_RADIUS_M = 0.02
TASK_TARGET_DISTANCE_CM = 10.0
TASK_START_TARGET_RADIUS_CM = 1.0
TASK_CURSOR_RADIUS_CM = 0.5
AMD2_RESAMPLE_POINTS = 50
AMD2_RIDGE = 1e-6
AMD2_FPCA_VARIANCE = 0.95


def normalize_subject_id(value: str) -> str:
    """Normalize subject identifiers to the ID### form used by the preprocessing outputs."""
    text = (value or "").strip()
    if not text:
        return ""
    if text.startswith("ID"):
        return text
    m = re.search(r"(\d{3})", text)
    if m:
        return f"ID{m.group(1)}"
    return text


def classify_mep_status(raw_value: Optional[str]) -> Optional[str]:
    """Classify an MEP status string as positive, negative, or unknown."""
    if raw_value is None:
        return None
    value = raw_value.strip().lower()
    if value in {"pos", "positive", "p", "1", "true", "yes"}:
        return "pos"
    if value in {"neg", "negative", "n", "0", "false", "no"}:
        return "neg"
    return None


def load_clinical_groups(csv_path: Path = CSV_PATH) -> Dict[str, Optional[str]]:
    """Load the MEP-group annotation for each subject from ExpStroke_data.csv."""
    groups: Dict[str, Optional[str]] = {}
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            normalized_row = {key.strip(): value for key, value in row.items() if key is not None}
            raw_id = normalized_row.get("ID", "")
            sid = normalize_subject_id(raw_id)
            if not sid:
                continue
            groups[sid] = classify_mep_status(normalized_row.get("MEP status", ""))
    return groups


def _filled_header(values: List[str]) -> List[str]:
    filled: List[str] = []
    current = ""
    for value in values:
        text = str(value).strip()
        if text:
            current = text
        filled.append(current)
    return filled


def _filled_subheader(values: List[str], top_values: List[str]) -> List[str]:
    filled: List[str] = []
    current = ""
    for value, top_value in zip(values, top_values):
        if str(top_value).strip():
            current = ""
        text = str(value).strip()
        if text:
            current = text
        filled.append(current)
    return filled


def _clinical_column_label(headers: List[List[str]], col: int) -> str:
    parts = []
    for row in headers:
        value = row[col].strip()
        if value and value not in parts:
            parts.append(value)
    return " - ".join(parts)


def _parse_clinical_number(value: object) -> float:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "n/a", "na"}:
        return float("nan")
    text = text.replace("+", "")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _parse_mas_ordinal(value: object) -> float:
    """Convert MAS values to an ordinal numeric scale with 1+ treated as 1."""
    text = str(value).strip().lower()
    if not text or text in {"nan", "n/a", "na"}:
        return float("nan")
    if text == "1+":
        return 1.0
    return _parse_clinical_number(text)


def _nine_hpt_rate(row: List[str], column_lookup: Dict[str, int], side: str) -> float:
    pegs_in = _parse_clinical_number(row[column_lookup[f"9-HPT - {side} - ave - pegs in"]])
    pegs_out = _parse_clinical_number(row[column_lookup[f"9-HPT - {side} - ave - pegs out"]])
    total_time = _parse_clinical_number(row[column_lookup[f"9-HPT - {side} - ave - total time (s)"]])
    if not np.isfinite(pegs_in) or not np.isfinite(pegs_out) or not np.isfinite(total_time) or total_time <= 0:
        return float("nan")
    total_pegs = min(pegs_in + pegs_out, 18.0)
    return total_pegs / total_time


def _clinical_ratio_percent(row: List[str], column_lookup: Dict[str, int], p_label: str, np_label: str) -> float:
    p_val = _parse_clinical_number(row[column_lookup[p_label]])
    np_val = _parse_clinical_number(row[column_lookup[np_label]])
    if not np.isfinite(p_val) or not np.isfinite(np_val) or np_val == 0:
        return float("nan")
    return 100.0 * p_val / np_val


def _normalize_gender(value: object) -> Optional[str]:
    text = str(value).strip().lower()
    if text in {"f", "female"}:
        return "F"
    if text in {"m", "male"}:
        return "M"
    return None


def load_gender_count_column(csv_path: Path = CSV_PATH, include_older_controls: bool = False, oc_csv_path: Path = OC_CSV_PATH) -> List[Tuple[object, ...]]:
    """Load Female/Male counts for each MEP group."""
    rows, _, _, status_col = _clinical_csv_context(csv_path)
    if not rows or status_col < 0:
        return []
    gender_col = next((i for i, name in enumerate(rows[0]) if name.strip() == "Gender"), -1)
    if gender_col < 0:
        return []

    counts = {"pos": {"F": 0, "M": 0}, "neg": {"F": 0, "M": 0}}
    for row in rows[3:]:
        group = classify_mep_status(row[status_col])
        gender = _normalize_gender(row[gender_col])
        if group in counts and gender in {"F", "M"}:
            counts[group][gender] += 1

    pos_counts = np.array([counts["pos"]["F"], counts["pos"]["M"]], dtype=float)
    neg_counts = np.array([counts["neg"]["F"], counts["neg"]["M"]], dtype=float)
    oc_counts = np.array([], dtype=float)
    oc_rows, _, _, _ = _clinical_csv_context(oc_csv_path) if include_older_controls else ([], [], {}, -1)
    if include_older_controls and oc_rows:
        oc_gender_col = next((i for i, name in enumerate(oc_rows[0]) if name.strip() == "Gender"), -1)
        if oc_gender_col >= 0:
            oc_counter = {"F": 0, "M": 0}
            for row in oc_rows[3:]:
                gender = _normalize_gender(row[oc_gender_col])
                if gender in oc_counter:
                    oc_counter[gender] += 1
            oc_counts = np.array([oc_counter["F"], oc_counter["M"]], dtype=float)
    if np.sum(pos_counts) == 0 and np.sum(neg_counts) == 0:
        return []
    column: Tuple[object, ...] = ("Gender count", pos_counts, neg_counts)
    if oc_counts.size and np.sum(oc_counts) > 0:
        column = column + (oc_counts,)
    return [column + ("gender_count",)]


def _format_gender_balance_p_value(pos_counts: np.ndarray, neg_counts: np.ndarray) -> str:
    if fisher_exact is None:
        return "Fisher's exact p=n/a"
    table = np.array([pos_counts, neg_counts], dtype=float)
    if table.shape != (2, 2) or np.any(table < 0) or np.any(np.sum(table, axis=1) == 0):
        return "Fisher's exact p=n/a"
    try:
        result = fisher_exact(table, alternative="two-sided")
    except ValueError:
        return "Fisher's exact p=n/a"
    return f"Fisher's exact p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _format_gender_balance_chi2_p_value(pos_counts: np.ndarray, neg_counts: np.ndarray, oc_counts: Optional[np.ndarray]) -> str:
    if chi2_contingency is None or oc_counts is None:
        return "3-group chi-square p=n/a"
    table = np.array([pos_counts, neg_counts, oc_counts], dtype=float)
    if table.shape != (3, 2) or np.any(table < 0) or np.any(np.sum(table, axis=1) == 0):
        return "3-group chi-square p=n/a"
    try:
        result = chi2_contingency(table, correction=False)
    except ValueError:
        return "3-group chi-square p=n/a"
    return f"3-group chi-square p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _side_ratio_values(rows: List[List[str]], column_lookup: Dict[str, int], numerator_label: str, denominator_label: str) -> np.ndarray:
    if numerator_label not in column_lookup or denominator_label not in column_lookup:
        return np.array([], dtype=float)
    num_col = column_lookup[numerator_label]
    den_col = column_lookup[denominator_label]
    values: List[float] = []
    for row in rows[3:]:
        numerator = _parse_clinical_number(row[num_col])
        denominator = _parse_clinical_number(row[den_col])
        if np.isfinite(numerator) and np.isfinite(denominator) and denominator != 0:
            values.append(100.0 * numerator / denominator)
    return np.array(values, dtype=float)


def _single_column_values(rows: List[List[str]], column_lookup: Dict[str, int], label: str) -> np.ndarray:
    if label not in column_lookup:
        return np.array([], dtype=float)
    col = column_lookup[label]
    values = [_parse_clinical_number(row[col]) for row in rows[3:]]
    return np.array([value for value in values if np.isfinite(value)], dtype=float)


def _nine_hpt_rate_values(rows: List[List[str]], column_lookup: Dict[str, int], side: str) -> np.ndarray:
    required = [
        f"9-HPT - {side} - ave - pegs in",
        f"9-HPT - {side} - ave - pegs out",
        f"9-HPT - {side} - ave - total time (s)",
    ]
    if not all(label in column_lookup for label in required):
        return np.array([], dtype=float)
    values = [_nine_hpt_rate(row, column_lookup, side) for row in rows[3:]]
    return np.array([value for value in values if np.isfinite(value)], dtype=float)


def load_oc_clinical_values(csv_path: Path = OC_CSV_PATH) -> Dict[str, np.ndarray]:
    """Load older-control clinical values matching ExpStroke MEP plot labels."""
    rows, _, column_lookup, _ = _clinical_csv_context(csv_path)
    if not rows:
        return {}
    values: Dict[str, np.ndarray] = {}

    for label in ("Age", "EHI", "MOCA"):
        arr = _single_column_values(rows, column_lookup, label)
        if arr.size:
            values[label] = arr

    ratio_specs = {
        "BBT P/NP (%)": ("BBT - ND", "BBT - D"),
        "Strength - Pinch P/NP (%)": ("Strength - Pinch (kg) - ND - Ave", "Strength - Pinch (kg) - D - Ave"),
        "Strength - Grip P/NP (%)": ("Strength - Grip (kg) - ND - Ave", "Strength - Grip (kg) - D - Ave"),
        "Shoulder Abd P/NP (%)": ("Shoulder Abd (N) - ND - Ave", "Shoulder Abd (N) - D - Ave"),
        "Elbow Flexion P/NP (%)": ("Elbow Flexion (N) - P - Ave", "Elbow Flexion (N) - NP - Ave"),
    }
    for output_label, (numerator_label, denominator_label) in ratio_specs.items():
        arr = _side_ratio_values(rows, column_lookup, numerator_label, denominator_label)
        if arr.size:
            values[output_label] = arr

    d_rate = _nine_hpt_rate_values(rows, column_lookup, "D")
    nd_rate = _nine_hpt_rate_values(rows, column_lookup, "ND")
    n = min(d_rate.size, nd_rate.size)
    if n:
        valid = (d_rate[:n] != 0) & np.isfinite(d_rate[:n]) & np.isfinite(nd_rate[:n])
        values["9-HPT P/NP peg rate (%)"] = 100.0 * nd_rate[:n][valid] / d_rate[:n][valid]

    return values


def _append_oc_clinical_values(columns: List[Tuple[object, ...]], oc_values: Dict[str, np.ndarray]) -> List[Tuple[object, ...]]:
    output: List[Tuple[object, ...]] = []
    for column in columns:
        label = str(column[0])
        oc_arr = oc_values.get(label)
        if oc_arr is not None and oc_arr.size:
            output.append(column + (oc_arr,))
        else:
            output.append(column)
    return output


def load_numeric_clinical_columns(csv_path: Path = CSV_PATH, include_older_controls: bool = False) -> List[Tuple[object, ...]]:
    """Load numeric ExpStroke columns with values in both MEP groups."""
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 4:
        return []

    max_cols = max(len(row) for row in rows)
    normalized_rows = [row + [""] * (max_cols - len(row)) for row in rows]
    top = _filled_header(normalized_rows[0])
    mid = _filled_subheader(normalized_rows[1], normalized_rows[0])
    low = normalized_rows[2]
    headers = [top, mid, low]
    column_lookup = {_clinical_column_label(headers, col): col for col in range(max_cols)}

    data_rows = normalized_rows[3:]
    status_col = next((i for i, name in enumerate(normalized_rows[0]) if name.strip() == "MEP status"), max_cols - 1)
    output: List[Tuple[object, ...]] = []
    p_np_ratio_specs = {
        "Strength - Pinch (kg) - P - Ave": ("Strength - Pinch P/NP (%)", "Strength - Pinch (kg) - NP - Ave"),
        "Strength - Grip (kg) - P - Ave": ("Strength - Grip P/NP (%)", "Strength - Grip (kg) - NP - Ave"),
        "Shoulder Abd (N) - P - Ave": ("Shoulder Abd P/NP (%)", "Shoulder Abd (N) - NP - Ave"),
        "Elbow Flexion (N) - P - Ave": ("Elbow Flexion P/NP (%)", "Elbow Flexion (N) - NP - Ave"),
    }
    p_np_ratio_skip_labels = {np_label for _, np_label in p_np_ratio_specs.values()}

    skip_names = {"ID", "Gender", "Handedness", "Paretic side", "MEP status"}
    for col in range(max_cols):
        label = _clinical_column_label(headers, col)
        if not label or any(part in skip_names for part in label.split(" - ")):
            continue
        if label in p_np_ratio_specs:
            output_label, np_label = p_np_ratio_specs[label]
            if np_label not in column_lookup:
                continue
            pos_vals = []
            neg_vals = []
            for row in data_rows:
                group = classify_mep_status(row[status_col])
                value = _clinical_ratio_percent(row, column_lookup, label, np_label)
                if not np.isfinite(value):
                    continue
                if group == "pos":
                    pos_vals.append(value)
                elif group == "neg":
                    neg_vals.append(value)
            pos_arr = np.array(pos_vals, dtype=float)
            neg_arr = np.array(neg_vals, dtype=float)
            if pos_arr.size > 0 and neg_arr.size > 0:
                output.append((output_label, pos_arr, neg_arr))
            continue
        if label in p_np_ratio_skip_labels:
            continue
        if label == "9-HPT - P - ave - pegs in":
            required = [
                "9-HPT - P - ave - pegs in",
                "9-HPT - P - ave - pegs out",
                "9-HPT - P - ave - total time (s)",
                "9-HPT - NP - ave - pegs in",
                "9-HPT - NP - ave - pegs out",
                "9-HPT - NP - ave - total time (s)",
            ]
            if not all(name in column_lookup for name in required):
                continue
            pos_vals = []
            neg_vals = []
            for row in data_rows:
                group = classify_mep_status(row[status_col])
                p_rate = _nine_hpt_rate(row, column_lookup, "P")
                np_rate = _nine_hpt_rate(row, column_lookup, "NP")
                if not np.isfinite(p_rate) or not np.isfinite(np_rate) or np_rate == 0:
                    continue
                value = 100.0 * p_rate / np_rate
                if group == "pos":
                    pos_vals.append(value)
                elif group == "neg":
                    neg_vals.append(value)
            pos_arr = np.array(pos_vals, dtype=float)
            neg_arr = np.array(neg_vals, dtype=float)
            if pos_arr.size > 0 and neg_arr.size > 0:
                output.append(("9-HPT P/NP peg rate (%)", pos_arr, neg_arr))
            continue
        if label.startswith("9-HPT - "):
            continue
        if label == "BBT - P":
            p_col = column_lookup.get("BBT - P")
            np_col = column_lookup.get("BBT - NP")
            if p_col is None or np_col is None:
                continue
            pos_vals = []
            neg_vals = []
            for row in data_rows:
                group = classify_mep_status(row[status_col])
                p_val = _parse_clinical_number(row[p_col])
                np_val = _parse_clinical_number(row[np_col])
                if not np.isfinite(p_val) or not np.isfinite(np_val) or np_val == 0:
                    continue
                value = 100.0 * p_val / np_val
                if group == "pos":
                    pos_vals.append(value)
                elif group == "neg":
                    neg_vals.append(value)
            pos_arr = np.array(pos_vals, dtype=float)
            neg_arr = np.array(neg_vals, dtype=float)
            if pos_arr.size > 0 and neg_arr.size > 0:
                output.append(("BBT P/NP (%)", pos_arr, neg_arr))
            continue
        if label == "BBT - NP":
            continue

        pos_vals: List[float] = []
        neg_vals: List[float] = []
        for row in data_rows:
            group = classify_mep_status(row[status_col])
            value = _parse_clinical_number(row[col])
            if not np.isfinite(value):
                continue
            if group == "pos":
                pos_vals.append(value)
            elif group == "neg":
                neg_vals.append(value)

        pos_arr = np.array(pos_vals, dtype=float)
        neg_arr = np.array(neg_vals, dtype=float)
        if pos_arr.size > 0 and neg_arr.size > 0:
            output.append((label, pos_arr, neg_arr))
    if include_older_controls:
        output = _append_oc_clinical_values(output, load_oc_clinical_values())
    return output


def _format_p_value(pos_vals: np.ndarray, neg_vals: np.ndarray) -> str:
    if mannwhitneyu is None or pos_vals.size == 0 or neg_vals.size == 0:
        return "p=n/a"
    try:
        result = mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
    except ValueError:
        return "p=n/a"
    return f"p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _format_group_p_value(group_arrays: List[np.ndarray]) -> str:
    finite_arrays = [np.asarray(arr, dtype=float).reshape(-1) for arr in group_arrays]
    finite_arrays = [arr[np.isfinite(arr)] for arr in finite_arrays]
    if len(finite_arrays) < 3:
        if len(finite_arrays) == 2:
            return _format_p_value(finite_arrays[0], finite_arrays[1])
        return "p=n/a"
    if kruskal is None or any(arr.size == 0 for arr in finite_arrays):
        return "Kruskal-Wallis p=n/a"
    try:
        result = kruskal(*finite_arrays)
    except ValueError:
        return "Kruskal-Wallis p=n/a"
    return f"Kruskal-Wallis p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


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


def _format_side_p_value(p_vals: np.ndarray, np_vals: np.ndarray) -> str:
    if wilcoxon is None or p_vals.size == 0 or np_vals.size == 0:
        return "p=n/a"
    try:
        result = wilcoxon(p_vals, np_vals)
    except ValueError:
        return "p=n/a"
    return f"p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _split_pnp_label(label: str) -> Optional[Tuple[str, str]]:
    parts = [part.strip() for part in label.split(" - ") if part.strip()]
    for idx, part in enumerate(parts):
        if part in {"P", "NP"}:
            base = " - ".join(parts[:idx] + parts[idx + 1:])
            return base, part
    return None


def load_pnp_clinical_pairs(csv_path: Path = CSV_PATH) -> List[Tuple[str, Dict[str, Dict[str, np.ndarray]]]]:
    """Load paired paretic/non-paretic clinical values by MEP group."""
    columns = load_numeric_clinical_columns(csv_path)
    paired: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    column_lookup: Dict[str, int] = {}

    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 4:
        return []
    max_cols = max(len(row) for row in rows)
    normalized_rows = [row + [""] * (max_cols - len(row)) for row in rows]
    top = _filled_header(normalized_rows[0])
    mid = _filled_subheader(normalized_rows[1], normalized_rows[0])
    low = normalized_rows[2]
    headers = [top, mid, low]
    for col in range(max_cols):
        column_lookup[_clinical_column_label(headers, col)] = col
    status_col = next((i for i, name in enumerate(normalized_rows[0]) if name.strip() == "MEP status"), max_cols - 1)

    for label, _, _ in columns:
        split = _split_pnp_label(label)
        if split is None:
            continue
        base, side = split
        paired.setdefault(base, {}).setdefault("pos", {}).setdefault(side, [])
        paired.setdefault(base, {}).setdefault("neg", {}).setdefault(side, [])

    output: List[Tuple[str, Dict[str, Dict[str, np.ndarray]]]] = []
    for base in paired:
        labels_by_side = {
            side: label
            for label, _, _ in columns
            for split in [_split_pnp_label(label)]
            if split is not None and split[0] == base
            for side in [split[1]]
        }
        if "P" not in labels_by_side or "NP" not in labels_by_side:
            continue
        values: Dict[str, Dict[str, List[float]]] = {
            "pos": {"P": [], "NP": []},
            "neg": {"P": [], "NP": []},
        }
        p_col = column_lookup[labels_by_side["P"]]
        np_col = column_lookup[labels_by_side["NP"]]
        for row in normalized_rows[3:]:
            group = classify_mep_status(row[status_col])
            if group not in values:
                continue
            p_val = _parse_clinical_number(row[p_col])
            np_val = _parse_clinical_number(row[np_col])
            if np.isfinite(p_val) and np.isfinite(np_val):
                values[group]["P"].append(p_val)
                values[group]["NP"].append(np_val)
        arr_values = {
            group: {side: np.array(side_values, dtype=float) for side, side_values in group_values.items()}
            for group, group_values in values.items()
        }
        if all(arr_values[group]["P"].size > 0 and arr_values[group]["NP"].size > 0 for group in ("pos", "neg")):
            output.append((base, arr_values))
    return output


def _clinical_csv_context(csv_path: Path = CSV_PATH) -> Tuple[List[List[str]], List[List[str]], Dict[str, int], int]:
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 4:
        return [], [], {}, -1
    max_cols = max(len(row) for row in rows)
    normalized_rows = [row + [""] * (max_cols - len(row)) for row in rows]
    top = _filled_header(normalized_rows[0])
    mid = _filled_subheader(normalized_rows[1], normalized_rows[0])
    low = normalized_rows[2]
    headers = [top, mid, low]
    column_lookup = {_clinical_column_label(headers, col): col for col in range(max_cols)}
    status_col = next((i for i, name in enumerate(normalized_rows[0]) if name.strip() == "MEP status"), max_cols - 1)
    return normalized_rows, headers, column_lookup, status_col


def _selected_clinical_group_values(
    rows: List[List[str]],
    status_col: int,
    value_fn,
) -> Tuple[np.ndarray, np.ndarray]:
    pos_vals: List[float] = []
    neg_vals: List[float] = []
    for row in rows[3:]:
        group = classify_mep_status(row[status_col])
        if group not in {"pos", "neg"}:
            continue
        value = value_fn(row)
        if not np.isfinite(value):
            continue
        if group == "pos":
            pos_vals.append(float(value))
        else:
            neg_vals.append(float(value))
    return np.array(pos_vals, dtype=float), np.array(neg_vals, dtype=float)


def load_selected_clinical_mep_columns(csv_path: Path = CSV_PATH, include_older_controls: bool = False) -> List[Tuple[object, ...]]:
    """Load the selected clinical measures requested for MEP+ vs MEP- plots."""
    rows, _, column_lookup, status_col = _clinical_csv_context(csv_path)
    if not rows or status_col < 0:
        return []

    def column_value(label: str):
        col = column_lookup[label]
        return lambda row: _parse_clinical_number(row[col])

    def mas_value(label: str):
        col = column_lookup[label]
        return lambda row: _parse_mas_ordinal(row[col])

    def ratio_percent(p_label: str, np_label: str):
        p_col = column_lookup[p_label]
        np_col = column_lookup[np_label]

        def compute(row: List[str]) -> float:
            p_val = _parse_clinical_number(row[p_col])
            np_val = _parse_clinical_number(row[np_col])
            if not np.isfinite(p_val) or not np.isfinite(np_val) or np_val == 0:
                return float("nan")
            return 100.0 * p_val / np_val

        return compute

    specs = [
        ("FM-UE P", column_value("FM-UE (66) - P")),
        ("MAS P ordinal", mas_value("MAS - P")),
        ("MOCA", column_value("MOCA")),
        ("Shoulder Abd P/NP (%)", ratio_percent("Shoulder Abd (N) - P - Ave", "Shoulder Abd (N) - NP - Ave")),
        ("Elbow Flexion P/NP (%)", ratio_percent("Elbow Flexion (N) - P - Ave", "Elbow Flexion (N) - NP - Ave")),
    ]

    columns: List[Tuple[object, ...]] = []
    for label, value_fn in specs:
        pos_vals, neg_vals = _selected_clinical_group_values(rows, status_col, value_fn)
        if pos_vals.size and neg_vals.size:
            columns.append((label, pos_vals, neg_vals))
    if include_older_controls:
        oc_values = {
            label: values
            for label, values in load_oc_clinical_values().items()
            if label == "MOCA"
        }
        columns = _append_oc_clinical_values(columns, oc_values)
    return columns


def load_fm_p_scores(csv_path: Path = CSV_PATH) -> Dict[str, float]:
    """Load paretic-side FM-UE scores by normalized subject ID."""
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 4:
        return {}

    max_cols = max(len(row) for row in rows)
    normalized_rows = [row + [""] * (max_cols - len(row)) for row in rows]
    top = _filled_header(normalized_rows[0])
    mid = _filled_subheader(normalized_rows[1], normalized_rows[0])
    low = normalized_rows[2]
    headers = [top, mid, low]

    fm_p_col = None
    for col in range(max_cols):
        if _clinical_column_label(headers, col) == "FM-UE (66) - P":
            fm_p_col = col
            break
    if fm_p_col is None:
        return {}

    scores: Dict[str, float] = {}
    for row in normalized_rows[3:]:
        sid = normalize_subject_id(row[0])
        value = _parse_clinical_number(row[fm_p_col])
        if sid and np.isfinite(value):
            scores[sid] = value
    return scores


def _signed_angle_deg(reference: np.ndarray, observed: np.ndarray) -> float:
    ref_norm = np.linalg.norm(reference)
    obs_norm = np.linalg.norm(observed)
    if ref_norm <= 1e-9 or obs_norm <= 1e-9:
        return float("nan")
    cross = reference[0] * observed[1] - reference[1] * observed[0]
    dot = float(np.dot(reference, observed))
    return float(np.degrees(np.arctan2(cross, dot)))


def _trial_endpoint_angular_deviation(
    xy: np.ndarray,
    time: np.ndarray,
    onset: float,
    target: np.ndarray,
    target_radius_m: float = ENDPOINT_TARGET_RADIUS_M,
) -> float:
    xy = np.asarray(xy, dtype=float)
    time = np.asarray(time, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    if xy.ndim != 2 or xy.shape[1] < 2 or target.size < 2 or not np.isfinite(onset):
        return float("nan")
    n = min(len(xy), len(time))
    if n < 3 or not np.isfinite(target[:2]).all():
        return float("nan")
    xy = xy[:n, :2]
    time = time[:n]
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(time)
    if not valid.any():
        return float("nan")
    onset_idx = max(0, int(onset))
    if onset_idx >= n:
        return float("nan")

    dist = np.linalg.norm(xy[:, :2] - target[:2], axis=1)
    crossing_candidates = np.where((np.arange(n) >= onset_idx) & valid & (dist <= target_radius_m))[0]
    if crossing_candidates.size == 0:
        return float("nan")
    entry_idx = int(crossing_candidates[0])
    pre_entry_candidates = np.where((np.arange(n) < entry_idx) & valid)[0]
    if pre_entry_candidates.size == 0:
        return float("nan")
    pre_entry_idx = int(pre_entry_candidates[-1])

    target_vector = target[:2]
    approach_vector = xy[entry_idx, :2] - xy[pre_entry_idx, :2]
    return abs(_signed_angle_deg(target_vector, approach_vector))


def _rotated_target_from_target_rel(target_rel: np.ndarray) -> np.ndarray:
    target_rel = np.asarray(target_rel, dtype=float).reshape(-1)
    if target_rel.size < 2 or not np.isfinite(target_rel[:2]).all():
        return np.array([np.nan, np.nan], dtype=float)
    return np.array([0.0, float(np.linalg.norm(target_rel[:2]))], dtype=float)


def compute_endpoint_angular_deviation_trials(payload: Dict[str, object], session: str) -> np.ndarray:
    """Compute target-aligned absolute endpoint angular deviation for each valid control trial."""
    session_data = get_session_data(payload, session)
    trajectories = session_data.get("Cr", [])
    times = session_data.get("time", [])
    onsets = session_data.get("imoveonset", [])
    targets = session_data.get("targetRel", [])
    if not isinstance(trajectories, list):
        return np.array([], dtype=float)
    values: List[float] = []
    for tr, xy in enumerate(trajectories):
        if xy is None or not isinstance(xy, np.ndarray):
            continue
        if tr >= len(times) or times[tr] is None:
            continue
        if isinstance(onsets, np.ndarray):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        elif isinstance(onsets, list):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        else:
            continue
        if not isinstance(targets, np.ndarray) or tr >= len(targets):
            continue
        theta = _trial_endpoint_angular_deviation(
            xy,
            np.asarray(times[tr], dtype=float),
            onset,
            _rotated_target_from_target_rel(targets[tr]),
        )
        if np.isfinite(theta):
            values.append(theta)
    return np.array(values, dtype=float)


def compute_endpoint_angular_deviation_trial_series(payload: Dict[str, object], session: str) -> np.ndarray:
    """Compute target-aligned absolute endpoint angular deviation aligned to the trial index."""
    session_data = get_session_data(payload, session)
    trajectories = session_data.get("Cr", [])
    times = session_data.get("time", [])
    onsets = session_data.get("imoveonset", [])
    targets = session_data.get("targetRel", [])
    if not isinstance(trajectories, list):
        return np.array([], dtype=float)
    values = np.full(len(trajectories), np.nan, dtype=float)
    for tr, xy in enumerate(trajectories):
        if xy is None or not isinstance(xy, np.ndarray):
            continue
        if tr >= len(times) or times[tr] is None:
            continue
        if isinstance(onsets, np.ndarray):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        elif isinstance(onsets, list):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        else:
            continue
        if not isinstance(targets, np.ndarray) or tr >= len(targets):
            continue
        theta = _trial_endpoint_angular_deviation(
            xy,
            np.asarray(times[tr], dtype=float),
            onset,
            _rotated_target_from_target_rel(targets[tr]),
        )
        if np.isfinite(theta):
            values[tr] = theta
    return values


def compute_endpoint_angular_deviation_mean(payload: Dict[str, object], session: str) -> float:
    values = compute_endpoint_angular_deviation_trials(payload, session)
    if values.size == 0:
        return float("nan")
    return float(np.nanmean(values))


def _spectral_arc_length(speed: np.ndarray, fs: float, padlevel: int = 4, fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Compute SPARC smoothness from a movement speed profile."""
    speed = np.asarray(speed, dtype=float).reshape(-1)
    speed = speed[np.isfinite(speed)]
    if speed.size < 3 or not np.isfinite(fs) or fs <= 0:
        return float("nan")
    nfft = int(2 ** (np.ceil(np.log2(speed.size)) + padlevel))
    if nfft <= 1:
        return float("nan")
    freq = np.arange(0, fs, fs / nfft)
    magnitude = np.abs(np.fft.fft(speed, nfft))
    peak = float(np.nanmax(magnitude))
    if peak <= 0:
        return float("nan")
    magnitude = magnitude / peak
    cutoff_mask = freq <= fc
    freq_sel = freq[cutoff_mask]
    mag_sel = magnitude[cutoff_mask]
    above_threshold = np.where(mag_sel >= amp_th)[0]
    if above_threshold.size < 2:
        return float("nan")
    last_idx = int(above_threshold[-1])
    freq_sel = freq_sel[: last_idx + 1]
    mag_sel = mag_sel[: last_idx + 1]
    if freq_sel.size < 2:
        return float("nan")
    arc = np.sqrt((1.0 / (freq_sel.size - 1)) ** 2 + np.diff(mag_sel) ** 2)
    return float(-np.sum(arc))


def _trial_sparc(xy: np.ndarray, time: np.ndarray, onset: float) -> float:
    """Compute post-onset SPARC smoothness from a 2D trajectory."""
    xy = np.asarray(xy, dtype=float)
    time = np.asarray(time, dtype=float).reshape(-1)
    if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(onset):
        return float("nan")
    n = min(len(xy), len(time))
    if n < 5:
        return float("nan")
    onset_idx = max(0, int(onset))
    if onset_idx >= n - 4:
        return float("nan")
    xy = xy[onset_idx:n, :2]
    time = time[onset_idx:n]
    valid = np.isfinite(xy).all(axis=1) & np.isfinite(time)
    xy = xy[valid]
    time = time[valid]
    if len(xy) < 5 or np.any(np.diff(time) <= 0):
        return float("nan")
    try:
        vx = np.gradient(xy[:, 0], time, edge_order=2)
        vy = np.gradient(xy[:, 1], time, edge_order=2)
    except ValueError:
        return float("nan")
    speed = np.hypot(vx, vy)
    dt = np.diff(time)
    fs = 1.0 / float(np.nanmedian(dt))
    return _spectral_arc_length(speed, fs)


def compute_sparc_trials(payload: Dict[str, object], session: str) -> np.ndarray:
    """Compute SPARC smoothness for each valid control trial."""
    session_data = get_session_data(payload, session)
    trajectories = session_data.get("C", [])
    times = session_data.get("time", [])
    onsets = session_data.get("imoveonset", [])
    if not isinstance(trajectories, list):
        return np.array([], dtype=float)
    values = np.full(len(trajectories), np.nan, dtype=float)
    for tr, xy in enumerate(trajectories):
        if xy is None or not isinstance(xy, np.ndarray):
            continue
        if tr >= len(times) or times[tr] is None:
            continue
        if isinstance(onsets, np.ndarray):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        elif isinstance(onsets, list):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        else:
            continue
        sparc = _trial_sparc(xy, np.asarray(times[tr], dtype=float), onset)
        if np.isfinite(sparc):
            values[tr] = sparc
    return values


def compute_reached_trial_mask(payload: Dict[str, object], session: str, target_radius_m: float = ENDPOINT_TARGET_RADIUS_M) -> np.ndarray:
    """Return a per-trial mask for trials that enter the target radius after movement onset."""
    session_data = get_session_data(payload, session)
    trajectories = session_data.get("C", [])
    times = session_data.get("time", [])
    onsets = session_data.get("imoveonset", [])
    targets = session_data.get("targetRel", [])
    if not isinstance(trajectories, list):
        return np.array([], dtype=bool)
    reached = np.zeros(len(trajectories), dtype=bool)
    for tr, xy in enumerate(trajectories):
        if xy is None or not isinstance(xy, np.ndarray):
            continue
        if tr >= len(times) or times[tr] is None:
            continue
        if isinstance(onsets, np.ndarray):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        elif isinstance(onsets, list):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        else:
            continue
        if not isinstance(targets, np.ndarray) or tr >= len(targets):
            continue
        xy_arr = np.asarray(xy, dtype=float)
        time_arr = np.asarray(times[tr], dtype=float).reshape(-1)
        target = np.asarray(targets[tr], dtype=float).reshape(-1)
        if xy_arr.ndim != 2 or xy_arr.shape[1] < 2 or target.size < 2 or not np.isfinite(onset):
            continue
        n = min(len(xy_arr), len(time_arr))
        if n < 2 or not np.isfinite(target[:2]).all():
            continue
        onset_idx = max(0, int(onset))
        if onset_idx >= n:
            continue
        xy_arr = xy_arr[:n, :2]
        valid = np.isfinite(xy_arr).all(axis=1) & np.isfinite(time_arr[:n])
        dist = np.linalg.norm(xy_arr - target[:2], axis=1)
        reached[tr] = bool(np.any((np.arange(n) >= onset_idx) & valid & (dist <= target_radius_m)))
    return reached


def _metric_values_from_payload(payload: Dict[str, object], session: str, metric_key: str, reached_only: bool = False) -> np.ndarray:
    if metric_key == "EndpointAngularDeviation":
        return compute_endpoint_angular_deviation_trials(payload, session)
    if metric_key == "SPARC":
        values = compute_sparc_trials(payload, session)
        if reached_only and values.size:
            reached = compute_reached_trial_mask(payload, session)
            n = min(values.size, reached.size)
            values = values[:n][reached[:n]]
        return values[np.isfinite(values)]
    if metric_key == "AMD2":
        values = compute_amd2_trials(payload, session)
        if reached_only and values.size:
            reached = compute_reached_trial_mask(payload, session)
            n = min(values.size, reached.size)
            values = values[:n][reached[:n]]
        return values[np.isfinite(values)]
    data = payload.get("R", {})
    values = np.array([], dtype=float)
    if isinstance(data, dict):
        session_data = data.get(session)
        if isinstance(session_data, dict):
            metrics = session_data.get("metrics", {})
            if isinstance(metrics, dict):
                values = np.asarray(metrics.get(metric_key, []), dtype=float)
    values = values.reshape(-1)
    if reached_only and values.size:
        reached = compute_reached_trial_mask(payload, session)
        n = min(values.size, reached.size)
        values = values[:n][reached[:n]]
    values = values[np.isfinite(values)]
    return values


def export_endpoint_angular_deviation_results(output_path: Path) -> None:
    """Save participant-level endpoint angular deviation means and trial counts."""
    clinical_groups = load_clinical_groups()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "subject_id",
            "raw_subject",
            "group",
            "np_session",
            "p_session",
            "theta_end_abs_np_mean_deg",
            "theta_end_abs_np_ntrials",
            "theta_end_abs_p_mean_deg",
            "theta_end_abs_p_ntrials",
        ])
        for sid in sorted(set(CS_SUBJECTS + OC_SUBJECTS)):
            payload = load_subject_payload(sid)
            if payload is None:
                continue
            np_session, p_session = get_control_sessions(sid)
            np_trials = compute_endpoint_angular_deviation_trials(payload, np_session)
            p_trials = compute_endpoint_angular_deviation_trials(payload, p_session)
            group = clinical_groups.get(sid) or ("older_control" if sid in OC_SUBJECTS else "")
            writer.writerow([
                sid,
                get_source_subject(payload),
                group,
                np_session,
                p_session,
                float(np.nanmean(np_trials)) if np_trials.size else "",
                int(np_trials.size),
                float(np.nanmean(p_trials)) if p_trials.size else "",
                int(p_trials.size),
            ])


def _control_metric_mean(subject_id: str, session: str, metric_key: str, prepro_dir: Path = PREPRO_DIR, reached_only: bool = False) -> float:
    pkl_path = prepro_dir / f"{subject_id}_con.pkl"
    if not pkl_path.exists():
        return float("nan")
    with pkl_path.open("rb") as fh:
        payload = pickle.load(fh)
    values = _metric_values_from_payload(payload, session, metric_key, reached_only=reached_only)
    if values.size == 0:
        return float("nan")
    return float(np.nanmean(values))


def load_control_metric_group_columns(reached_only: bool = False, include_older_controls: bool = False) -> List[Tuple[object, ...]]:
    """Load control-task metrics as MEP-positive vs MEP-negative columns, optionally with older controls."""
    clinical_groups = load_clinical_groups()
    metric_specs = [
        ("Pathlength ratio", "Ratio"),
        ("Initial direction error", "InitDirError"),
        ("Endpoint angular deviation", "EndpointAngularDeviation"),
        ("SPARC", "SPARC"),
        ("AMD2", "AMD2"),
    ]
    output: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for metric_label, metric_key in metric_specs:
        for session_idx, session_label in enumerate(CONTROL_XTICK_LABELS):
            pos_vals: List[float] = []
            neg_vals: List[float] = []
            oc_vals: List[float] = []
            for sid in CS_SUBJECTS:
                group = clinical_groups.get(sid)
                if group not in {"pos", "neg"}:
                    continue
                session = get_control_sessions(sid)[session_idx]
                value = _control_metric_mean(sid, session, metric_key, reached_only=reached_only)
                if not np.isfinite(value):
                    continue
                if group == "pos":
                    pos_vals.append(value)
                else:
                    neg_vals.append(value)
            if include_older_controls:
                for sid in OC_SUBJECTS:
                    session = get_control_sessions(sid)[session_idx]
                    value = _control_metric_mean(sid, session, metric_key, reached_only=reached_only)
                    if np.isfinite(value):
                        oc_vals.append(value)
            if pos_vals and neg_vals and (not include_older_controls or oc_vals):
                column: Tuple[object, ...] = (
                    f"Control - {metric_label} - {session_label}",
                    np.array(pos_vals, dtype=float),
                    np.array(neg_vals, dtype=float),
                )
                if include_older_controls:
                    column = column + (np.array(oc_vals, dtype=float),)
                output.append(column)
    return output


def load_control_metric_session_pairs(reached_only: bool = False, include_older_controls: bool = False) -> List[Tuple[str, Dict[str, Dict[str, np.ndarray]]]]:
    """Load control metrics as first/second-session pairs by MEP group."""
    clinical_groups = load_clinical_groups()
    metric_specs = [
        ("Control - Pathlength ratio", "Ratio"),
        ("Control - Initial direction error", "InitDirError"),
        ("Control - Endpoint angular deviation", "EndpointAngularDeviation"),
        ("Control - SPARC", "SPARC"),
        ("Control - AMD2", "AMD2"),
    ]
    output: List[Tuple[str, Dict[str, Dict[str, np.ndarray]]]] = []
    for metric_label, metric_key in metric_specs:
        values: Dict[str, Dict[str, List[float]]] = {
            "pos": {CONTROL_XTICK_LABELS[0]: [], CONTROL_XTICK_LABELS[1]: []},
            "neg": {CONTROL_XTICK_LABELS[0]: [], CONTROL_XTICK_LABELS[1]: []},
        }
        if include_older_controls:
            values["older_control"] = {CONTROL_XTICK_LABELS[0]: [], CONTROL_XTICK_LABELS[1]: []}
        for sid in CS_SUBJECTS:
            group = clinical_groups.get(sid)
            if group not in values:
                continue
            sessions = get_control_sessions(sid)
            first = _control_metric_mean(sid, sessions[0], metric_key, reached_only=reached_only)
            second = _control_metric_mean(sid, sessions[1], metric_key, reached_only=reached_only)
            if np.isfinite(first) and np.isfinite(second):
                values[group][CONTROL_XTICK_LABELS[0]].append(first)
                values[group][CONTROL_XTICK_LABELS[1]].append(second)
        if include_older_controls:
            for sid in OC_SUBJECTS:
                payload_path = PREPRO_DIR / f"{sid}_con.pkl"
                if not payload_path.exists():
                    continue
                sessions = get_control_sessions(sid)
                first = _control_metric_mean(sid, sessions[0], metric_key, reached_only=reached_only)
                second = _control_metric_mean(sid, sessions[1], metric_key, reached_only=reached_only)
                if np.isfinite(first) and np.isfinite(second):
                    values["older_control"][CONTROL_XTICK_LABELS[0]].append(first)
                    values["older_control"][CONTROL_XTICK_LABELS[1]].append(second)
        arr_values = {
            group: {label: np.array(label_values, dtype=float) for label, label_values in group_values.items()}
            for group, group_values in values.items()
        }
        required_groups = ("pos", "neg", "older_control") if include_older_controls else ("pos", "neg")
        if all(arr_values[group][label].size > 0 for group in required_groups for label in CONTROL_XTICK_LABELS):
            output.append((metric_label, arr_values))
    return output


def load_older_control_d_nd_metric_pairs(reached_only: bool = False) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Load older-control dominant/non-dominant control-task metrics as paired arrays."""
    metric_specs = [
        ("Pathlength ratio", "Ratio"),
        ("Initial direction error", "InitDirError"),
        ("Max tangential velocity", "maxVel"),
        ("Endpoint angular deviation", "EndpointAngularDeviation"),
        ("SPARC", "SPARC"),
        ("AMD2", "AMD2"),
    ]
    output: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for metric_label, metric_key in metric_specs:
        d_vals: List[float] = []
        nd_vals: List[float] = []
        for sid in OC_SUBJECTS:
            payload = load_subject_payload(sid)
            if payload is None:
                continue
            d_session, nd_session = get_control_sessions(sid)
            d_value = get_session_metric(payload, d_session, metric_key, reached_only=reached_only)
            nd_value = get_session_metric(payload, nd_session, metric_key, reached_only=reached_only)
            if np.isfinite(d_value) and np.isfinite(nd_value):
                d_vals.append(float(d_value))
                nd_vals.append(float(nd_value))
        if d_vals and nd_vals:
            output.append((metric_label, np.array(d_vals, dtype=float), np.array(nd_vals, dtype=float)))
    return output


def _paired_p_value(first_vals: np.ndarray, second_vals: np.ndarray) -> float:
    if wilcoxon is None or first_vals.size == 0 or second_vals.size == 0:
        return float("nan")
    try:
        result = wilcoxon(first_vals, second_vals)
    except ValueError:
        return float("nan")
    return float(result.pvalue)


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


def _older_control_combined_metric_values(metric_key: str, reached_only: bool = False) -> np.ndarray:
    values: List[float] = []
    for sid in OC_SUBJECTS:
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        session_values: List[np.ndarray] = []
        for session in get_control_sessions(sid):
            metric_values = _metric_values_from_payload(payload, session, metric_key, reached_only=reached_only)
            if metric_values.size:
                session_values.append(metric_values)
        if not session_values:
            continue
        combined = np.concatenate(session_values)
        combined = combined[np.isfinite(combined)]
        if combined.size:
            values.append(float(np.nanmean(combined)))
    return np.array(values, dtype=float)


def load_control_side_mep_pc_columns(reached_only: bool = False) -> List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]:
    """Load P/NP MEP+/MEP-/OC control metrics for Kruskal-Wallis group comparisons."""
    clinical_groups = load_clinical_groups()
    metric_specs = [
        ("Max tangential velocity", "maxVel"),
        ("Pathlength ratio", "Ratio"),
        ("Initial direction error", "InitDirError"),
        ("Endpoint angular deviation", "EndpointAngularDeviation"),
        ("SPARC", "SPARC"),
        ("AMD2", "AMD2"),
    ]
    output: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for side_label, session_idx in (("P", 1), ("NP", 0)):
        for metric_label, metric_key in metric_specs:
            pos_vals: List[float] = []
            neg_vals: List[float] = []
            for sid in CS_SUBJECTS:
                group = clinical_groups.get(sid)
                if group not in {"pos", "neg"}:
                    continue
                session = get_control_sessions(sid)[session_idx]
                value = _control_metric_mean(sid, session, metric_key, reached_only=reached_only)
                if not np.isfinite(value):
                    continue
                if group == "pos":
                    pos_vals.append(float(value))
                else:
                    neg_vals.append(float(value))
            pc_vals = _older_control_combined_metric_values(metric_key, reached_only=reached_only)
            if pos_vals and neg_vals and pc_vals.size:
                output.append((side_label, metric_label, np.array(pos_vals, dtype=float), np.array(neg_vals, dtype=float), pc_vals))
    return output


def _format_corr(x: np.ndarray, y: np.ndarray) -> str:
    if spearmanr is None or x.size < 3 or y.size < 3:
        return "rho=n/a"
    result = spearmanr(x, y, nan_policy="omit")
    if not np.isfinite(result.statistic):
        return "rho=n/a"
    return f"rho={result.statistic:.2f}, p={result.pvalue:.3g}{_p_stars(result.pvalue)}"


def _plot_linear_fit(ax: object, x: List[float], y: List[float], color: str, linestyle: str = "-", linewidth: float = 1.5) -> None:
    x_arr = np.array(x, dtype=float)
    y_arr = np.array(y, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    if x_arr.size < 2 or np.unique(x_arr).size < 2:
        return
    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    x_line = np.linspace(float(np.nanmin(x_arr)), float(np.nanmax(x_arr)), 100)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, color=color, linestyle=linestyle, linewidth=linewidth, alpha=0.9)


def plot_fm_p_vs_control_metrics(output_path: Path, csv_path: Path = CSV_PATH, reached_only: bool = False, p_side_only: bool = False) -> None:
    """Plot paretic FM-UE score against P and NP control path metrics by MEP group."""
    fm_scores = load_fm_p_scores(csv_path)
    clinical_groups = load_clinical_groups(csv_path)
    metric_specs = [
        ("Pathlength ratio", "Ratio", False),
        ("Initial direction error", "InitDirError", True),
        ("Endpoint angular deviation", "EndpointAngularDeviation", True),
        ("SPARC", "SPARC", False),
        ("AMD2", "AMD2", True),
    ]

    ncols = 1 if p_side_only else 2
    fig, axes = plt.subplots(5, ncols, figsize=(6.8 * ncols, 17), sharex=True)
    axes = np.asarray(axes).reshape(5, ncols)
    colors = {"pos": "#2F80ED", "neg": "#D9534F"}
    markers = {"pos": "o", "neg": "^"}
    labels = {"pos": "MEP+", "neg": "MEP-"}
    session_specs = [(1, "P")] if p_side_only else [(1, "P"), (0, "NP")]

    for row_idx, (metric_label, metric_key, floor_at_zero) in enumerate(metric_specs):
        row_y_values: List[float] = []
        for col_idx, (session_idx, session_label) in enumerate(session_specs):
            ax = axes[row_idx, col_idx]
            all_x: List[float] = []
            all_y: List[float] = []
            for group in ("pos", "neg"):
                xs: List[float] = []
                ys: List[float] = []
                for sid in CS_SUBJECTS:
                    if clinical_groups.get(sid) != group or sid not in fm_scores:
                        continue
                    session = get_control_sessions(sid)[session_idx]
                    metric_value = _control_metric_mean(sid, session, metric_key, reached_only=reached_only)
                    if not np.isfinite(metric_value):
                        continue
                    xs.append(fm_scores[sid])
                    ys.append(metric_value)
                ax.scatter(xs, ys, marker=markers[group], s=58, color=colors[group], alpha=0.82, edgecolor="black", linewidth=0.45, label=f"{labels[group]} n={len(xs)}")
                all_x.extend(xs)
                all_y.extend(ys)
                row_y_values.extend(ys)

            x_arr = np.array(all_x, dtype=float)
            y_arr = np.array(all_y, dtype=float)
            _plot_linear_fit(ax, all_x, all_y, "#333333", linestyle="--", linewidth=1.2)
            ax.set_title(f"{metric_label} - {session_label}")
            ax.set_xlabel("FM-UE paretic side")
            ax.tick_params(axis="x", labelbottom=True)
            if col_idx == 0:
                ax.set_ylabel(metric_label)
            ax.grid(True, alpha=0.28)
            ax.text(0.04, 0.96, _format_corr(x_arr, y_arr), transform=ax.transAxes, va="top", fontsize=9)
            if x_arr.size:
                ax.set_xlim(max(0, float(np.nanmin(x_arr)) - 4), min(66, float(np.nanmax(x_arr)) + 4))
            ax.legend(frameon=False, fontsize=8, loc="best")

        y_arr = np.array(row_y_values, dtype=float)
        y_arr = y_arr[np.isfinite(y_arr)]
        if y_arr.size:
            ymin = float(np.nanmin(y_arr))
            ymax = float(np.nanmax(y_arr))
            span = ymax - ymin
            pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 1.0)
            ylim = (max(0.0, ymin - pad), ymax + pad) if floor_at_zero else (ymin - pad, ymax + pad)
            axes[row_idx, 0].set_ylim(*ylim)
            if not p_side_only:
                axes[row_idx, 1].set_ylim(*ylim)

    title_suffix = " reached-only" if reached_only else ""
    side_text = "P-side" if p_side_only else "P and NP"
    fig.suptitle(f"FM-UE paretic-side score vs {side_text} control-task metrics{title_suffix}", fontsize=15)
    note = "Reached-only trials enter within 2 cm of the target. " if reached_only else ""
    fig.text(0.5, 0.01, f"{note}P uses S002 and NP uses S001, except ID033 uses S003 for P.", ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def collect_between_session_rows(csv_path: Path = CSV_PATH, reached_only: bool = False) -> List[Dict[str, object]]:
    """Collect P-session between-session metrics using the MATLAB-style session map."""
    clinical_groups = load_clinical_groups(csv_path)
    metric_specs = [
        ("pathlength_ratio", "Ratio"),
        ("initial_direction_error", "InitDirError"),
        ("max_tangential_velocity", "maxVel"),
        ("endpoint_angular_deviation", "EndpointAngularDeviation"),
        ("sparc", "SPARC"),
        ("amd2", "AMD2"),
    ]
    rows: List[Dict[str, object]] = []
    for sid, np_session_1, p_session_1, np_session_2, p_session_2 in BETWEEN_SESSION_MAP:
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        row: Dict[str, object] = {
            "subject_id": sid,
            "mep_group": clinical_groups.get(sid) or "",
            "np_session_1": np_session_1,
            "p_session_1": p_session_1,
            "np_session_2": np_session_2,
            "p_session_2": p_session_2,
        }
        has_metric = False
        for prefix, metric_key in metric_specs:
            first = get_session_metric(payload, p_session_1, metric_key, reached_only=reached_only)
            second = get_session_metric(payload, p_session_2, metric_key, reached_only=reached_only)
            row[f"{prefix}_session_1"] = first
            row[f"{prefix}_session_2"] = second
            has_metric = has_metric or (np.isfinite(first) and np.isfinite(second))
        if has_metric:
            rows.append(row)
    return rows


def export_between_session_results(output_path: Path, rows: List[Dict[str, object]]) -> None:
    """Write the between-session metric table used for plotting."""
    fieldnames = [
        "subject_id",
        "mep_group",
        "np_session_1",
        "p_session_1",
        "np_session_2",
        "p_session_2",
        "pathlength_ratio_session_1",
        "pathlength_ratio_session_2",
        "initial_direction_error_session_1",
        "initial_direction_error_session_2",
        "max_tangential_velocity_session_1",
        "max_tangential_velocity_session_2",
        "endpoint_angular_deviation_session_1",
        "endpoint_angular_deviation_session_2",
        "sparc_session_1",
        "sparc_session_2",
        "amd2_session_1",
        "amd2_session_2",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _paired_axis_limits(x_vals: List[float], y_vals: List[float], floor_at_zero: bool = True) -> Tuple[float, float]:
    arr = np.array(x_vals + y_vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (0.0, 1.0)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    if floor_at_zero:
        vmin = min(0.0, vmin)
    span = vmax - vmin
    pad = 0.10 * span if span > 0 else max(abs(vmax) * 0.10, 1.0)
    if floor_at_zero:
        return (0.0, vmax + pad)
    return (vmin - pad, vmax + pad)


def plot_between_session_analysis(output_path: Path, csv_path: Path = CSV_PATH, reached_only: bool = False) -> None:
    """Plot P-session metrics from first to second control-task time point."""
    rows = collect_between_session_rows(csv_path, reached_only=reached_only)
    export_between_session_results(output_path.with_suffix(".csv"), rows)

    metric_specs = [
        ("Pathlength ratio", "pathlength_ratio", False),
        ("Initial direction error", "initial_direction_error", True),
        ("Max tangential velocity", "max_tangential_velocity", True),
        ("Endpoint angular deviation", "endpoint_angular_deviation", True),
        ("SPARC", "sparc", False),
        ("AMD2", "amd2", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes_arr = np.asarray(axes).reshape(-1)
    colors = {"pos": "#2F80ED", "neg": "#D9534F", "": "#777777"}
    markers = {"pos": "o", "neg": "^", "": "s"}
    labels = {"pos": "MEP+", "neg": "MEP-", "": "Unknown"}

    for ax, (metric_label, prefix, floor_at_zero) in zip(axes_arr, metric_specs):
        all_x: List[float] = []
        all_y: List[float] = []
        for group in ("pos", "neg", ""):
            xs: List[float] = []
            ys: List[float] = []
            for row in rows:
                if row["mep_group"] != group:
                    continue
                x_val = float(row[f"{prefix}_session_1"])
                y_val = float(row[f"{prefix}_session_2"])
                if not (np.isfinite(x_val) and np.isfinite(y_val)):
                    continue
                xs.append(x_val)
                ys.append(y_val)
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

        low, high = _paired_axis_limits(all_x, all_y, floor_at_zero=floor_at_zero)
        ax.plot([low, high], [low, high], "k:", linewidth=1.0)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(metric_label)
        ax.set_xlabel("Session 1 P")
        ax.set_ylabel("Session 2 P")
        ax.grid(True, alpha=0.28)
        ax.legend(frameon=False, fontsize=8, loc="best")

    for ax in axes_arr[len(metric_specs):]:
        ax.axis("off")

    title_suffix = " reached-only" if reached_only else ""
    fig.suptitle(f"Between-session P control-task metrics{title_suffix}", fontsize=15)
    note = "Reached-only trials enter within 2 cm of the target. " if reached_only else ""
    fig.text(0.5, 0.01, f"{note}Session pairs follow BETWEEN_SESSION_MAP; ID076 uses S002 to S005 for P.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _control_metric_trial_series(payload: Dict[str, object], session: str, metric_key: str) -> np.ndarray:
    if metric_key == "EndpointAngularDeviation":
        return compute_endpoint_angular_deviation_trial_series(payload, session)
    if metric_key == "SPARC":
        return compute_sparc_trials(payload, session)
    if metric_key == "AMD2":
        return compute_amd2_trials(payload, session)
    data = payload.get("R", {})
    if not isinstance(data, dict):
        return np.array([], dtype=float)
    session_data = data.get(session)
    if not isinstance(session_data, dict):
        return np.array([], dtype=float)
    metrics = session_data.get("metrics", {})
    if not isinstance(metrics, dict):
        return np.array([], dtype=float)
    return np.asarray(metrics.get(metric_key, []), dtype=float).reshape(-1)


def _nanmean_columns(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    valid_counts = np.sum(np.isfinite(arr), axis=0)
    sums = np.nansum(arr, axis=0)
    means = np.full(arr.shape[1], np.nan, dtype=float)
    valid = valid_counts > 0
    means[valid] = sums[valid] / valid_counts[valid]
    return means


def collect_initial_trial_learning_rows(n_trials: int = 20) -> List[Dict[str, object]]:
    """Collect participant-level first-trial series averaged across two control sessions."""
    clinical_groups = load_clinical_groups()
    group_specs = [
        ("MEP+", [sid for sid in CS_SUBJECTS if clinical_groups.get(sid) == "pos"]),
        ("MEP-", [sid for sid in CS_SUBJECTS if clinical_groups.get(sid) == "neg"]),
        ("OC", OC_SUBJECTS),
    ]
    metric_specs = [
        ("Pathlength ratio", "Ratio"),
        ("Initial direction error", "InitDirError"),
        ("Endpoint angular deviation", "EndpointAngularDeviation"),
        ("SPARC", "SPARC"),
        ("AMD2", "AMD2"),
    ]
    rows: List[Dict[str, object]] = []
    for group_label, subject_ids in group_specs:
        for sid in subject_ids:
            payload = load_subject_payload(sid)
            if payload is None:
                continue
            sessions = get_control_sessions(sid)
            for metric_label, metric_key in metric_specs:
                session_series: List[np.ndarray] = []
                for session in sessions:
                    values = _control_metric_trial_series(payload, session, metric_key)
                    if values.size <= 1:
                        continue
                    first_trials = np.full(n_trials, np.nan, dtype=float)
                    available = values[1 : n_trials + 1]
                    first_trials[: available.size] = available
                    session_series.append(first_trials)
                if not session_series:
                    continue
                participant_values = _nanmean_columns(np.vstack(session_series))
                if np.isfinite(participant_values).any():
                    row: Dict[str, object] = {
                        "participant_id": sid,
                        "group": group_label,
                        "metric": metric_label,
                    }
                    for idx, value in enumerate(participant_values, start=1):
                        row[f"trial_{idx}"] = value if np.isfinite(value) else ""
                    rows.append(row)
    return rows


def export_initial_trial_learning_rows(output_path: Path, rows: List[Dict[str, object]], n_trials: int = 20) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["participant_id", "group", "metric"] + [f"trial_{idx}" for idx in range(1, n_trials + 1)]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_initial_trial_learning_effects(output_path: Path, n_trials: int = 20) -> None:
    rows = collect_initial_trial_learning_rows(n_trials=n_trials)
    if not rows:
        raise ValueError("No initial-trial learning rows found")
    export_initial_trial_learning_rows(output_path.with_suffix(".csv"), rows, n_trials=n_trials)

    metric_order = ["Pathlength ratio", "Initial direction error", "Endpoint angular deviation", "SPARC", "AMD2"]
    group_order = ["MEP+", "MEP-", "OC"]
    group_colors = {"MEP+": "#4C78A8", "MEP-": "#E45756", "OC": "#72B7B2"}
    ylabels = {
        "Pathlength ratio": "Pathlength ratio",
        "Initial direction error": "Initial direction error (deg)",
        "Endpoint angular deviation": "Endpoint angular deviation (deg)",
        "SPARC": "SPARC",
        "AMD2": "AMD2",
    }
    x = np.arange(1, n_trials + 1)
    fig, axes = plt.subplots(len(metric_order), len(group_order), figsize=(15, 14.2), sharex=True)

    for row_idx, metric_label in enumerate(metric_order):
        metric_arrays: List[np.ndarray] = []
        by_group: Dict[str, List[np.ndarray]] = {group: [] for group in group_order}
        for row in rows:
            if row["metric"] != metric_label:
                continue
            values = np.array([_parse_clinical_number(row.get(f"trial_{idx}", "")) for idx in range(1, n_trials + 1)], dtype=float)
            if np.isfinite(values).any():
                by_group[str(row["group"])].append(values)
                metric_arrays.append(values)
        ylim = _panel_ylim(*metric_arrays, floor_at_zero=(metric_label != "SPARC")) if metric_arrays else (0.0, 1.0)

        for col_idx, group_label in enumerate(group_order):
            ax = axes[row_idx, col_idx]
            arrays = by_group[group_label]
            color = group_colors[group_label]
            for values in arrays:
                ax.plot(x, values, color=color, alpha=0.22, linewidth=0.9)
            if arrays:
                stacked = np.vstack(arrays)
                mean = _nanmean_columns(stacked)
                valid_counts = np.sum(np.isfinite(stacked), axis=0)
                sem = np.full(n_trials, np.nan, dtype=float)
                valid = valid_counts > 0
                sem[valid] = np.nanstd(stacked[:, valid], axis=0) / np.sqrt(valid_counts[valid])
                ax.plot(x, mean, color=color, linewidth=2.4, marker="o", markersize=3.5, label="Mean")
                ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.18, linewidth=0)
            ax.set_ylim(*ylim)
            ax.set_xlim(1, n_trials)
            ax.set_title(f"{group_label} n={len(arrays)}" if row_idx == 0 else "")
            if col_idx == 0:
                ax.set_ylabel(ylabels[metric_label])
            if row_idx == len(metric_order) - 1:
                ax.set_xlabel("Trial number")
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.grid(True, alpha=0.25)
            if col_idx == 0:
                ax.text(0.02, 0.92, metric_label, transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold", bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#D0D0D0", "alpha": 0.9})

    fig.suptitle("Initial 20 control-task trials by group", fontsize=15)
    fig.text(0.5, 0.012, "Thin lines: individual participants, averaged across their two control sessions. Bold line: group mean; shading: SEM.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _panel_ylim(*arrays: np.ndarray, floor_at_zero: bool = False) -> Tuple[float, float]:
    all_vals = np.concatenate([np.asarray(arr, dtype=float).reshape(-1) for arr in arrays])
    all_vals = all_vals[np.isfinite(all_vals)]
    if all_vals.size == 0:
        return (0.0, 1.0)
    ymin = float(np.nanmin(all_vals))
    ymax = float(np.nanmax(all_vals))
    if floor_at_zero:
        ymin = min(0.0, ymin)
    span = ymax - ymin
    pad = 0.12 * span if span > 0 else max(abs(ymax) * 0.12, 1.0)
    return (max(0.0, ymin - pad) if floor_at_zero else ymin - pad, ymax + pad)


def sync_dated_output(output_dir: Path = OUTPUT_DIR, dated_output_dir: Path = DATED_OUTPUT_DIR) -> None:
    """Copy the current control-task figures and result tables into the dated folder."""
    dated_output_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.iterdir():
        if path.is_file() and path.suffix.lower() in {".png", ".svg", ".csv", ".txt"}:
            shutil.copy2(path, dated_output_dir / path.name)
    summary_path = ROOT / "control_v4_analysis_methods_summary.txt"
    if summary_path.exists():
        shutil.copy2(summary_path, dated_output_dir / summary_path.name)


def _panel_ylim_with_stats_band(*arrays: np.ndarray, floor_at_zero: bool = False) -> Tuple[float, float]:
    """Return y limits with a reserved top band for stats labels."""
    ymin, ymax = _panel_ylim(*arrays, floor_at_zero=floor_at_zero)
    span = ymax - ymin
    top_pad = 0.85 * span if span > 0 else max(abs(ymax) * 0.85, 1.0)
    return ymin, ymax + top_pad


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


def _control_metric_base_label(label: str) -> Optional[str]:
    for suffix in (f" - {CONTROL_XTICK_LABELS[0]}", f" - {CONTROL_XTICK_LABELS[1]}"):
        if label.endswith(suffix):
            return label[: -len(suffix)]
    return None


def _plot_mep_group_columns(
    output_path: Path,
    columns: Sequence[Tuple[str, ...]],
    title: str,
    share_control_np_p_ylim: bool = False,
    footer_note: str = "",
    ncols: int = 4,
) -> None:
    if not columns:
        raise ValueError("No MEP group columns found")
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.3 * nrows))
    axes_arr = np.asarray(axes).reshape(-1)
    rng = np.random.default_rng(12345)
    pos_color = "#9CC7F3"
    neg_color = "#F2A7A7"
    oc_color = "#BDBDBD"
    shared_ylim_groups: Dict[str, List[Tuple[object, List[np.ndarray]]]] = {}

    for ax, column in zip(axes_arr, columns):
        label = str(column[0])
        if len(column) > 3 and isinstance(column[-1], str) and column[-1] == "gender_count":
            pos_counts = np.asarray(column[1], dtype=float)
            neg_counts = np.asarray(column[2], dtype=float)
            oc_counts = np.asarray(column[3], dtype=float) if len(column) > 4 else None
            count_arrays = [pos_counts, neg_counts] + ([oc_counts] if oc_counts is not None else [])
            x = np.arange(len(count_arrays))
            width = 0.34
            female_counts = [counts[0] for counts in count_arrays]
            male_counts = [counts[1] for counts in count_arrays]
            bars_f = ax.bar(x - width / 2, female_counts, width, label="Female", color="#D7B5E8", edgecolor="black", linewidth=0.6)
            bars_m = ax.bar(x + width / 2, male_counts, width, label="Male", color="#8FD3C7", edgecolor="black", linewidth=0.6)
            for bars in (bars_f, bars_m):
                for bar in bars:
                    height = float(bar.get_height())
                    ax.text(bar.get_x() + bar.get_width() / 2, height + 0.15, f"{int(height)}", ha="center", va="bottom", fontsize=8)
            ax.set_title(label, fontsize=9)
            ax.set_xticks(x)
            tick_labels = [f"MEP+ n={int(np.sum(pos_counts))}", f"MEP- n={int(np.sum(neg_counts))}"]
            if oc_counts is not None:
                tick_labels.append(f"OC n={int(np.sum(oc_counts))}")
            ax.set_xticklabels(tick_labels)
            ax.set_ylabel("Number of participants")
            ax.set_ylim(0, max(female_counts + male_counts + [1]) + 5.0)
            stats_text = _format_gender_balance_p_value(pos_counts, neg_counts)
            if oc_counts is not None:
                stats_text = f"{stats_text}\n{_format_gender_balance_chi2_p_value(pos_counts, neg_counts, oc_counts)}"
            ax.text(
                0.5,
                0.96,
                stats_text,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.6,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#BDBDBD", "alpha": 0.9},
            )
            ax.legend(frameon=False, fontsize=8, loc="upper right")
            ax.grid(True, axis="y", alpha=0.25)
            continue
        pos_vals = np.asarray(column[1], dtype=float)
        neg_vals = np.asarray(column[2], dtype=float)
        oc_vals = np.asarray(column[3], dtype=float) if len(column) > 3 else None
        data = [pos_vals, neg_vals] + ([oc_vals] if oc_vals is not None else [])
        positions = list(range(1, len(data) + 1))
        box = ax.boxplot(data, positions=positions, widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], [pos_color, neg_color, oc_color]):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for idx, vals in zip(positions, data):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), idx) + jitter, vals, s=18, alpha=0.45, color="#2E4057", linewidths=0)
            mean = float(np.nanmean(vals))
            std = float(np.nanstd(vals))
            ax.errorbar(idx, mean, std, fmt="D", color="black", ecolor="black", capsize=5, markersize=7, linewidth=1.4, markerfacecolor="white", markeredgewidth=1.4)

        ymin, ymax = _panel_ylim(*data)
        ax.set_ylim(ymin, ymax)
        ax.set_title(label, fontsize=9, pad=50)
        ax.set_xticks(positions)
        tick_labels = [f"MEP+ n={len(pos_vals)}", f"MEP- n={len(neg_vals)}"]
        if oc_vals is not None:
            base_label = _control_metric_base_label(label)
            if base_label is None:
                tick_labels.append(f"OC n={len(oc_vals)}")
            else:
                oc_side_label = "D" if label.endswith(f" - {CONTROL_XTICK_LABELS[0]}") else "ND"
                tick_labels.append(f"OC {oc_side_label} n={len(oc_vals)}")
        ax.set_xticklabels(tick_labels)
        primary_stats = _format_group_p_value(data)
        posthoc_stats = ""
        if oc_vals is not None:
            posthoc_stats = _format_posthoc_summary(["MEP+", "MEP-", "OC"], data)
        _add_stats_above_axis(ax, primary_stats, posthoc_stats, fontsize=6.4)
        ax.grid(True, axis="y", alpha=0.25)
        if share_control_np_p_ylim:
            base_label = _control_metric_base_label(label)
            if base_label is not None:
                shared_ylim_groups.setdefault(base_label, []).append((ax, data))

    for grouped_panels in shared_ylim_groups.values():
        arrays: List[np.ndarray] = []
        for _, panel_arrays in grouped_panels:
            arrays.extend(panel_arrays)
        ylim = _panel_ylim(*arrays)
        for ax, _ in grouped_panels:
            ax.set_ylim(*ylim)

    for ax in axes_arr[len(columns):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=15)
    if footer_note:
        fig.text(0.5, 0.01, footer_note, ha="center", fontsize=8.8)
    bottom = 0.05 if footer_note else 0.0
    fig.tight_layout(rect=[0, bottom, 1, 0.965], h_pad=4.8, w_pad=1.2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_expstroke_group_differences(output_path: Path, csv_path: Path = CSV_PATH, reached_only: bool = False, include_control_metrics: bool = True) -> None:
    """Plot MEP-positive vs MEP-negative distributions for clinical columns and optional control metrics."""
    columns = load_gender_count_column(csv_path, include_older_controls=reached_only) + load_numeric_clinical_columns(csv_path, include_older_controls=reached_only)
    if include_control_metrics:
        columns = columns + load_control_metric_group_columns(reached_only=reached_only)
    title_suffix = " with reached-only control metrics" if reached_only and include_control_metrics else ""
    _plot_mep_group_columns(output_path, columns, f"ExpStroke clinical variables by MEP group{title_suffix}")


def plot_selected_clinical_mep_group_differences(output_path: Path, csv_path: Path = CSV_PATH) -> None:
    """Plot selected clinical measures as MEP-positive vs MEP-negative distributions."""
    columns = load_selected_clinical_mep_columns(csv_path, include_older_controls=True)
    columns_by_label = {str(column[0]): column for column in columns}
    primary_labels = ["FM-UE P", "MAS P ordinal", "Shoulder Abd P/NP (%)", "Elbow Flexion P/NP (%)"]
    primary_columns = [columns_by_label[label] for label in primary_labels if label in columns_by_label]
    note = "Stats: Mann-Whitney U for MEP+ vs MEP- panels. MAS ordinal: 0=0, 1=1, 1+=1, 2=2, 3=3. Stars: * p<0.05, ** p<0.01, *** p<0.001."
    _plot_mep_group_columns(output_path, primary_columns, "Selected clinical metrics by MEP group", footer_note=note, ncols=2)

    moca_column = columns_by_label.get("MOCA")
    if moca_column is not None:
        moca_note = "Stats: Kruskal-Wallis with Dunn-Holm post-hoc when OC is shown. Stars: * p<0.05, ** p<0.01, *** p<0.001."
        _plot_mep_group_columns(
            output_path.with_name(f"{output_path.stem}_moca{output_path.suffix}"),
            [moca_column],
            "MOCA by MEP group",
            footer_note=moca_note,
            ncols=1,
        )


def plot_age_moca_max_velocity_slide(output_path: Path, csv_path: Path = CSV_PATH, reached_only: bool = True) -> None:
    """Plot Age, MOCA, and P-side max velocity in one presentation slide."""
    clinical_by_label = {
        str(column[0]): column
        for column in load_numeric_clinical_columns(csv_path, include_older_controls=True)
    }
    control_columns = load_control_side_mep_pc_columns(reached_only=reached_only)
    max_velocity = next(
        (
            ("Max tangential velocity - P", pos_vals, neg_vals, oc_vals)
            for side_label, metric_label, pos_vals, neg_vals, oc_vals in control_columns
            if side_label == "P" and metric_label == "Max tangential velocity"
        ),
        None,
    )
    columns: List[Tuple[object, ...]] = []
    for label in ("Age", "MOCA"):
        column = clinical_by_label.get(label)
        if column is not None:
            columns.append(column)
    if max_velocity is not None:
        columns.append(max_velocity)
    note = "Stats: Kruskal-Wallis with Dunn-Holm post-hoc. Max velocity uses reached-only P control-task trials. Stars: * p<0.05, ** p<0.01, *** p<0.001."
    _plot_mep_group_columns(output_path, columns, "Age, MOCA, and max velocity by group", footer_note=note, ncols=3)


def _trajectory_after_onset(xy: np.ndarray, onset: float) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2:
        return np.array([], dtype=float)
    onset_idx = max(0, int(onset)) if np.isfinite(onset) else 0
    if onset_idx >= len(xy):
        return np.array([], dtype=float)
    segment = xy[onset_idx:, :2]
    return segment[np.isfinite(segment).all(axis=1)]


def _metric_schematic_demo_trial() -> Dict[str, object]:
    t = np.linspace(0.0, 1.0, 180)
    target = np.array([0.0, 1.0], dtype=float)
    x = 0.16 * np.sin(np.pi * t) * (1.0 - t) ** 0.45
    y = 3.0 * t**2 - 2.0 * t**3
    curve = np.column_stack([x, y])
    straight = np.column_stack([np.zeros_like(t), t])
    return {
        "subject": "schematic",
        "session": "",
        "trial": -1,
        "target": target,
        "straight": straight,
        "curve": curve,
        "c_curve": curve,
        "c_target": target,
        "time": t,
        "is_schematic": True,
        "endpoint_theta": 0.0,
        "sparc": float("nan"),
        "amd2": float("nan"),
    }


def _normalized_trajectory(segment: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    segment = np.asarray(segment, dtype=float)
    target = np.asarray(target, dtype=float).reshape(-1)
    if segment.ndim != 2 or segment.shape[1] < 2 or target.size < 2:
        return np.array([], dtype=float), np.array([0.0, 1.0], dtype=float)
    target_dist = float(np.linalg.norm(target[:2]))
    if target_dist <= 1e-9:
        target_dist = 1.0
    return segment[:, :2] / target_dist, target[:2] / target_dist


def _find_real_metric_demo_trial() -> Dict[str, object]:
    preferred_subjects = ["ID023", "ID048", "ID050", "ID024", "ID025", "ID032", "ID033"]
    candidates = preferred_subjects + [sid for sid in OC_SUBJECTS + CS_SUBJECTS if sid not in preferred_subjects]
    best: Optional[Dict[str, object]] = None
    best_score = float("inf")
    for sid in candidates:
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        for session in get_control_sessions(sid):
            session_data = get_session_data(payload, session)
            c_traj = session_data.get("C", [])
            cr_traj = session_data.get("Cr", [])
            times = session_data.get("time", [])
            onsets = session_data.get("imoveonset", [])
            targets = session_data.get("targetRel", [])
            if not isinstance(c_traj, list) or not isinstance(cr_traj, list) or not isinstance(targets, np.ndarray):
                continue
            reached = compute_reached_trial_mask(payload, session)
            endpoint_series = compute_endpoint_angular_deviation_trial_series(payload, session)
            sparc_series = compute_sparc_trials(payload, session)
            amd2_series = compute_amd2_trials(payload, session)
            for tr in range(1, min(len(c_traj), len(cr_traj), len(targets), reached.size)):
                if not reached[tr] or tr >= len(times) or times[tr] is None:
                    continue
                if isinstance(onsets, np.ndarray):
                    if tr >= len(onsets):
                        continue
                    onset = onsets[tr]
                elif isinstance(onsets, list):
                    if tr >= len(onsets):
                        continue
                    onset = onsets[tr]
                else:
                    continue
                if not np.isfinite(onset):
                    continue
                c_seg = _trajectory_after_onset(c_traj[tr], onset)
                cr_seg = _trajectory_after_onset(cr_traj[tr], onset)
                if c_seg.shape[0] < 20 or cr_seg.shape[0] < 20:
                    continue
                end_theta = endpoint_series[tr] if tr < endpoint_series.size else np.nan
                sparc = sparc_series[tr] if tr < sparc_series.size else np.nan
                amd2 = amd2_series[tr] if tr < amd2_series.size else np.nan
                if not (np.isfinite(end_theta) and np.isfinite(sparc) and np.isfinite(amd2)):
                    continue
                c_norm, c_target = _normalized_trajectory(c_seg, targets[tr])
                cr_target = _rotated_target_from_target_rel(targets[tr])
                cr_norm, cr_target_norm = _normalized_trajectory(cr_seg, cr_target)
                if c_norm.size == 0 or cr_norm.size == 0:
                    continue
                endpoint_error = float(np.linalg.norm(cr_norm[-1, :2] - cr_target_norm[:2]))
                max_y = float(np.nanmax(cr_norm[:, 1]))
                max_abs_x = float(np.nanmax(np.abs(cr_norm[:, 0])))
                if endpoint_error > 0.12 or max_y > 1.18 or max_abs_x > 0.28:
                    continue
                score = (
                    abs(float(end_theta) - 3.0)
                    + 20.0 * endpoint_error
                    + 10.0 * max(0.0, max_y - 1.05)
                    + 5.0 * max(0.0, max_abs_x - 0.18)
                    + 0.02 * abs(float(amd2) - 8.0)
                )
                if score < best_score:
                    straight = np.column_stack([
                        np.linspace(0.0, cr_target_norm[0], cr_norm.shape[0]),
                        np.linspace(0.0, cr_target_norm[1], cr_norm.shape[0]),
                    ])
                    best_score = score
                    best = {
                        "subject": sid,
                        "session": session,
                        "trial": tr,
                        "target": cr_target_norm,
                        "straight": straight,
        "curve": cr_norm,
        "c_curve": c_norm,
        "c_target": c_target,
        "time": np.linspace(0.0, 1.0, c_norm.shape[0]),
        "is_schematic": False,
        "endpoint_theta": float(end_theta),
        "sparc": float(sparc),
        "amd2": float(amd2),
                    }
    if best is None:
        raise ValueError("Could not find a real reached trial with valid metrics for the methods figure")
    return best


def _draw_reach_axes(ax: plt.Axes, target: np.ndarray) -> None:
    target_distance = max(float(np.linalg.norm(target[:2])), 1.0)
    start_target_radius = (TASK_START_TARGET_RADIUS_CM / TASK_TARGET_DISTANCE_CM) * target_distance
    cursor_radius = (TASK_CURSOR_RADIUS_CM / TASK_TARGET_DISTANCE_CM) * target_distance
    endpoint_zone_radius = (100.0 * ENDPOINT_TARGET_RADIUS_M / TASK_TARGET_DISTANCE_CM) * target_distance
    ax.axhline(0, color="#D9DEE8", linewidth=0.8)
    ax.axvline(0, color="#D9DEE8", linewidth=0.8)
    start_circle = plt.Circle((0, 0), start_target_radius, facecolor="#F1F5F9", edgecolor="#2E4057", linewidth=1.2)
    target_circle = plt.Circle(target, start_target_radius, facecolor="#E8F2EA", edgecolor="#4F8F5B", linewidth=1.4)
    endpoint_zone = plt.Circle(target, endpoint_zone_radius, facecolor="none", edgecolor="#4F8F5B", linewidth=1.1, linestyle=":")
    cursor_circle = plt.Circle((0, 0), cursor_radius, facecolor="#2E4057", edgecolor="white", linewidth=0.8, zorder=6)
    ax.add_patch(start_circle)
    ax.add_patch(endpoint_zone)
    ax.add_patch(target_circle)
    ax.add_patch(cursor_circle)
    ax.scatter([target[0]], [target[1]], s=24, color="#4F8F5B", zorder=5)
    ax.set_xlim(-0.36, 0.36)
    ax.set_ylim(-0.32, 1.25)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_angle_arc(
    ax: plt.Axes,
    center: np.ndarray,
    angle_a: float,
    angle_b: float,
    radius: float,
    color: str,
    label: str,
    label_offset: Tuple[float, float],
) -> None:
    delta = (angle_b - angle_a + np.pi) % (2.0 * np.pi) - np.pi
    arc_angles = np.linspace(angle_a, angle_a + delta, 48)
    arc_xy = np.column_stack([
        center[0] + radius * np.cos(arc_angles),
        center[1] + radius * np.sin(arc_angles),
    ])
    ax.plot(arc_xy[:, 0], arc_xy[:, 1], color=color, linewidth=2.2)
    label_xy = arc_xy[len(arc_xy) // 2]
    ax.text(label_xy[0] + label_offset[0], label_xy[1] + label_offset[1], label, color=color, fontsize=9)


def _draw_dimension_arrow(
    ax: plt.Axes,
    start: Tuple[float, float],
    end: Tuple[float, float],
    label: str,
    text_offset: Tuple[float, float] = (0.0, 0.0),
    color: str = "#2E4057",
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "<->", "color": color, "linewidth": 1.2, "shrinkA": 0, "shrinkB": 0},
    )
    mid = ((start[0] + end[0]) / 2.0 + text_offset[0], (start[1] + end[1]) / 2.0 + text_offset[1])
    ax.text(
        mid[0],
        mid[1],
        label,
        ha="center",
        va="center",
        fontsize=8.5,
        color=color,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.4},
    )


def _draw_reach_box(ax: plt.Axes, x: float, y: float, width: float, height: float, depth: float, color: str, label: str) -> None:
    front = np.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])
    offset = np.array([depth, depth * 0.52])
    back = front + offset
    faces = [
        front,
        back,
        np.array([front[0], front[1], back[1], back[0]]),
        np.array([front[1], front[2], back[2], back[1]]),
        np.array([front[2], front[3], back[3], back[2]]),
        np.array([front[3], front[0], back[0], back[3]]),
    ]
    for face in faces:
        ax.add_patch(plt.Polygon(face, closed=True, facecolor=color, edgecolor="#2E4057", linewidth=1.0, alpha=0.20))
    for face in faces:
        ax.add_patch(plt.Polygon(face, closed=True, fill=False, edgecolor="#2E4057", linewidth=0.9, alpha=0.8))
    ax.plot([x + width / 2.0, x + width / 2.0 + depth], [y, y + depth * 0.52], color="#2E4057", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.plot([x + width / 2.0, x + width / 2.0 + depth], [y + height, y + height + depth * 0.52], color="#2E4057", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.text(x + width / 2.0 + depth * 0.45, y + height + depth * 0.74, label, ha="center", va="bottom", fontsize=10, weight="bold", color="#2E4057")


def plot_experiment_setup_from_pdf(output_path: Path) -> None:
    """Create a clean setup schematic based on VR Reaching Task.pdf."""
    dark = "#2E4057"
    green = "#54A24B"
    blue = "#4C78A8"
    red = "#E45756"
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))

    ax = axes[0]
    ax.set_title("Control task", fontsize=15, weight="bold", pad=12)
    target_distance = TASK_TARGET_DISTANCE_CM
    circle_radius = TASK_START_TARGET_RADIUS_CM
    cursor_radius = TASK_CURSOR_RADIUS_CM
    target_angles = [180, 135, 90, 45, 0]
    ax.add_patch(plt.Circle((0, 0), circle_radius, facecolor="#F1F5F9", edgecolor=dark, linewidth=1.4))
    ax.add_patch(plt.Circle((0, 0), cursor_radius, facecolor=dark, edgecolor="white", linewidth=0.9, zorder=5))
    for angle in target_angles:
        rad = np.deg2rad(angle)
        pos = target_distance * np.array([np.cos(rad), np.sin(rad)])
        ax.add_patch(plt.Circle(pos, circle_radius, facecolor="#E8F2EA", edgecolor=green, linewidth=1.4))
        ax.scatter([pos[0]], [pos[1]], s=18, color=green, zorder=5)
        label_offset = 1.75 * np.array([np.cos(rad), np.sin(rad)])
        if angle == 90:
            label_offset += np.array([0.0, 0.45])
        if angle == 180:
            label_offset += np.array([-0.95, 0.95])
        ax.text(pos[0] + label_offset[0], pos[1] + label_offset[1], f"{angle} deg", ha="center", va="center", fontsize=8.5, color=dark)
    ax.plot([0, 0], [0, target_distance], color=green, linestyle="--", linewidth=2.0)
    _draw_dimension_arrow(ax, (-1.45, 0), (-1.45, target_distance), "10 cm", text_offset=(-0.45, 0.0), color=dark)
    _draw_dimension_arrow(ax, (0, -0.95), (circle_radius, -0.95), "1 cm radius", text_offset=(1.75, -0.10), color=dark)
    ax.set_xlim(-12.5, 12.5)
    ax.set_ylim(-4.0, 13.5)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    ax = axes[1]
    ax.set_title("Reach task", fontsize=15, weight="bold", pad=12)
    ax.axis("off")
    _draw_reach_box(ax, -4.8, 0.0, 3.1, 8.1, 0.75, green, "inside box")
    _draw_reach_box(ax, 1.0, 0.0, 3.1, 8.1, 0.75, red, "outside box")
    for x0, cursor_y, cursor_x in [(-4.8, 1.35, -3.48), (1.0, 5.45, 5.0)]:
        ax.add_patch(plt.Rectangle((x0 + 0.18, cursor_y + 0.22), 3.35, 0.42, facecolor="#9CA3AF", edgecolor=dark, linewidth=0.8, alpha=0.55))
        ax.add_patch(plt.Circle((x0 + 1.55, 0.75), 0.40, facecolor="#DFF7F4", edgecolor="#00A7A7", linewidth=1.2))
        ax.scatter([cursor_x], [cursor_y], s=55, color="black", zorder=6)
    ax.annotate("", xy=(0.78, 4.3), xytext=(0.12, 4.3), arrowprops={"arrowstyle": "->", "color": dark, "linewidth": 1.6})
    ax.text(0.45, 4.62, "or", ha="center", va="bottom", fontsize=10, color=dark)
    _draw_dimension_arrow(ax, (-4.8, -0.58), (-1.7, -0.58), "x: 4 cm + 4 cm", text_offset=(0.0, -0.22), color=dark)
    _draw_dimension_arrow(ax, (-5.35, 0.0), (-5.35, 8.1), "z", text_offset=(-0.35, 0.0), color=dark)
    _draw_dimension_arrow(ax, (-1.25, -0.22), (-0.50, 0.17), "y: 2 cm + 2 cm", text_offset=(0.80, -0.50), color=dark)
    ax.text(-5.92, 8.65, "vertical reach\ndirection", fontsize=9, color=blue, ha="left", va="top")
    ax.annotate("", xy=(-5.60, 7.9), xytext=(-5.60, 1.2), arrowprops={"arrowstyle": "->", "color": blue, "linewidth": 2.4})
    ax.set_xlim(-6.2, 8.3)
    ax.set_ylim(-1.2, 9.6)

    fig.suptitle("VR task setup", fontsize=18, weight="bold", y=0.97)
    fig.text(
        0.25,
        0.105,
        "Control task\nHold cursor in start for 1 s; target appears; 3 s timeout.\nTrial ends at target edge/inside; 10 trials per target; 75 ms sampling.",
        ha="center",
        va="center",
        fontsize=8.6,
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "#D8DEE9", "alpha": 0.96, "pad": 5},
    )
    fig.text(
        0.74,
        0.105,
        "Reach task\nMove upward as far as possible while staying in the box.\nGreen = inside, red = outside; with/without support; 8 trials per condition.",
        ha="center",
        va="center",
        fontsize=8.6,
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "#D8DEE9", "alpha": 0.96, "pad": 5},
    )
    fig.text(
        0.5,
        0.024,
        "Schematic redrawn from VR Reaching Task.pdf; dimensions are shown where specified in the task notes.",
        ha="center",
        fontsize=9,
        color=dark,
    )
    fig.tight_layout(rect=[0, 0.16, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_metric_method_explanations(output_path: Path, use_real_trial: bool = True) -> None:
    """Create a schematic methods slide for the main control-task kinematic metrics."""
    demo = _find_real_metric_demo_trial() if use_real_trial else _metric_schematic_demo_trial()
    trajectory_demo = _metric_schematic_demo_trial()
    target = np.asarray(trajectory_demo["target"], dtype=float)
    straight = np.asarray(trajectory_demo["straight"], dtype=float)
    curve = np.asarray(trajectory_demo["curve"], dtype=float)
    display_dist_to_target = np.linalg.norm(curve[:, :2] - target[:2], axis=1)
    display_entry_candidates = np.where(display_dist_to_target <= 0.20)[0]
    display_end_idx = int(display_entry_candidates[0]) if display_entry_candidates.size else len(curve) - 1
    display_curve = curve[: display_end_idx + 1]
    if display_entry_candidates.size and display_end_idx > 3:
        entry = curve[display_end_idx]
        tangent = curve[display_end_idx] - curve[max(0, display_end_idx - 4)]
        tangent_norm = float(np.linalg.norm(tangent))
        if tangent_norm > 1e-9:
            direction = tangent / tangent_norm
            extension_end = target[:2] + np.array([0.008, -0.006]) * max(float(np.linalg.norm(target[:2])), 1.0)
            p0 = entry
            p1 = entry + 0.075 * direction
            p2 = extension_end + np.array([0.018, -0.050]) * max(float(np.linalg.norm(target[:2])), 1.0)
            p3 = extension_end
            s = np.linspace(0.0, 1.0, 24)
            u = 1.0 - s
            extension = (
                (u**3)[:, None] * p0
                + (3.0 * u**2 * s)[:, None] * p1
                + (3.0 * u * s**2)[:, None] * p2
                + (s**3)[:, None] * p3
            )
            display_curve = np.vstack([display_curve, extension[1:]])
    c_curve = np.asarray(demo["c_curve"], dtype=float)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_arr = axes.reshape(-1)
    blue = "#4C78A8"
    orange = "#F58518"
    green = "#54A24B"
    red = "#E45756"
    dark = "#2E4057"

    ax = axes_arr[0]
    _draw_reach_axes(ax, target)
    ax.plot(straight[:, 0], straight[:, 1], color=green, linewidth=2.6, linestyle="--")
    ax.plot(display_curve[:, 0], display_curve[:, 1], color=blue, linewidth=3.0)
    ax.set_title("Pathlength ratio", fontsize=13, weight="bold", pad=10)
    straight_idx = max(8, int(round(0.38 * len(straight))))
    curve_idx = max(8, int(round(0.46 * len(display_curve))))
    ax.annotate(
        "straight distance",
        xy=straight[straight_idx],
        xytext=(-0.34, 0.54),
        fontsize=8.5,
        color=green,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.4},
        arrowprops={"arrowstyle": "-", "color": green, "linewidth": 1.4},
    )
    ax.annotate(
        "actual path length",
        xy=display_curve[curve_idx],
        xytext=(0.13, 0.72),
        fontsize=8.5,
        color=blue,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.4},
        arrowprops={"arrowstyle": "-", "color": blue, "linewidth": 1.4},
    )
    ax.text(
        0.02,
        0.015,
        "sum of path segments / straight target distance",
        transform=ax.transAxes,
        fontsize=9,
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.0},
    )

    ax = axes_arr[1]
    _draw_reach_axes(ax, target)
    ax.plot(display_curve[:, 0], display_curve[:, 1], color=blue, linewidth=3.0)
    early_idx = max(2, min(len(display_curve) - 1, int(round(0.18 * len(display_curve)))))
    early = display_curve[early_idx]
    ax.plot([0, target[0]], [0, target[1]], color=green, linewidth=2.4, linestyle="--")
    ax.arrow(0, 0, early[0], early[1], width=0.006, length_includes_head=True, color=orange, alpha=0.95)
    _draw_angle_arc(
        ax,
        np.array([0.0, 0.0], dtype=float),
        np.pi / 2,
        float(np.arctan2(early[1], early[0])),
        0.12,
        red,
        "theta_init",
        (0.015, 0.012),
    )
    ax.set_title("Initial direction error", fontsize=13, weight="bold", pad=10)
    ax.text(
        0.02,
        0.015,
        "angle between target direction and early movement direction",
        transform=ax.transAxes,
        fontsize=9,
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.0},
    )

    ax = axes_arr[2]
    _draw_reach_axes(ax, target)
    ax.plot(display_curve[:, 0], display_curve[:, 1], color=blue, linewidth=3.0)
    dist_to_target = np.linalg.norm(display_curve[:, :2] - target[:2], axis=1)
    crossing_candidates = np.where(dist_to_target <= 0.20)[0]
    crossing_idx = int(crossing_candidates[0]) if crossing_candidates.size else int(np.argmin(dist_to_target))
    pre_entry_idx = max(0, crossing_idx - 4)
    entry = display_curve[crossing_idx]
    pre_entry = display_curve[pre_entry_idx]
    ax.scatter([entry[0]], [entry[1]], s=70, color=orange, zorder=6)
    ax.plot([0, target[0]], [0, target[1]], color=green, linewidth=2.4, linestyle="--")
    approach = entry - pre_entry
    approach_norm = float(np.linalg.norm(approach))
    ref_len = max(approach_norm * 2.4, 0.24)
    ax.plot(
        [entry[0], entry[0]],
        [entry[1] - 0.55 * ref_len, entry[1] + ref_len],
        color=orange,
        linewidth=2.4,
        linestyle="--",
        zorder=7,
    )
    ax.plot([pre_entry[0], entry[0]], [pre_entry[1], entry[1]], color=red, linewidth=2.6)
    if approach_norm > 1e-9:
        approach_angle = np.arctan2(approach[1], approach[0])
        arc_radius = min(0.07, max(0.035, ref_len * 0.45))
        arc = np.linspace(np.pi / 2, approach_angle, 40)
        ax.plot(pre_entry[0] + arc_radius * np.cos(arc), pre_entry[1] + arc_radius * np.sin(arc), color=red, linewidth=2.2)
    ax.text(pre_entry[0] + 0.05, pre_entry[1] + 0.07, "theta_end", color=red, fontsize=9)
    ax.set_title("Endpoint angular deviation", fontsize=13, weight="bold", pad=10)
    ax.text(
        0.5,
        -0.02,
        "angle of entry direction into\n2 cm target zone, using Cr",
        transform=ax.transAxes,
        fontsize=9,
        ha="center",
        va="top",
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.0},
    )

    ax = axes_arr[3]
    ax.axis("off")
    ax.set_title("SPARC", fontsize=13, weight="bold", pad=8)
    sparc_rows = [_sparc_demo_rows()[0], _sparc_demo_rows()[2]]
    sparc_rows[0]["color"] = blue
    sparc_rows[1]["color"] = red
    time_axes = [ax.inset_axes([0.08, 0.58, 0.38, 0.30]), ax.inset_axes([0.08, 0.16, 0.38, 0.30])]
    freq_axes = [ax.inset_axes([0.56, 0.58, 0.38, 0.30]), ax.inset_axes([0.56, 0.16, 0.38, 0.30])]
    max_speed = 1.12
    for row_idx, (row, time_ax, freq_ax) in enumerate(zip(sparc_rows, time_axes, freq_axes)):
        color = str(row["color"])
        row_time = np.asarray(row["time"], dtype=float)
        row_speed = np.asarray(row["speed"], dtype=float)
        time_ax.plot(row_time, row_speed, color=color, linewidth=2.4)
        time_ax.set_xlim(0, 1)
        time_ax.set_ylim(0, max_speed)
        time_ax.set_xticks([])
        time_ax.set_yticks([])
        time_ax.grid(True, alpha=0.16)
        time_ax.spines[["top", "right"]].set_visible(False)
        time_ax.set_ylabel("blue" if row_idx == 0 else "red", fontsize=7.5)
        if row_idx == 0:
            time_ax.set_title("Velocity - time series", fontsize=7.5, weight="bold", pad=1)

        freq, mag = _normalized_demo_spectrum(row_speed)
        freq_ax.plot(freq, mag, color=color, linewidth=2.1)
        freq_ax.set_xlim(0, 2)
        freq_ax.set_ylim(0, 1.05)
        freq_ax.grid(True, alpha=0.16)
        freq_ax.tick_params(labelsize=6.5, length=2)
        freq_ax.spines[["top", "right"]].set_visible(False)
        freq_ax.set_yticks([0, 0.5, 1.0])
        freq_ax.text(
            0.96,
            0.72,
            f"SPARC = {float(row['sparc']):.2f}",
            transform=freq_ax.transAxes,
            ha="right",
            va="center",
            fontsize=6.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.4},
        )
        if row_idx == 0:
            freq_ax.set_title("Velocity - frequency", fontsize=7.5, weight="bold", pad=1)
        else:
            time_ax.set_xlabel("time", fontsize=7.5)
            freq_ax.set_xlabel("frequency (Hz)", fontsize=7.5)
        freq_ax.set_ylabel("amp.", fontsize=7.5)

    ax = axes_arr[4]
    rng = np.random.default_rng(20260729)
    cov = np.array([[1.0, 0.35], [0.35, 0.55]])
    ref = rng.multivariate_normal([0, 0], cov, size=70)
    theta = np.linspace(0.0, 2.0 * np.pi, 220)
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    for radius, alpha in [(1.0, 0.22), (2.0, 0.15)]:
        ellipse = (eig_vecs @ (np.sqrt(eig_vals)[:, None] * radius * np.vstack([np.cos(theta), np.sin(theta)]))).T
        ax.fill(ellipse[:, 0], ellipse[:, 1], color="#BDBDBD", alpha=alpha, edgecolor="none")
    ax.scatter(ref[:, 0], ref[:, 1], s=18, color="#8C99A6", alpha=0.55, label="OC dominant-side reference")
    ax.scatter([2.45], [1.12], s=110, color=red, marker="D", label="participant trial")
    ax.arrow(0, 0, 2.25, 1.02, width=0.012, length_includes_head=True, color=red, alpha=0.85)
    ax.set_title("AMD2", fontsize=13, weight="bold")
    ax.set_xlabel("trajectory PC 1")
    ax.set_ylabel("trajectory PC 2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.text(
        0.03,
        0.05,
        "squared Mahalanobis distance in target-specific\nPCA/FPCA trajectory-score space",
        transform=ax.transAxes,
        fontsize=9,
        color=dark,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1.4},
    )

    ax = axes_arr[5]
    ax.axis("off")
    ax.text(0.02, 0.92, "How to read the metrics", fontsize=14, weight="bold", transform=ax.transAxes)
    guide = [
        ("Pathlength ratio", "1.0 is straight; larger means a less direct path."),
        ("Initial direction error", "Smaller angle means movement started toward the target."),
        ("Endpoint angular deviation", "Smaller angle means target-zone entry is closer to target direction."),
        ("SPARC", "Less negative, closer to zero means smoother movement."),
        ("AMD2", "Larger values mean trajectory shape is farther from OC reference."),
    ]
    y = 0.78
    for label, text in guide:
        ax.text(0.02, y, label, fontsize=10.5, weight="bold", color=dark, transform=ax.transAxes)
        ax.text(0.02, y - 0.06, text, fontsize=9.5, color="#4A5568", transform=ax.transAxes)
        y -= 0.16

    fig.suptitle("Control-task kinematic metrics", fontsize=18, weight="bold", y=0.98)
    note = "Schematic trajectory for explanation only; target is aligned upward as in Cr."
    scale_note = " Scale: target distance 10 cm; start/target radius 1 cm; cursor radius 0.5 cm; dotted endpoint zone radius 2 cm."
    fig.text(0.5, 0.012, note + scale_note, ha="center", fontsize=9, color=dark)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _sparc_demo_rows() -> List[Dict[str, object]]:
    t = np.linspace(0.0, 1.0, 240)
    colors = ["#4C78A8", "#F58518", "#E45756"]
    labels = ["Smoother trial", "Mildly segmented trial", "Less-smooth trial"]
    speed_rows = [
        30.0 * t**2 * (1.0 - t) ** 2,
        0.75 * np.exp(-0.5 * ((t - 0.48) / 0.16) ** 2)
        + 0.12 * np.exp(-0.5 * ((t - 0.72) / 0.075) ** 2),
        0.56 * np.exp(-0.5 * ((t - 0.30) / 0.075) ** 2)
        + 0.48 * np.exp(-0.5 * ((t - 0.55) / 0.080) ** 2)
        + 0.26 * np.exp(-0.5 * ((t - 0.77) / 0.070) ** 2),
    ]
    curves = []
    for idx, speed in enumerate(speed_rows):
        speed = speed / max(float(np.nanmax(speed)), 1e-9)
        progress = np.cumsum(speed)
        progress = (progress - progress[0]) / max(float(progress[-1] - progress[0]), 1e-9)
        lateral = [0.015, 0.035, 0.075][idx] * np.sin(np.pi * progress) + [0.0, -0.018, 0.032][idx] * np.sin(2.0 * np.pi * progress)
        trajectory = np.column_stack([lateral, progress])
        curves.append({
            "label": labels[idx],
            "color": colors[idx],
            "time": t,
            "speed": speed,
            "trajectory": trajectory,
            "sparc": _spectral_arc_length(speed, fs=float(len(t) - 1), fc=10.0),
        })
    return curves


def _normalized_demo_spectrum(speed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    speed = np.asarray(speed, dtype=float)
    nfft = int(2 ** (np.ceil(np.log2(speed.size)) + 4))
    freq = np.arange(0, nfft // 2) / nfft * 10.0
    mag = np.abs(np.fft.fft(speed, nfft))[: nfft // 2]
    peak = float(np.nanmax(mag))
    if peak > 0:
        mag = mag / peak
    return freq, mag


def plot_sparc_method_paper_style(output_path: Path) -> None:
    """Create a Fig. 1C-style SPARC explanation with trajectory, speed, and spectrum."""
    rows = _sparc_demo_rows()
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 8.2), gridspec_kw={"wspace": 0.35, "hspace": 0.42})
    target = np.array([0.0, 1.0])
    target_radius = TASK_START_TARGET_RADIUS_CM / TASK_TARGET_DISTANCE_CM
    endpoint_zone_radius = 100.0 * ENDPOINT_TARGET_RADIUS_M / TASK_TARGET_DISTANCE_CM

    for row_idx, row in enumerate(rows):
        color = str(row["color"])
        trajectory = np.asarray(row["trajectory"], dtype=float)
        speed = np.asarray(row["speed"], dtype=float)
        time = np.asarray(row["time"], dtype=float)

        traj_ax, speed_ax, spectrum_ax = axes[row_idx]
        traj_ax.set_title(str(row["label"]), fontsize=10, weight="bold", pad=3)
        traj_ax.plot([0, 0], [0, 1], color="#B8C1CC", linewidth=1.0, linestyle="--")
        for angle_deg in [0, 45, 90, 135, 180]:
            angle = np.deg2rad(angle_deg)
            traj_ax.plot([0, np.cos(angle) * 0.34], [0, np.sin(angle) * 0.34], color="#D5DAE2", linewidth=0.8)
        traj_ax.add_patch(plt.Circle((0, 0), target_radius, facecolor="#F1F5F9", edgecolor="#2E4057", linewidth=1.0))
        traj_ax.add_patch(plt.Circle(target, target_radius, facecolor="#E8F2EA", edgecolor="#4F8F5B", linewidth=1.1))
        traj_ax.add_patch(plt.Circle(target, endpoint_zone_radius, facecolor="none", edgecolor="#4F8F5B", linewidth=1.0, linestyle=":"))
        traj_ax.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=2.4)
        traj_ax.set_xlim(-0.22, 0.22)
        traj_ax.set_ylim(-0.12, 1.15)
        traj_ax.set_aspect("equal", adjustable="box")
        traj_ax.set_xticks([])
        traj_ax.set_yticks([])
        traj_ax.spines[["top", "right", "left", "bottom"]].set_visible(False)

        speed_ax.plot(time, speed, color=color, linewidth=2.5)
        speed_ax.set_xlim(0, 1)
        speed_ax.set_ylim(0, 1.12)
        if row_idx == 0:
            speed_ax.set_title("Velocity - time series", fontsize=10, weight="bold", pad=3)
        speed_ax.set_ylabel("speed", fontsize=9)
        speed_ax.set_xticklabels([])
        speed_ax.tick_params(labelsize=8)
        speed_ax.grid(True, alpha=0.18)
        speed_ax.spines[["top", "right"]].set_visible(False)

        freq, mag = _normalized_demo_spectrum(speed)
        spectrum_ax.plot(freq, mag, color=color, linewidth=2.2)
        spectrum_ax.set_xlim(0, 2)
        spectrum_ax.set_ylim(0, 1.05)
        if row_idx == 0:
            spectrum_ax.set_title("Velocity - frequency", fontsize=10, weight="bold", pad=3)
        spectrum_ax.set_ylabel("amplitude", fontsize=9)
        spectrum_ax.text(
            0.96,
            0.70,
            f"SPARC = {float(row['sparc']):.2f}",
            transform=spectrum_ax.transAxes,
            ha="right",
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2},
        )
        spectrum_ax.tick_params(labelsize=8)
        spectrum_ax.grid(True, alpha=0.18)
        spectrum_ax.spines[["top", "right"]].set_visible(False)

    axes[-1, 1].set_xlabel("time", fontsize=9)
    axes[-1, 2].set_xlabel("frequency (Hz)", fontsize=9)
    fig.suptitle("SPARC smoothness: trajectory, velocity, and frequency profiles", fontsize=16, weight="bold", y=0.98)
    fig.text(
        0.5,
        0.012,
        "Paper-style schematic inspired by Cavanagh et al. Fig. 1C; values are illustrative. Less-smooth movements show more high-frequency content and more negative SPARC.",
        ha="center",
        fontsize=9,
        color="#2E4057",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_control_metric_group_differences(output_path: Path, reached_only: bool = False) -> None:
    """Plot MEP-positive vs MEP-negative distributions for control-task metrics only."""
    columns = load_control_metric_group_columns(reached_only=reached_only, include_older_controls=True)
    title_suffix = " reached-only" if reached_only else ""
    _plot_mep_group_columns(output_path, columns, f"Control-task metrics by MEP group{title_suffix}", share_control_np_p_ylim=True)


def plot_expstroke_pnp_group_differences(output_path: Path, csv_path: Path = CSV_PATH, reached_only: bool = False, include_control_metrics: bool = True) -> None:
    """Plot paretic/non-paretic side values crossed with MEP group."""
    pairs = load_pnp_clinical_pairs(csv_path)
    control_pairs = load_control_metric_session_pairs(reached_only=reached_only) if include_control_metrics else []
    if not pairs:
        raise ValueError(f"No paired P/NP clinical columns found in {csv_path}")

    ncols = 4
    nrows = int(np.ceil((len(pairs) + len(control_pairs)) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.5 * nrows))
    axes_arr = np.asarray(axes).reshape(-1)
    rng = np.random.default_rng(23456)
    colors = {
        "pos": "#9CC7F3",
        "neg": "#F2A7A7",
    }
    pnp_positions = {
        ("pos", "P"): 1,
        ("pos", "NP"): 2,
        ("neg", "P"): 3.4,
        ("neg", "NP"): 4.4,
    }

    next_axis = 0
    for ax, (base, values) in zip(axes_arr, pairs):
        next_axis += 1
        all_vals: List[float] = []
        for group in ("pos", "neg"):
            p_vals = values[group]["P"]
            np_vals = values[group]["NP"]
            group_color = colors[group]
            for p_val, np_val in zip(p_vals, np_vals):
                ax.plot([pnp_positions[(group, "P")], pnp_positions[(group, "NP")]], [p_val, np_val], color=group_color, alpha=0.35, linewidth=0.9)
            for side, vals in (("P", p_vals), ("NP", np_vals)):
                xpos = pnp_positions[(group, side)]
                jitter = rng.normal(0, 0.04, size=len(vals))
                ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=22, color="#2E4057", alpha=0.78, linewidths=0)
                mean = float(np.nanmean(vals))
                std = float(np.nanstd(vals))
                ax.errorbar(xpos, mean, std, fmt="o", color="black", ecolor="black", capsize=4, markersize=4, linewidth=1.1)
                all_vals.extend(vals.tolist())

        pos_p = values["pos"]["P"]
        pos_np = values["pos"]["NP"]
        neg_p = values["neg"]["P"]
        neg_np = values["neg"]["NP"]
        text = (
            f"P group {_format_p_value(pos_p, neg_p)}\n"
            f"NP group {_format_p_value(pos_np, neg_np)}\n"
            f"MEP+ P-vs-NP {_format_side_p_value(pos_p, pos_np)}\n"
            f"MEP- P-vs-NP {_format_side_p_value(neg_p, neg_np)}"
        )
        ymin = float(np.nanmin(all_vals))
        ymax = float(np.nanmax(all_vals))
        span = ymax - ymin
        pad = 0.16 * span if span > 0 else max(abs(ymax) * 0.16, 1.0)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_title(base, fontsize=9)
        ax.set_xticks([1, 2, 3.4, 4.4])
        ax.set_xticklabels([f"MEP+ P\nn={len(pos_p)}", f"MEP+ NP\nn={len(pos_np)}", f"MEP- P\nn={len(neg_p)}", f"MEP- NP\nn={len(neg_np)}"], fontsize=8)
        ax.text(0.5, 0.98, text, transform=ax.transAxes, ha="center", va="top", fontsize=7)
        ax.axvline(2.7, color="#888888", linewidth=0.8, alpha=0.35)
        ax.grid(True, axis="y", alpha=0.25)

    session_positions = {
        ("pos", CONTROL_XTICK_LABELS[0]): 1,
        ("pos", CONTROL_XTICK_LABELS[1]): 2,
        ("neg", CONTROL_XTICK_LABELS[0]): 3.4,
        ("neg", CONTROL_XTICK_LABELS[1]): 4.4,
    }
    for ax, (base, values) in zip(axes_arr[next_axis:], control_pairs):
        next_axis += 1
        all_vals: List[float] = []
        for group in ("pos", "neg"):
            first_vals = values[group][CONTROL_XTICK_LABELS[0]]
            second_vals = values[group][CONTROL_XTICK_LABELS[1]]
            group_color = colors[group]
            for first_val, second_val in zip(first_vals, second_vals):
                ax.plot([session_positions[(group, CONTROL_XTICK_LABELS[0])], session_positions[(group, CONTROL_XTICK_LABELS[1])]], [first_val, second_val], color=group_color, alpha=0.35, linewidth=0.9)
            for session_label, vals in ((CONTROL_XTICK_LABELS[0], first_vals), (CONTROL_XTICK_LABELS[1], second_vals)):
                xpos = session_positions[(group, session_label)]
                jitter = rng.normal(0, 0.04, size=len(vals))
                ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=22, color="#2E4057", alpha=0.78, linewidths=0)
                mean = float(np.nanmean(vals))
                std = float(np.nanstd(vals))
                ax.errorbar(xpos, mean, std, fmt="o", color="black", ecolor="black", capsize=4, markersize=4, linewidth=1.1)
                all_vals.extend(vals.tolist())

        pos_first = values["pos"][CONTROL_XTICK_LABELS[0]]
        pos_second = values["pos"][CONTROL_XTICK_LABELS[1]]
        neg_first = values["neg"][CONTROL_XTICK_LABELS[0]]
        neg_second = values["neg"][CONTROL_XTICK_LABELS[1]]
        text = (
            f"{CONTROL_XTICK_LABELS[0]} group {_format_p_value(pos_first, neg_first)}\n"
            f"{CONTROL_XTICK_LABELS[1]} group {_format_p_value(pos_second, neg_second)}\n"
            f"MEP+ session {_format_side_p_value(pos_first, pos_second)}\n"
            f"MEP- session {_format_side_p_value(neg_first, neg_second)}"
        )
        ax.set_ylim(*_panel_ylim(np.array(all_vals, dtype=float), floor_at_zero=("SPARC" not in base)))
        ax.set_title(base, fontsize=9)
        ax.set_xticks([1, 2, 3.4, 4.4])
        ax.set_xticklabels([f"MEP+ {CONTROL_XTICK_LABELS[0]}\nn={len(pos_first)}", f"MEP+ {CONTROL_XTICK_LABELS[1]}\nn={len(pos_second)}", f"MEP- {CONTROL_XTICK_LABELS[0]}\nn={len(neg_first)}", f"MEP- {CONTROL_XTICK_LABELS[1]}\nn={len(neg_second)}"], fontsize=8)
        ax.text(0.5, 0.98, text, transform=ax.transAxes, ha="center", va="top", fontsize=7)
        ax.axvline(2.7, color="#888888", linewidth=0.8, alpha=0.35)
        ax.grid(True, axis="y", alpha=0.25)

    for ax in axes_arr[next_axis:]:
        ax.axis("off")

    title_suffix = " with reached-only control metrics" if reached_only and include_control_metrics else ""
    fig.suptitle(f"Paretic/non-paretic variables by MEP group{title_suffix}", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_control_metric_session_pair_differences(output_path: Path, reached_only: bool = False, include_older_controls: bool = True) -> None:
    """Plot control-task NP/P session pairs by MEP group, optionally with older controls."""
    control_pairs = load_control_metric_session_pairs(reached_only=reached_only, include_older_controls=include_older_controls)
    if not control_pairs:
        raise ValueError("No paired control-task metric columns found")

    ncols = 3
    nrows = int(np.ceil(len(control_pairs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.7 * ncols, 3.8 * nrows))
    axes_arr = np.asarray(axes).reshape(-1)
    rng = np.random.default_rng(34567)
    colors = {
        "pos": "#9CC7F3",
        "neg": "#F2A7A7",
        "older_control": "#BDBDBD",
    }
    groups = [("pos", "MEP+", ("NP", "P")), ("neg", "MEP-", ("NP", "P"))]
    if include_older_controls:
        groups.append(("older_control", "Older", ("D", "ND")))
    positions: Dict[Tuple[str, str], float] = {}
    for group_idx, (group, _, side_labels) in enumerate(groups):
        base = 1.0 + group_idx * 2.4
        positions[(group, side_labels[0])] = base
        positions[(group, side_labels[1])] = base + 1.0

    for ax, (base, values) in zip(axes_arr, control_pairs):
        all_vals: List[float] = []
        text_lines: List[str] = []
        pos_first = values["pos"][CONTROL_XTICK_LABELS[0]]
        pos_second = values["pos"][CONTROL_XTICK_LABELS[1]]
        neg_first = values["neg"][CONTROL_XTICK_LABELS[0]]
        neg_second = values["neg"][CONTROL_XTICK_LABELS[1]]
        text_lines.extend([
            f"{CONTROL_XTICK_LABELS[0]} group {_format_p_value(pos_first, neg_first)}",
            f"{CONTROL_XTICK_LABELS[1]} group {_format_p_value(pos_second, neg_second)}",
            f"MEP+ {_format_side_p_value(pos_first, pos_second)}",
            f"MEP- {_format_side_p_value(neg_first, neg_second)}",
        ])

        for group, group_label, side_labels in groups:
            first_vals = values[group][CONTROL_XTICK_LABELS[0]]
            second_vals = values[group][CONTROL_XTICK_LABELS[1]]
            if group == "older_control":
                text_lines.append(f"Older {_format_side_p_value(first_vals, second_vals)}")
            group_color = colors[group]
            for first_val, second_val in zip(first_vals, second_vals):
                ax.plot([positions[(group, side_labels[0])], positions[(group, side_labels[1])]], [first_val, second_val], color=group_color, alpha=0.35, linewidth=0.9)
            for side_label, vals in ((side_labels[0], first_vals), (side_labels[1], second_vals)):
                xpos = positions[(group, side_label)]
                jitter = rng.normal(0, 0.04, size=len(vals))
                ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=22, color="#2E4057", alpha=0.78, linewidths=0)
                ax.errorbar(xpos, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="o", color="black", ecolor="black", capsize=4, markersize=4, linewidth=1.1)
                all_vals.extend(vals.tolist())

        ax.set_ylim(*_panel_ylim(np.array(all_vals, dtype=float), floor_at_zero=("SPARC" not in base)))
        ax.set_title(base, fontsize=9)
        xticks: List[float] = []
        xticklabels: List[str] = []
        for group, group_label, side_labels in groups:
            for raw_label, side_label in zip(CONTROL_XTICK_LABELS, side_labels):
                xticks.append(positions[(group, side_label)])
                xticklabels.append(f"{group_label} {side_label}\nn={len(values[group][raw_label])}")
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels, fontsize=7)
        ax.text(0.5, 0.98, "\n".join(text_lines), transform=ax.transAxes, ha="center", va="top", fontsize=6.4)
        for xpos in [2.7, 5.1]:
            if include_older_controls or xpos < 5:
                ax.axvline(xpos, color="#888888", linewidth=0.8, alpha=0.35)
        ax.grid(True, axis="y", alpha=0.25)

    for ax in axes_arr[len(control_pairs):]:
        ax.axis("off")

    title_suffix = " reached-only" if reached_only else ""
    fig.suptitle(f"Control-task paired metrics by group{title_suffix}", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_older_control_d_nd_stats(output_path: Path, pairs: List[Tuple[str, np.ndarray, np.ndarray]]) -> None:
    """Write paired older-control D vs ND statistics used in the plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "n", "d_mean", "d_sd", "nd_mean", "nd_sd", "wilcoxon_p", "stars"])
        for label, d_vals, nd_vals in pairs:
            p_value = _paired_p_value(d_vals, nd_vals)
            writer.writerow([
                label,
                int(min(d_vals.size, nd_vals.size)),
                float(np.nanmean(d_vals)),
                float(np.nanstd(d_vals)),
                float(np.nanmean(nd_vals)),
                float(np.nanstd(nd_vals)),
                p_value if np.isfinite(p_value) else "",
                _p_stars(p_value),
            ])


def plot_older_control_d_nd_differences(output_path: Path, reached_only: bool = False) -> None:
    """Plot older-control dominant vs non-dominant control-task metrics."""
    pairs = load_older_control_d_nd_metric_pairs(reached_only=reached_only)
    if not pairs:
        raise ValueError("No older-control D/ND control-task metric pairs found")
    export_older_control_d_nd_stats(output_path.with_suffix(".csv"), pairs)

    ncols = 3
    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.7 * nrows))
    axes_arr = np.asarray(axes).reshape(-1)
    rng = np.random.default_rng(45678)
    d_color = "#8FB9A8"
    nd_color = "#D7A86E"

    for ax, (label, d_vals, nd_vals) in zip(axes_arr, pairs):
        for d_value, nd_value in zip(d_vals, nd_vals):
            ax.plot([1, 2], [d_value, nd_value], color="#777777", alpha=0.38, linewidth=0.9)
        for xpos, vals, color in ((1, d_vals, d_color), (2, nd_vals, nd_color)):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=24, alpha=0.82, color=color, edgecolor="#2E4057", linewidth=0.35)
            ax.errorbar(xpos, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="o", color="black", ecolor="black", capsize=4, markersize=4, linewidth=1.1)

        p_value = _paired_p_value(d_vals, nd_vals)
        ax.set_title(label, fontsize=9)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"D\nn={len(d_vals)}", f"ND\nn={len(nd_vals)}"])
        ax.set_ylim(*_panel_ylim(d_vals, nd_vals, floor_at_zero=("SPARC" not in label)))
        ax.text(0.5, 0.96, f"Wilcoxon p={p_value:.3g}{_p_stars(p_value)}" if np.isfinite(p_value) else "Wilcoxon p=n/a", transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)

    for ax in axes_arr[len(pairs):]:
        ax.axis("off")

    title_suffix = " reached-only" if reached_only else ""
    fig.suptitle(f"Older-control D vs ND control-task metrics{title_suffix}", fontsize=15)
    note = "Reached-only trials enter within 2 cm of the target. " if reached_only else ""
    fig.text(0.5, 0.01, f"{note}D uses the first control session; ND uses the second control session.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_control_side_mep_pc_stats(output_path: Path, columns: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "side",
            "metric",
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
        for side_label, metric_label, pos_vals, neg_vals, pc_vals in columns:
            p_value = _kruskal_p_value(pos_vals, neg_vals, pc_vals)
            writer.writerow([
                side_label,
                metric_label,
                int(pos_vals.size),
                float(np.nanmean(pos_vals)),
                float(np.nanstd(pos_vals)),
                int(neg_vals.size),
                float(np.nanmean(neg_vals)),
                float(np.nanstd(neg_vals)),
                int(pc_vals.size),
                float(np.nanmean(pc_vals)),
                float(np.nanstd(pc_vals)),
                p_value if np.isfinite(p_value) else "",
                _p_stars(p_value),
            ])


def export_control_side_mep_pc_posthoc(output_path: Path, columns: List[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["side", "metric", "test", "comparison", "z", "raw_p", "holm_p", "stars"])
        for side_label, metric_label, pos_vals, neg_vals, pc_vals in columns:
            rows = _dunn_holm_posthoc_rows(["MEP+", "MEP-", "OC"], [pos_vals, neg_vals, pc_vals])
            for row in rows:
                writer.writerow([
                    side_label,
                    metric_label,
                    "Dunn post-hoc with Holm correction",
                    row["comparison"],
                    row["z"],
                    row["raw_p"],
                    row["holm_p"],
                    row["stars"],
                ])


def plot_control_side_mep_pc_differences(output_path: Path, reached_only: bool = False) -> None:
    """Plot P and NP control-task MEP+/MEP-/OC comparisons with Kruskal-Wallis p-values."""
    columns = load_control_side_mep_pc_columns(reached_only=reached_only)
    if not columns:
        raise ValueError("No P/NP MEP/OC control-task metric columns found")
    export_control_side_mep_pc_stats(output_path.with_suffix(".csv"), columns)
    export_control_side_mep_pc_posthoc(output_path.with_name(f"{output_path.stem}_posthoc.csv"), columns)

    metric_order = ["Pathlength ratio", "Initial direction error", "Endpoint angular deviation", "Max tangential velocity", "SPARC", "AMD2"]
    by_key = {(side, metric): (pos, neg, pc) for side, metric, pos, neg, pc in columns}
    metric_ylims = {
        metric_label: _panel_ylim(
            *[
                arr
                for side_label in ("P", "NP")
                for arr in by_key.get((side_label, metric_label), (np.array([]), np.array([]), np.array([])))
            ],
            floor_at_zero=("SPARC" not in metric_label),
        )
        for metric_label in metric_order
    }
    fig, axes = plt.subplots(2, len(metric_order), figsize=(4.1 * len(metric_order), 9.3), sharex=False)
    rng = np.random.default_rng(56789)
    colors = ["#9CC7F3", "#F2A7A7", "#BDBDBD"]
    labels = ["MEP+", "MEP-", "OC"]

    for row_idx, side_label in enumerate(("P", "NP")):
        for col_idx, metric_label in enumerate(metric_order):
            ax = axes[row_idx, col_idx]
            pos_vals, neg_vals, pc_vals = by_key[(side_label, metric_label)]
            data = [pos_vals, neg_vals, pc_vals]
            box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
            for patch, color in zip(box["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
            for xpos, vals in enumerate(data, start=1):
                jitter = rng.normal(0, 0.045, size=len(vals))
                ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=18, color="#2E4057", alpha=0.45, linewidths=0)
                ax.errorbar(xpos, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="D", color="black", ecolor="black", capsize=5, markersize=7, linewidth=1.4, markerfacecolor="white", markeredgewidth=1.4)
            p_value = _kruskal_p_value(pos_vals, neg_vals, pc_vals)
            ax.set_title(metric_label, fontsize=9, pad=50)
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels([f"{label}\nn={len(vals)}" for label, vals in zip(labels, data)], fontsize=8)
            ax.set_ylim(*metric_ylims[metric_label])
            _add_stats_above_axis(
                ax,
                f"Kruskal-Wallis p={p_value:.3g}{_p_stars(p_value)}" if np.isfinite(p_value) else "Kruskal-Wallis p=n/a",
                _format_posthoc_summary(labels, data),
                fontsize=6.6,
            )
            ax.grid(True, axis="y", alpha=0.25)
            if col_idx == 0:
                ax.set_ylabel(side_label)

    title_suffix = " reached-only" if reached_only else ""
    fig.suptitle(f"P and NP control-task metrics by MEP group and OC{title_suffix}", fontsize=15)
    note = "OC is one value per older-control subject averaged across D and ND trial values."
    if reached_only:
        note = "Reached-only trials enter within 2 cm of the target. " + note
    fig.text(0.5, 0.01, note, ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93], h_pad=4.8, w_pad=1.1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_control_single_side_mep_pc_differences(
    output_path: Path,
    side_label: str,
    reached_only: bool = False,
    exclude_metrics: Sequence[str] | None = None,
    metric_order: Sequence[str] | None = None,
    show_median: bool = True,
    fig_size: Tuple[float, float] | None = None,
    panel_box_aspect: float | None = None,
    layout_rect: Tuple[float, float, float, float] | None = None,
    save_tight: bool = True,
    use_tight_layout: bool = True,
) -> None:
    """Plot one side of the control-task MEP+/MEP-/OC Kruskal-Wallis comparison."""
    side_label = side_label.upper()
    if side_label not in {"P", "NP"}:
        raise ValueError("side_label must be 'P' or 'NP'")
    columns = [column for column in load_control_side_mep_pc_columns(reached_only=reached_only) if column[0] == side_label]
    excluded = set(exclude_metrics or [])
    if excluded:
        columns = [column for column in columns if column[1] not in excluded]
    if not columns:
        raise ValueError(f"No {side_label} MEP/OC control-task metric columns found")
    export_control_side_mep_pc_stats(output_path.with_suffix(".csv"), columns)
    export_control_side_mep_pc_posthoc(output_path.with_name(f"{output_path.stem}_posthoc.csv"), columns)

    if metric_order is None:
        metric_order = ["Pathlength ratio", "Initial direction error", "Endpoint angular deviation", "Max tangential velocity", "SPARC", "AMD2"]
    metric_order = [metric for metric in metric_order if metric not in excluded]
    by_metric = {metric: (pos, neg, pc) for _, metric, pos, neg, pc in columns}
    ncols = 3
    if len(metric_order) == 4:
        ncols = 2
    nrows = int(np.ceil(len(metric_order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=fig_size or (4.1 * ncols, 4.8 * nrows))
    axes_arr = np.asarray(axes).reshape(-1)
    rng = np.random.default_rng(67890)
    colors = ["#9CC7F3", "#F2A7A7", "#BDBDBD"]
    labels = ["MEP+", "MEP-", "OC"]

    for ax, metric_label in zip(axes_arr, metric_order):
        pos_vals, neg_vals, pc_vals = by_metric[metric_label]
        data = [pos_vals, neg_vals, pc_vals]
        if panel_box_aspect is not None:
            ax.set_box_aspect(panel_box_aspect)
        box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        if not show_median:
            for median in box["medians"]:
                median.set_visible(False)
        for xpos, vals in enumerate(data, start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=18, color="#2E4057", alpha=0.45, linewidths=0)
            ax.errorbar(xpos, float(np.nanmean(vals)), float(np.nanstd(vals)), fmt="D", color="black", ecolor="black", capsize=5, markersize=7, linewidth=1.4, markerfacecolor="white", markeredgewidth=1.4)
        p_value = _kruskal_p_value(pos_vals, neg_vals, pc_vals)
        ax.set_title(metric_label, fontsize=9, pad=50)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"{label}\nn={len(vals)}" for label, vals in zip(labels, data)], fontsize=8)
        ylim = _panel_ylim(*data, floor_at_zero=("SPARC" not in metric_label))
        ax.set_ylim(*ylim)
        _add_stats_above_axis(
            ax,
            f"Kruskal-Wallis p={p_value:.3g}{_p_stars(p_value)}" if np.isfinite(p_value) else "Kruskal-Wallis p=n/a",
            _format_posthoc_summary(labels, data),
            fontsize=6.6,
        )
        ax.grid(True, axis="y", alpha=0.25)

    for ax in axes_arr[len(metric_order):]:
        ax.axis("off")

    title_suffix = " reached-only" if reached_only else ""
    fig.suptitle(f"{side_label} control-task metrics by MEP group and OC{title_suffix}", fontsize=15)
    fig.text(0.5, 0.01, "OC is one value per older-control subject averaged across D and ND trial values.", ha="center", fontsize=9)
    if use_tight_layout:
        fig.tight_layout(rect=layout_rect or [0, 0.06, 1, 0.88], h_pad=4.8, w_pad=1.1)
    else:
        fig.subplots_adjust(left=0.08, right=0.97, bottom=0.52, top=0.80, wspace=0.32, hspace=1.22)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"dpi": 200}
    if save_tight:
        save_kwargs["bbox_inches"] = "tight"
    fig.savefig(output_path, **save_kwargs)
    if output_path.suffix.lower() != ".svg":
        with plt.rc_context({"svg.fonttype": "none"}):
            svg_kwargs = {"bbox_inches": "tight"} if save_tight else {}
            fig.savefig(output_path.with_suffix(".svg"), **svg_kwargs)
    plt.close(fig)


def _format_p_with_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "n/a"
    return f"{p_value:.3g}{_p_stars(p_value)}"


def _draw_boxplot_explanation(fig: plt.Figure) -> None:
    """Add a compact boxplot anatomy key in the unused lower page area."""
    ax = fig.add_axes((0.17, 0.105, 0.66, 0.18))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    x0, x1 = 0.18, 0.34
    center = (x0 + x1) / 2
    q1, q3 = 0.32, 0.64
    low, high = 0.18, 0.82
    median_y = 0.48
    dot_y = 0.74
    color = "#9CC7F3"
    median_color = "#2F7FC1"

    ax.plot([center, center], [low, q1], color="black", lw=1.3)
    ax.plot([center, center], [q3, high], color="black", lw=1.3)
    ax.plot([x0 + 0.02, x1 - 0.02], [low, low], color="black", lw=1.3)
    ax.plot([x0 + 0.02, x1 - 0.02], [high, high], color="black", lw=1.3)
    ax.add_patch(plt.Rectangle((x0, q1), x1 - x0, q3 - q1, facecolor=color, edgecolor="black", alpha=0.55, lw=1.2))
    ax.plot([x0 + 0.015, x1 - 0.015], [median_y, median_y], color=median_color, lw=2.4, solid_capstyle="round", zorder=3)
    ax.scatter([center - 0.035, center + 0.03, center + 0.05], [dot_y, 0.40, 0.25], s=22, color="#2E4057", alpha=0.45, linewidths=0)

    arrow = dict(arrowstyle="-", color="#333333", lw=0.9, shrinkA=0, shrinkB=0)
    label_kw = dict(ha="left", va="center", fontsize=8.0)
    ax.annotate("Upper whisker cap: highest non-outlier value", xy=(center, high), xytext=(0.47, 0.84), arrowprops=arrow, **label_kw)
    ax.annotate("Top of box: 75th percentile (Q3)", xy=(x1, q3), xytext=(0.47, 0.64), arrowprops=arrow, **label_kw)
    ax.annotate("Colored horizontal line: median", xy=(x1 - 0.015, median_y), xytext=(0.47, 0.46), arrowprops=arrow, **label_kw)
    ax.annotate("Bottom of box: 25th percentile (Q1)", xy=(x1, q1), xytext=(0.47, 0.28), arrowprops=arrow, **label_kw)
    ax.annotate("Lower whisker cap: lowest non-outlier value", xy=(center, low), xytext=(0.47, 0.13), arrowprops=arrow, **label_kw)
    ax.text(0.02, 0.96, "Boxplot key", ha="left", va="top", fontsize=10, fontweight="bold")
    ax.text(0.02, 0.02, "Small colored dots show individual subjects.", ha="left", va="bottom", fontsize=8.5)


def plot_control_p_mep_oc_publication_figure(output_path: Path, include_explanation: bool = False) -> None:
    """Plot the requested P-side MEP/OC metrics as a clean plot-only figure."""
    side_label = "P"
    metric_order = ["AMD2", "Initial direction error", "Endpoint angular deviation", "SPARC"]
    columns = [column for column in load_control_side_mep_pc_columns(reached_only=False) if column[0] == side_label]
    by_metric = {metric: (pos, neg, pc) for _, metric, pos, neg, pc in columns}
    export_columns = [(side_label, metric, *by_metric[metric]) for metric in metric_order]
    export_control_side_mep_pc_stats(output_path.with_suffix(".csv"), export_columns)
    export_control_side_mep_pc_posthoc(output_path.with_name(f"{output_path.stem}_posthoc.csv"), export_columns)

    fig = plt.figure(figsize=(8.5, 11))
    fig.suptitle("P control-task metrics by MEP group and OC", fontsize=17, y=0.965)
    rng = np.random.default_rng(67890)
    colors = ["#9CC7F3", "#F2A7A7", "#BDBDBD"]
    median_colors = ["#2F7FC1", "#C95858", "#6F6F6F"]
    labels = ["MEP+", "MEP-", "OC"]
    positions = [
        (0.105, 0.690, 0.34, 0.197),
        (0.565, 0.690, 0.34, 0.197),
        (0.105, 0.420, 0.34, 0.197),
        (0.565, 0.420, 0.34, 0.197),
    ]

    for rect, metric_label in zip(positions, metric_order):
        ax = fig.add_axes(rect)
        pos_vals, neg_vals, pc_vals = by_metric[metric_label]
        data = [pos_vals, neg_vals, pc_vals]
        box = ax.boxplot(data, positions=[1, 2, 3], widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(box["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        for median in box["medians"]:
            median.set_visible(False)
        for xpos, vals in enumerate(data, start=1):
            jitter = rng.normal(0, 0.045, size=len(vals))
            ax.scatter(np.full(len(vals), xpos) + jitter, vals, s=16, color="#2E4057", alpha=0.45, linewidths=0)
            median_value = float(np.nanmedian(vals))
            ax.plot(
                [xpos - 0.22, xpos + 0.22],
                [median_value, median_value],
                color=median_colors[xpos - 1],
                linewidth=2.2,
                solid_capstyle="round",
                zorder=4,
            )
        ax.set_title(metric_label, fontsize=10, pad=5)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([f"{label}\nn={len(vals)}" for label, vals in zip(labels, data)], fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylim(*_panel_ylim(*data, floor_at_zero=("SPARC" not in metric_label)))
        ax.grid(True, axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

    if include_explanation:
        _draw_boxplot_explanation(fig)
        footer_y = 0.058
    else:
        footer_y = 0.315
    fig.text(
        0.5,
        footer_y,
        "OC: each subject is scored against a reference built from the other OC subjects (LOO), then averaged across D/ND trials.\nColored horizontal lines show group median.",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def plot_control_p_mep_oc_stats_table(output_path: Path) -> None:
    """Save Kruskal and Dunn-Holm p-values for the P-side MEP/OC plot as a separate figure."""
    side_label = "P"
    metric_order = ["AMD2", "Initial direction error", "Endpoint angular deviation", "SPARC"]
    columns = [column for column in load_control_side_mep_pc_columns(reached_only=False) if column[0] == side_label]
    by_metric = {metric: (pos, neg, pc) for _, metric, pos, neg, pc in columns}
    labels = ["MEP+", "MEP-", "OC"]
    stats_rows: List[List[str]] = []
    for metric_label in metric_order:
        pos_vals, neg_vals, pc_vals = by_metric[metric_label]
        data = [pos_vals, neg_vals, pc_vals]
        p_value = _kruskal_p_value(pos_vals, neg_vals, pc_vals)
        posthoc = {
            str(row["comparison"]): _format_p_with_stars(float(row.get("holm_p", float("nan"))))
            for row in _dunn_holm_posthoc_rows(labels, data)
        }
        stats_rows.append([
            metric_label,
            _format_p_with_stars(p_value),
            posthoc.get("MEP+ vs MEP-", "n/a"),
            posthoc.get("MEP+ vs OC", "n/a"),
            posthoc.get("MEP- vs OC", "n/a"),
        ])

    fig = plt.figure(figsize=(8.5, 4.2))
    fig.suptitle("P control-task MEP/OC statistics", fontsize=16, y=0.92)
    table_ax = fig.add_axes([0.055, 0.26, 0.89, 0.48])
    table_ax.axis("off")
    table = table_ax.table(
        cellText=stats_rows,
        colLabels=["Metric", "Kruskal", "MEP+ vs MEP-", "MEP+ vs OC", "MEP- vs OC"],
        cellLoc="center",
        loc="center",
        colWidths=[0.28, 0.16, 0.19, 0.18, 0.19],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)
    table.scale(1.0, 1.45)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#BDBDBD")
        cell.set_linewidth(0.7)
        if row == 0:
            cell.set_facecolor("#F2F2F2")
            cell.set_text_props(weight="bold")
        elif col == 0:
            cell.set_text_props(ha="left")
    fig.text(
        0.5,
        0.13,
        "Kruskal-Wallis across MEP+, MEP-, and OC. Pairwise values are Dunn-Holm adjusted p-values.",
        ha="center",
        fontsize=9,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def load_subject_payload(subject_id: str, prepro_dir: Path = PREPRO_DIR) -> Optional[Dict[str, object]]:
    """Load a preprocessed subject payload from a pickle or MATLAB .mat file if present."""
    pkl_path = prepro_dir / f"{subject_id}_con.pkl"
    if pkl_path.exists():
        with pkl_path.open("rb") as fh:
            return pickle.load(fh)
    if loadmat is not None:
        mat_path = prepro_dir / f"{subject_id}_con.mat"
        if mat_path.exists():
            return loadmat(str(mat_path))
    return None


def get_control_sessions(subject_id: str) -> Tuple[str, str]:
    """Return the two control sessions to use for summary analyses."""
    return CONTROL_SESSION_OVERRIDES.get(subject_id, ("S001", "S002"))


def get_session_metric(payload: Dict[str, object], session: str, metric_key: str, reached_only: bool = False) -> float:
    """Extract a scalar overview metric from the preprocessed payload."""
    values = _metric_values_from_payload(payload, session, metric_key, reached_only=reached_only)
    if values.size:
        return float(np.nanmean(values))
    return float("nan")


def get_session_data(payload: Dict[str, object], session: str) -> Dict[str, object]:
    """Return the trajectory/session data block for a given subject and session."""
    data = payload.get("data", {})
    if isinstance(data, dict):
        session_data = data.get(session)
        if isinstance(session_data, dict):
            return session_data
    return {}


def _target_key(target: np.ndarray) -> Optional[Tuple[float, float]]:
    target = np.asarray(target, dtype=float).reshape(-1)
    if target.size < 2 or not np.isfinite(target[:2]).all():
        return None
    return (round(float(target[0]), 6), round(float(target[1]), 6))


def _resample_trajectory_segment(xy: np.ndarray, onset: float, n_points: int = AMD2_RESAMPLE_POINTS) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(onset):
        return np.array([], dtype=float)
    onset_idx = max(0, int(onset))
    if onset_idx >= len(xy) - 2:
        return np.array([], dtype=float)
    segment = xy[onset_idx:, :2]
    segment = segment[np.isfinite(segment).all(axis=1)]
    if segment.shape[0] < 3:
        return np.array([], dtype=float)
    old_x = np.linspace(0.0, 1.0, segment.shape[0])
    new_x = np.linspace(0.0, 1.0, n_points)
    resampled = np.column_stack([
        np.interp(new_x, old_x, segment[:, 0]),
        np.interp(new_x, old_x, segment[:, 1]),
    ])
    return (resampled - resampled[0]).reshape(-1)


def _session_amd2_vectors(payload: Dict[str, object], session: str) -> List[Tuple[int, Tuple[float, float], np.ndarray]]:
    session_data = get_session_data(payload, session)
    trajectories = session_data.get("C", [])
    onsets = session_data.get("imoveonset", [])
    targets = session_data.get("targetRel", [])
    if not isinstance(trajectories, list) or not isinstance(targets, np.ndarray):
        return []
    rows: List[Tuple[int, Tuple[float, float], np.ndarray]] = []
    for tr, xy in enumerate(trajectories):
        if tr == 0 or xy is None or not isinstance(xy, np.ndarray) or tr >= len(targets):
            continue
        if isinstance(onsets, np.ndarray):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        elif isinstance(onsets, list):
            if tr >= len(onsets):
                continue
            onset = onsets[tr]
        else:
            continue
        key = _target_key(targets[tr])
        vector = _resample_trajectory_segment(xy, onset)
        if key is not None and vector.size:
            rows.append((tr, key, vector))
    return rows


def _fit_amd2_fpca_model(matrix: np.ndarray) -> Optional[Dict[str, np.ndarray]]:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 2:
        return None
    feature_mean = np.nanmean(matrix, axis=0)
    centered = matrix - feature_mean
    if not np.isfinite(centered).all():
        return None
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size == 0:
        return None
    eigenvalues = (singular_values**2) / max(matrix.shape[0] - 1, 1)
    positive = eigenvalues > 1e-12
    if not np.any(positive):
        return None
    eigenvalues = eigenvalues[positive]
    components = vt[positive]
    cumulative = np.cumsum(eigenvalues) / float(np.sum(eigenvalues))
    n_components = int(np.searchsorted(cumulative, AMD2_FPCA_VARIANCE) + 1)
    n_components = max(1, min(n_components, components.shape[0], matrix.shape[0] - 1))
    components = components[:n_components]
    scores = centered @ components.T
    score_mean = np.nanmean(scores, axis=0)
    if n_components == 1:
        cov = np.array([[float(np.nanvar(scores[:, 0], ddof=1))]], dtype=float)
    else:
        cov = np.cov(scores, rowvar=False)
    cov = np.atleast_2d(cov)
    ridge = AMD2_RIDGE * max(float(np.nanmean(np.diag(cov))), 1.0)
    inv_cov = np.linalg.pinv(cov + np.eye(cov.shape[0]) * ridge)
    return {
        "feature_mean": feature_mean,
        "components": components,
        "score_mean": score_mean,
        "inv_cov": inv_cov,
        "explained_variance": np.array([float(cumulative[n_components - 1])], dtype=float),
        "n_components": np.array([float(n_components)], dtype=float),
    }


def build_amd2_reference_models(
    exclude_subject: Optional[str] = None,
) -> Dict[Tuple[float, float], Dict[str, np.ndarray]]:
    """Build target-specific OC FPCA-score reference models for AMD2.

    When ``exclude_subject`` is an OC subject, all of that subject's trials are
    left out before fitting the reference model. This keeps the validation
    subject independent of the OC reference used to score it.
    """
    excluded = normalize_subject_id(exclude_subject or "")
    reference_vectors: Dict[Tuple[float, float], List[np.ndarray]] = {}
    for sid in OC_SUBJECTS:
        if excluded and sid == excluded:
            continue
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        d_session = get_control_sessions(sid)[0]
        for _, key, vector in _session_amd2_vectors(payload, d_session):
            reference_vectors.setdefault(key, []).append(vector)

    models: Dict[Tuple[float, float], Dict[str, np.ndarray]] = {}
    for key, vectors in reference_vectors.items():
        model = _fit_amd2_fpca_model(np.vstack(vectors))
        if model is not None:
            models[key] = model
    return models


_AMD2_REFERENCE_MODELS: Optional[Dict[Tuple[float, float], Dict[str, np.ndarray]]] = None
_AMD2_LOO_REFERENCE_MODELS: Dict[str, Dict[Tuple[float, float], Dict[str, np.ndarray]]] = {}


def get_amd2_reference_models(
    exclude_subject: Optional[str] = None,
) -> Dict[Tuple[float, float], Dict[str, np.ndarray]]:
    excluded = normalize_subject_id(exclude_subject or "")
    global _AMD2_REFERENCE_MODELS
    if excluded in OC_SUBJECTS:
        if excluded not in _AMD2_LOO_REFERENCE_MODELS:
            _AMD2_LOO_REFERENCE_MODELS[excluded] = build_amd2_reference_models(excluded)
        return _AMD2_LOO_REFERENCE_MODELS[excluded]
    if _AMD2_REFERENCE_MODELS is None:
        _AMD2_REFERENCE_MODELS = build_amd2_reference_models()
    return _AMD2_REFERENCE_MODELS


def compute_amd2_trials(payload: Dict[str, object], session: str) -> np.ndarray:
    source_subject = normalize_subject_id(get_source_subject(payload))
    # OC validation is leave-one-subject-out; stroke subjects use the full OC
    # reference because they are not part of the reference population.
    models = get_amd2_reference_models(source_subject if source_subject in OC_SUBJECTS else None)
    session_data = get_session_data(payload, session)
    trajectories = session_data.get("C", [])
    if not isinstance(trajectories, list):
        return np.array([], dtype=float)
    values = np.full(len(trajectories), np.nan, dtype=float)
    for tr, key, vector in _session_amd2_vectors(payload, session):
        model = models.get(key)
        if model is None:
            continue
        feature_mean = model["feature_mean"]
        components = model["components"]
        score_mean = model["score_mean"]
        inv_cov = model["inv_cov"]
        if vector.shape != feature_mean.shape:
            continue
        score = (vector - feature_mean) @ components.T
        diff = score - score_mean
        values[tr] = float(diff @ inv_cov @ diff.T)
    return values


def get_source_subject(payload: Dict[str, object]) -> str:
    """Return the raw data-folder subject name used to build a payload."""
    data = payload.get("data", {})
    if isinstance(data, dict):
        meta = data.get("meta", {})
        if isinstance(meta, dict):
            subjname = meta.get("subjname")
            if isinstance(subjname, str) and subjname:
                return subjname
    return ""


def iter_onset_segments(session_data: Dict[str, object], max_trials: int = 50):
    """Yield C-space trajectory segments cut from movement onset."""
    ctrl_traces = session_data.get("C", [])
    onsets = session_data.get("imoveonset", [])
    if not isinstance(ctrl_traces, list):
        return
    for tr, xy in enumerate(ctrl_traces[:max_trials]):
        if not isinstance(xy, np.ndarray) or xy.ndim != 2 or xy.shape[1] < 2:
            continue
        onset = np.nan
        if isinstance(onsets, np.ndarray) and tr < len(onsets):
            onset = onsets[tr]
        elif isinstance(onsets, list) and tr < len(onsets):
            onset = onsets[tr]
        if np.isscalar(onset) and np.isfinite(onset):
            onset_idx = int(onset)
            seg = xy[onset_idx:, :] if 0 <= onset_idx < len(xy) else xy
        else:
            seg = xy
        if seg.size > 0:
            yield seg


def draw_start_target(ax, session_data: Dict[str, object], r: float = 0.01) -> None:
    """Draw the start point and target circles in the same style as the MATLAB script."""
    start = session_data.get("start")
    if isinstance(start, np.ndarray):
        start_arr = np.asarray(start, dtype=float)
        if start_arr.ndim == 2 and start_arr.shape[1] >= 2:
            valid = start_arr[np.isfinite(start_arr).all(axis=1)]
            if valid.size:
                sdraw = np.nanmean(valid, axis=0)
                circle = plt.Circle((float(sdraw[0]), float(sdraw[1])), r, edgecolor="k", facecolor="k", linewidth=1.2)
                ax.add_patch(circle)
    targets = session_data.get("targetRel")
    if isinstance(targets, np.ndarray):
        targets_arr = np.asarray(targets, dtype=float)
        if targets_arr.ndim == 2 and targets_arr.shape[1] >= 2:
            valid = targets_arr[np.isfinite(targets_arr).all(axis=1)]
            for target in valid:
                circle = plt.Circle((float(target[0]), float(target[1])), r, edgecolor="k", facecolor="none", linewidth=1.2)
                ax.add_patch(circle)


def plot_example_trajectories(subject_ids: List[str], output_path: Path) -> None:
    """Create the example trajectory figure similar to the MATLAB script."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 16), sharex=True, sharey=True)
    fig.suptitle("Control trajectories", fontsize=14)
    sessions = ["S001", "S002"]
    light_blue = [0.70, 0.80, 0.92]
    midnight_blue = [0.10, 0.10, 0.44]
    light_red = [0.93, 0.70, 0.70]
    dark_red = [0.55, 0.08, 0.12]
    colors_by_subject = {
        0: [light_blue, midnight_blue],
        1: [light_red, dark_red],
        2: [light_blue, midnight_blue],
        3: [light_red, dark_red],
    }

    for row, sid in enumerate(subject_ids):
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        source_subject = get_source_subject(payload)
        source_label = f" ({source_subject})" if source_subject and source_subject != sid.replace("ID", "") else ""
        for col, session in enumerate(sessions):
            ax = axes[row, col]
            ax.set_title(f"{sid}{source_label} {session}")
            session_data = get_session_data(payload, session)
            colors = colors_by_subject.get(row, [light_blue, midnight_blue])
            for seg in iter_onset_segments(session_data, max_trials=50):
                ax.plot(seg[:, 0], seg[:, 1], color=colors[col], linewidth=1.2, alpha=0.7)
            draw_start_target(ax, session_data)
            ax.set_xlim(-0.2, 0.2)
            ax.set_ylim(-0.05, 0.15)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.3)

    for ax in axes.flat:
        if not ax.has_data():
            ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def metric_ylim(*value_groups: np.ndarray, floor_at_zero: bool = True) -> Tuple[float, float]:
    """Return a padded y-axis limit that includes raw values and mean +/- SD."""
    bounds: List[float] = []
    for values in value_groups:
        arr = np.asarray(values, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        bounds.extend([float(np.nanmin(finite)), float(np.nanmax(finite))])
        if arr.ndim == 2 and arr.shape[0] > 0:
            mean = np.nanmean(arr, axis=0)
            std = np.nanstd(arr, axis=0)
            lo = mean - std
            hi = mean + std
            bounds.extend([float(np.nanmin(lo)), float(np.nanmax(hi))])
    if not bounds:
        return (0.0, 1.0)
    ymin = min(bounds)
    ymax = max(bounds)
    if floor_at_zero:
        ymin = min(0.0, ymin)
    span = ymax - ymin
    pad = 0.08 * span if span > 0 else max(abs(ymax) * 0.08, 0.1)
    if floor_at_zero:
        return 0.0, ymax + pad
    return ymin - pad, ymax + pad


def plot_group_metrics(group_subjects: List[str], group_label: str, axes: np.ndarray, color: str, reached_only: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Plot per-subject trajectories of PLR / INI / MVEL / END / SPARC over two sessions for one patient group."""
    x = np.array([1, 2], dtype=float)
    rat_vals: List[List[float]] = []
    ini_vals: List[List[float]] = []
    mvel_vals: List[List[float]] = []
    end_vals: List[List[float]] = []
    SPARC_vals: List[List[float]] = []

    for sid in group_subjects:
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        sessions = get_control_sessions(sid)
        session_metrics = []
        for session in sessions:
            rat = get_session_metric(payload, session, "Ratio", reached_only=reached_only)
            ini = get_session_metric(payload, session, "InitDirError", reached_only=reached_only)
            mvel = get_session_metric(payload, session, "maxVel", reached_only=reached_only)
            endpoint = get_session_metric(payload, session, "EndpointAngularDeviation", reached_only=reached_only)
            SPARC = get_session_metric(payload, session, "SPARC", reached_only=reached_only)
            session_metrics.append((rat, ini, mvel, endpoint, SPARC))
        rat_vals.append([v[0] for v in session_metrics])
        ini_vals.append([v[1] for v in session_metrics])
        mvel_vals.append([v[2] for v in session_metrics])
        end_vals.append([v[3] for v in session_metrics])
        SPARC_vals.append([v[4] for v in session_metrics])

        axes[0].plot(x, [session_metrics[0][0], session_metrics[1][0]], color=color, linewidth=0.8, alpha=0.6)
        axes[1].plot(x, [session_metrics[0][1], session_metrics[1][1]], color=color, linewidth=0.8, alpha=0.6)
        axes[2].plot(x, [session_metrics[0][2], session_metrics[1][2]], color=color, linewidth=0.8, alpha=0.6)
        axes[3].plot(x, [session_metrics[0][3], session_metrics[1][3]], color=color, linewidth=0.8, alpha=0.6)
        axes[4].plot(x, [session_metrics[0][4], session_metrics[1][4]], color=color, linewidth=0.8, alpha=0.6)

    if rat_vals:
        rat_arr = np.array(rat_vals, dtype=float)
        mean_rat = np.nanmean(rat_arr, axis=0)
        std_rat = np.nanstd(rat_arr, axis=0)
        for idx, value in enumerate(mean_rat):
            axes[0].errorbar(x[idx], value, std_rat[idx], fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)

    if ini_vals:
        ini_arr = np.array(ini_vals, dtype=float)
        mean_ini = np.nanmean(ini_arr, axis=0)
        std_ini = np.nanstd(ini_arr, axis=0)
        for idx, value in enumerate(mean_ini):
            axes[1].errorbar(x[idx], value, std_ini[idx], fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)

    if mvel_vals:
        mvel_arr = np.array(mvel_vals, dtype=float)
        mean_mvel = np.nanmean(mvel_arr, axis=0)
        std_mvel = np.nanstd(mvel_arr, axis=0)
        for idx, value in enumerate(mean_mvel):
            axes[2].errorbar(x[idx], value, std_mvel[idx], fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)

    if end_vals:
        end_arr = np.array(end_vals, dtype=float)
        mean_end = np.nanmean(end_arr, axis=0)
        std_end = np.nanstd(end_arr, axis=0)
        for idx, value in enumerate(mean_end):
            axes[3].errorbar(x[idx], value, std_end[idx], fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)

    if SPARC_vals:
        SPARC_arr = np.array(SPARC_vals, dtype=float)
        sparc = np.nanmean(SPARC_arr, axis=0)
        std_SPARC = np.nanstd(SPARC_arr, axis=0)
        for idx, value in enumerate(sparc):
            axes[4].errorbar(x[idx], value, std_SPARC[idx], fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)

    axes[0].set_title(f"{group_label} PLR")
    axes[0].set_xlim(0.8, 2.2)
    axes[0].set_xticks([1, 2])
    axes[0].set_xticklabels(CONTROL_XTICK_LABELS)
    axes[0].set_ylabel("Pathlength ratio")

    axes[1].set_title(f"{group_label} INI")
    axes[1].set_xlim(0.8, 2.2)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(CONTROL_XTICK_LABELS)
    axes[1].set_ylabel("Init Dir Error")

    axes[2].set_title(f"{group_label} MVEL")
    axes[2].set_xlim(0.8, 2.2)
    axes[2].set_xticks([1, 2])
    axes[2].set_xticklabels(CONTROL_XTICK_LABELS)
    axes[2].set_ylabel("Max tanVel")

    axes[3].set_title(f"{group_label} END")
    axes[3].set_xlim(0.8, 2.2)
    axes[3].set_xticks([1, 2])
    axes[3].set_xticklabels(CONTROL_XTICK_LABELS)
    axes[3].set_ylabel("Endpoint ang dev")

    axes[4].set_title(f"{group_label} SPARC")
    axes[4].set_xlim(0.8, 2.2)
    axes[4].set_xticks([1, 2])
    axes[4].set_xticklabels(CONTROL_XTICK_LABELS)
    axes[4].set_ylabel("SPARC")

    return np.array(rat_vals, dtype=float), np.array(ini_vals, dtype=float), np.array(mvel_vals, dtype=float), np.array(end_vals, dtype=float), np.array(SPARC_vals, dtype=float)


def plot_group_summary(output_path: Path, reached_only: bool = False) -> None:
    """Create the grouped control-summary figure using CSV-based MEP groups and older control subjects."""
    clinical_groups = load_clinical_groups()
    positive_ids = [sid for sid in CS_SUBJECTS if clinical_groups.get(sid) == "pos"]
    negative_ids = [sid for sid in CS_SUBJECTS if clinical_groups.get(sid) == "neg"]

    fig, axes = plt.subplots(5, 3, figsize=(16, 18))
    title_suffix = " reached-only" if reached_only else ""
    fig.suptitle(f"MEP-positive vs MEP-negative control subjects{title_suffix}", fontsize=15)
    light_gray = [173 / 255, 173 / 255, 173 / 255]
    light_red = [0.93, 0.70, 0.70]
    dark_red = [0.55, 0.08, 0.12]
    light_blue = [0.70, 0.80, 0.92]
    midnight_blue = [0.10, 0.10, 0.44]

    pos_rat, pos_ini, pos_mvel, pos_end, pos_SPARC = plot_group_metrics(positive_ids, "MEP positive", np.array([axes[0, 0], axes[1, 0], axes[2, 0], axes[3, 0], axes[4, 0]]), color=light_blue, reached_only=reached_only)
    neg_rat, neg_ini, neg_mvel, neg_end, neg_SPARC = plot_group_metrics(negative_ids, "MEP negative", np.array([axes[0, 1], axes[1, 1], axes[2, 1], axes[3, 1], axes[4, 1]]), color=light_red, reached_only=reached_only)

    # Older controls (oc) on the rightmost column
    oc_ids = [sid for sid in OC_SUBJECTS if sid in [s for s in OC_SUBJECTS]]
    x = np.array([1, 2], dtype=float)
    rat_vals: List[List[float]] = []
    ini_vals: List[List[float]] = []
    mvel_vals: List[List[float]] = []
    end_vals: List[List[float]] = []
    SPARC_vals: List[List[float]] = []
    for sid in oc_ids:
        payload = load_subject_payload(sid)
        if payload is None:
            continue
        sessions = get_control_sessions(sid)
        session_metrics = []
        for session in sessions:
            rat = get_session_metric(payload, session, "Ratio", reached_only=reached_only)
            ini = get_session_metric(payload, session, "InitDirError", reached_only=reached_only)
            mvel = get_session_metric(payload, session, "maxVel", reached_only=reached_only)
            endpoint = get_session_metric(payload, session, "EndpointAngularDeviation", reached_only=reached_only)
            SPARC = get_session_metric(payload, session, "SPARC", reached_only=reached_only)
            session_metrics.append((rat, ini, mvel, endpoint, SPARC))
        rat_vals.append([session_metrics[0][0], session_metrics[1][0]])
        ini_vals.append([session_metrics[0][1], session_metrics[1][1]])
        mvel_vals.append([session_metrics[0][2], session_metrics[1][2]])
        end_vals.append([session_metrics[0][3], session_metrics[1][3]])
        SPARC_vals.append([session_metrics[0][4], session_metrics[1][4]])
        axes[0, 2].plot(x, [session_metrics[0][0], session_metrics[1][0]], color=light_gray, linewidth=0.8, alpha=0.6)
        axes[1, 2].plot(x, [session_metrics[0][1], session_metrics[1][1]], color=light_gray, linewidth=0.8, alpha=0.6)
        axes[2, 2].plot(x, [session_metrics[0][2], session_metrics[1][2]], color=light_gray, linewidth=0.8, alpha=0.6)
        axes[3, 2].plot(x, [session_metrics[0][3], session_metrics[1][3]], color=light_gray, linewidth=0.8, alpha=0.6)
        axes[4, 2].plot(x, [session_metrics[0][4], session_metrics[1][4]], color=light_gray, linewidth=0.8, alpha=0.6)

    if rat_vals:
        arr = np.array(rat_vals, dtype=float)
        axes[0, 2].errorbar(x, np.nanmean(arr, axis=0), np.nanstd(arr, axis=0), fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)
    if ini_vals:
        arr = np.array(ini_vals, dtype=float)
        axes[1, 2].errorbar(x, np.nanmean(arr, axis=0), np.nanstd(arr, axis=0), fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)
    if mvel_vals:
        arr = np.array(mvel_vals, dtype=float)
        axes[2, 2].errorbar(x, np.nanmean(arr, axis=0), np.nanstd(arr, axis=0), fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)
    if end_vals:
        arr = np.array(end_vals, dtype=float)
        axes[3, 2].errorbar(x, np.nanmean(arr, axis=0), np.nanstd(arr, axis=0), fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)
    if SPARC_vals:
        arr = np.array(SPARC_vals, dtype=float)
        axes[4, 2].errorbar(x, np.nanmean(arr, axis=0), np.nanstd(arr, axis=0), fmt="o", color="#2E4057", ecolor="#2E4057", capsize=4, linewidth=1.5)

    oc_rat = np.array(rat_vals, dtype=float)
    oc_ini = np.array(ini_vals, dtype=float)
    oc_mvel = np.array(mvel_vals, dtype=float)
    oc_end = np.array(end_vals, dtype=float)
    oc_SPARC = np.array(SPARC_vals, dtype=float)
    shared_ylims = [
        metric_ylim(pos_rat, neg_rat, oc_rat, floor_at_zero=False),
        metric_ylim(pos_ini, neg_ini, oc_ini, floor_at_zero=True),
        metric_ylim(pos_mvel, neg_mvel, oc_mvel, floor_at_zero=True),
        metric_ylim(pos_end, neg_end, oc_end, floor_at_zero=True),
        metric_ylim(pos_SPARC, neg_SPARC, oc_SPARC, floor_at_zero=False),
    ]

    for col in range(3):
        for row in range(5):
            ax = axes[row, col]
            ax.set_ylim(*shared_ylims[row])
            ax.set_xlim(0.8, 2.2)
            ax.set_xticks([1, 2])
            ax.set_xticklabels(CONTROL_XTICK_LABELS)
            ax.grid(True, alpha=0.3)

    axes[0, 0].set_title("MEP positive PLR")
    axes[0, 1].set_title("MEP negative PLR")
    axes[0, 2].set_title("Older controls PLR")
    axes[1, 0].set_title("MEP positive INI")
    axes[1, 1].set_title("MEP negative INI")
    axes[1, 2].set_title("Older controls INI")
    axes[2, 0].set_title("MEP positive MVEL")
    axes[2, 1].set_title("MEP negative MVEL")
    axes[2, 2].set_title("Older controls MVEL")
    axes[3, 0].set_title("MEP positive END")
    axes[3, 1].set_title("MEP negative END")
    axes[3, 2].set_title("Older controls END")
    axes[4, 0].set_title("MEP positive SPARC")
    axes[4, 1].set_title("MEP negative SPARC")
    axes[4, 2].set_title("Older controls SPARC")

    note = "Reached-only trials enter within 2 cm of the target. " if reached_only else ""
    fig.text(0.5, 0.01, f"{note}ID033 uses S003 for the P control session.", ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_example_trajectories(EXAMPLE_SUBJECTS, OUTPUT_DIR / "example_trajectories.png")
    plot_group_summary(OUTPUT_DIR / "mep_group_summary.png")
    plot_expstroke_group_differences(OUTPUT_DIR / "expstroke_mep_group_differences.png", include_control_metrics=False)
    plot_selected_clinical_mep_group_differences(OUTPUT_DIR / "selected_clinical_mep_group_differences.png")
    plot_control_metric_group_differences(OUTPUT_DIR / "control_mep_group_differences.png")
    plot_older_control_d_nd_differences(OUTPUT_DIR / "older_control_d_nd_differences.png")
    plot_control_side_mep_pc_differences(OUTPUT_DIR / "control_p_np_mep_oc_kruskal_differences.png")
    plot_control_p_mep_oc_publication_figure(OUTPUT_DIR / "control_p_mep_oc_kruskal_differences.png")
    plot_control_p_mep_oc_stats_table(OUTPUT_DIR / "control_p_mep_oc_kruskal_stats.png")
    plot_control_single_side_mep_pc_differences(
        OUTPUT_DIR / "control_np_mep_oc_kruskal_differences.png",
        "NP",
        exclude_metrics={"Max tangential velocity"},
    )
    plot_expstroke_pnp_group_differences(OUTPUT_DIR / "expstroke_pnp_mep_group_differences.png")
    plot_fm_p_vs_control_metrics(OUTPUT_DIR / "fm_p_vs_control_metrics.png")
    plot_between_session_analysis(OUTPUT_DIR / "between_session_analysis.png")
    plot_initial_trial_learning_effects(OUTPUT_DIR / "initial_20_trial_learning_effects.png")
    plot_group_summary(OUTPUT_DIR / "mep_group_summary_reached_only.png", reached_only=True)
    plot_expstroke_group_differences(OUTPUT_DIR / "expstroke_mep_group_differences_reached_only.png", reached_only=True, include_control_metrics=False)
    plot_control_metric_group_differences(OUTPUT_DIR / "control_mep_group_differences_reached_only.png", reached_only=True)
    plot_older_control_d_nd_differences(OUTPUT_DIR / "older_control_d_nd_differences_reached_only.png", reached_only=True)
    plot_expstroke_pnp_group_differences(OUTPUT_DIR / "expstroke_pnp_mep_group_differences_reached_only.png", reached_only=True, include_control_metrics=False)
    plot_control_metric_session_pair_differences(OUTPUT_DIR / "control_pnp_group_differences_reached_only.png", reached_only=True, include_older_controls=True)
    plot_fm_p_vs_control_metrics(OUTPUT_DIR / "fm_p_vs_control_metrics_reached_only.png", reached_only=True, p_side_only=True)
    plot_between_session_analysis(OUTPUT_DIR / "between_session_analysis_reached_only.png", reached_only=True)
    export_endpoint_angular_deviation_results(OUTPUT_DIR / "endpoint_angular_deviation_results.csv")
    sync_dated_output()
    print(f"Saved plots to {OUTPUT_DIR}")
    print(f"Copied control_v4 outputs to {DATED_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
