"""Plot selected reaching trajectories for a subject and selected sessions.

Examples (run from the repository root):
    python final_figures_handoff/scripts/plot_selected_reaching_trajectories.py \
        --subject ID025 --sessions S001 S002 S003 S004 --trials 5 6 7 8 9 \
        --label maximum_distance

The trajectory is the preprocessed ``C`` signal, starting at the stored
movement onset. Trial numbers are one-based and refer to the session data.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from plot_reaching_v3 import load_subject_payload  # noqa: E402


def _segments(payload: Dict[str, object], session: str, trials: Iterable[int]):
    data = payload.get("data", {}).get(session, {})
    if not isinstance(data, dict):
        return []
    traces = data.get("C", [])
    onsets = data.get("imoveonset", [])
    rows = []
    for trial_number in trials:
        index = trial_number - 1
        if index < 0 or index >= len(traces) or traces[index] is None:
            continue
        trace = np.asarray(traces[index], dtype=float)
        if trace.ndim != 2 or trace.shape[1] < 2:
            continue
        onset = onsets[index] if index < len(onsets) else np.nan
        start = int(onset) if np.isfinite(onset) and 0 <= int(onset) < len(trace) else 0
        trace = trace[start:, :2]
        trace = trace[np.isfinite(trace).all(axis=1)]
        if len(trace):
            rows.append((trial_number, trace))
    return rows


def plot_selected(subject: str, sessions: List[str], trials: List[int], label: str, output: Path) -> None:
    payload = load_subject_payload(subject)
    if payload is None:
        raise FileNotFoundError(f"No preprocessed reaching payload found for {subject}")

    all_rows = {session: _segments(payload, session, trials) for session in sessions}
    all_segments = [segment for rows in all_rows.values() for _, segment in rows]
    if not all_segments:
        raise ValueError(f"No valid trajectories found for {subject}: {sessions}, trials={trials}")

    n = len(sessions)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, squeeze=False, figsize=(3.0 * ncols, 3.0 * nrows),
        constrained_layout=True,
    )
    axes_flat = list(axes.ravel())
    colors = ["#8DBCEB", "#F0A0A0", "#2F80ED", "#B22222"]
    export_rows = []

    for i, session in enumerate(sessions):
        ax = axes_flat[i]
        rows = all_rows[session]
        color = colors[i % len(colors)]
        for trial_number, segment in rows:
            ax.plot(segment[:, 0], segment[:, 1], color=color, lw=1.15, alpha=0.72)
            for point_number, (x, y) in enumerate(segment):
                export_rows.append({
                    "subject_id": subject,
                    "session": session,
                    "trial": trial_number,
                    "point": point_number,
                    "x": float(x),
                    "y": float(y),
                })
        ax.scatter([0], [0], s=38, facecolor="white", edgecolor="black", zorder=3)
        ax.set_title(f"{session}\n{len(rows)} trials", fontsize=10)
        ax.set_xlabel("X position (m)", fontsize=8)
        ax.set_ylabel("Y distance (m)", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    points = np.vstack(all_segments)
    xmin, xmax = np.nanmin(points[:, 0]), np.nanmax(points[:, 0])
    ymin, ymax = np.nanmin(points[:, 1]), np.nanmax(points[:, 1])
    xpad = max(0.02, 0.12 * (xmax - xmin))
    ypad = max(0.02, 0.12 * (ymax - ymin))
    for ax in axes_flat[:n]:
        ax.set_xlim(xmin - xpad, xmax + xpad)
        ax.set_ylim(ymin - ypad, ymax + ypad)

    trial_text = ", ".join(str(t) for t in trials)
    fig.suptitle(f"{subject} reaching trajectories: {label}\ntrials {trial_text} (from movement onset)", fontsize=13)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=250)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(output.with_suffix(".svg"))
    plt.close(fig)

    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["subject_id", "session", "trial", "point", "x", "y"])
        writer.writeheader()
        writer.writerows(export_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", required=True, help="Subject ID, e.g. ID025")
    parser.add_argument("--sessions", nargs="+", required=True, help="Session names, e.g. S001 S002")
    parser.add_argument("--trials", nargs="+", type=int, required=True, help="One-based trial numbers")
    parser.add_argument("--label", default="selected", help="Label used in the figure title")
    parser.add_argument("--output", type=Path, default=None, help="PNG output path")
    args = parser.parse_args()
    output = args.output or ROOT / "Prepro" / "plots" / "reaching_v3" / "selected_trajectories" / f"{args.subject}_{args.label}.png"
    plot_selected(args.subject, args.sessions, args.trials, args.label, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
