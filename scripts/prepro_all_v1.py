"""Python runner for the MATLAB PreproAll workflow.

This script discovers available subject/task/session jobs from the Data
directory, runs the equivalent preprocessing, and saves outputs into Prepro.

Output naming convention:
- ID024_rea.pkl
- ID024_con.pkl

The script clears the output directory at the start of a full run, then writes
one canonical output per subject/task pair.
"""

from __future__ import annotations

import pickle
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
except Exception:  # pragma: no cover
    plt = None
    Circle = None

try:
    from pptx import Presentation
    from pptx.util import Inches
except Exception:  # pragma: no cover
    Presentation = None
    Inches = None

from matlab_pipeline_conversion_v1 import (
    canonical_id,
    load_subj_data,
    process_subj_data,
    process_subj_data_reaching,
)


ROOT = Path(__file__).resolve().parents[2]
PREPRO_DIR = ROOT / "Prepro"
PREPRO_ALL_M = ROOT / "PreproAll.m"
DATA_ROOT = ROOT / "Data"


def job_output_stem(job: Dict[str, Any]) -> str:
    """Return the canonical output stem for a discovered preprocessing job."""
    return f"{canonical_id(job['subj_name'])}_{job['task_key']}"


def _job_sort_key(job: Dict[str, Any]) -> Tuple[str, int, str]:
    """Prefer non-oc folders when two jobs map to the same output stem."""
    subj_name = str(job["subj_name"])
    return job_output_stem(job), int(subj_name.startswith("oc_")), subj_name


def dedupe_jobs_by_output_stem(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep one job per output stem so later jobs cannot silently overwrite."""
    selected: Dict[str, Dict[str, Any]] = {}
    for job in sorted(jobs, key=_job_sort_key):
        stem = job_output_stem(job)
        if stem not in selected:
            selected[stem] = job
    return [selected[stem] for stem in sorted(selected)]


def discover_jobs(data_root: Path = DATA_ROOT) -> List[Dict[str, Any]]:
    """Discover subject/task/session jobs from the Data directory tree."""
    jobs: List[Dict[str, Any]] = []
    for task_dir_name in ("reachingDist", "control"):
        task_dir = data_root / task_dir_name
        if not task_dir.exists():
            continue
        for subj_dir in sorted(task_dir.iterdir()):
            if not subj_dir.is_dir():
                continue
            sessions = sorted(
                [p.name for p in subj_dir.iterdir() if p.is_dir() and re.match(r"^S\d{3}", p.name)]
            )
            if not sessions:
                continue
            task_key = "rea" if task_dir_name == "reachingDist" else "con"
            jobs.append(
                {
                    "subj_name": subj_dir.name,
                    "task_name": task_dir_name,
                    "task_key": task_key,
                    "sessions": sessions,
                }
            )
    return dedupe_jobs_by_output_stem(jobs)


def parse_prepro_all(m_path: Path) -> List[Dict[str, Any]]:
    """Parse the MATLAB script into a list of subject/task/session jobs."""
    if not m_path.exists():
        raise FileNotFoundError(f"Could not find {m_path}")

    text = m_path.read_text(encoding="utf-8")
    jobs: List[Dict[str, Any]] = []

    # Match loadSubjData calls, e.g. loadSubjData('024',{'reachingDist'},{'S001','S002'});
    for match in re.finditer(r"loadSubjData\((.*?)\);", text, flags=re.S):
        body = match.group(1)
        call_match = re.match(r"'([^']+)',\{'([^']+)'\},\{(.*?)\}$", body.strip(), flags=re.S)
        if not call_match:
            continue

        subj_name = call_match.group(1)
        task_name = call_match.group(2)
        session_block = call_match.group(3)
        session_names = re.findall(r"'([^']+)'", session_block)
        if not session_names:
            continue

        task_key = "con" if task_name.lower() == "control" else "rea"
        jobs.append(
            {
                "subj_name": subj_name,
                "task_name": task_name,
                "task_key": task_key,
                "sessions": session_names,
            }
        )

    # Remove duplicate jobs if the same subject/task appears twice.
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for job in jobs:
        key = (job["subj_name"], job["task_name"], tuple(job["sessions"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(job)
    return deduped


def choose_output_path(output_dir: Path, stem: str) -> Path:
    """Return the plain output path for a preprocessed subject/task pair."""
    path = output_dir / f"{stem}.pkl"
    if path.exists():
        path.unlink()
    return path


def clear_output_dir(output_dir: Path) -> None:
    """Remove existing contents in the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for child in output_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _get_plot_limits(task_key: str, xlim: Optional[Tuple[float, float]] = None, ylim: Optional[Tuple[float, float]] = None) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """Return plot limits matching the MATLAB behavior for each task."""
    if task_key == "con":
        return (-0.15, 0.15), (-0.05, 0.15)
    if task_key == "rea":
        return (-0.05, 0.05), (0.0, 0.5)
    if xlim is not None and ylim is not None:
        return xlim, ylim
    return None, None


def _apply_plot_style(ax: Any, data: Dict[str, Any], task_key: str, xlim: Optional[Tuple[float, float]], ylim: Optional[Tuple[float, float]]) -> None:
    """Apply shared style, axis limits, and start/target markers to an axis."""
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.grid(True)
    ax.set_aspect("equal", adjustable="box")

    if xlim is not None and ylim is not None:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    if task_key == "con" and Circle is not None:
        start_points = data.get("start", [])
        if start_points is not None:
            start_arr = np.asarray(start_points, dtype=float)
            if start_arr.ndim == 2 and start_arr.shape[1] >= 2:
                valid = start_arr[np.isfinite(start_arr).all(axis=1)]
                if valid.size > 0:
                    sdraw = np.nanmean(valid, axis=0)
                    ax.add_patch(Circle((float(sdraw[0]), float(sdraw[1])), 0.01, edgecolor="k", facecolor="none", linewidth=1.2))

        target_points = data.get("targetRel", [])
        if target_points is not None:
            target_arr = np.asarray(target_points, dtype=float)
            if target_arr.ndim == 2 and target_arr.shape[1] >= 2:
                valid = target_arr[np.isfinite(target_arr).all(axis=1)]
                for target in valid:
                    ax.add_patch(Circle((float(target[0]), float(target[1])), 0.01, edgecolor="r", facecolor="none", linewidth=0.8))


def save_trajectory_plots(
    data: Dict[str, Any],
    subj_id: str,
    task_key: str,
    sessions: List[str],
    output_dir: Path,
    max_sessions: int = 4,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
) -> List[Path]:
    """Create combined and per-session trajectory plots and save them as PNGs."""
    if plt is None:
        return []

    plot_xlim, plot_ylim = _get_plot_limits(task_key, xlim, ylim)

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    traj_key = "C" if task_key == "con" else "C"

    ncols = max(1, (max_sessions + 1) // 2)
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])
    elif axes.ndim == 1:
        axes = axes.reshape(1, -1)

    for idx, ax in enumerate(axes.flat):
        if idx < len(sessions):
            ses = sessions[idx]
            d = data.get(ses)
            if d is not None:
                ax.set_title(f"{subj_id} {ses}")
                trajs = d.get(traj_key, [])
                x_coords = []
                y_coords = []
                for tr in range(len(trajs)):
                    xy = trajs[tr]
                    if xy is None or len(xy) == 0 or np.asarray(xy).ndim != 2:
                        continue
                    xy = np.asarray(xy, dtype=float)
                    onset = d.get("imoveonset", [np.nan] * len(trajs))[tr]
                    if np.isnan(onset):
                        seg = xy
                    else:
                        onset = int(onset)
                        seg = xy[onset:, :] if onset < len(xy) else xy
                    if seg.size == 0:
                        continue
                    x_coords.extend(seg[:, 0])
                    y_coords.extend(seg[:, 1])
                    ax.plot(seg[:, 0], seg[:, 1], "b-", linewidth=0.8, alpha=0.5)
                if plot_xlim is not None and plot_ylim is not None:
                    ax.set_xlim(*plot_xlim)
                    ax.set_ylim(*plot_ylim)
                elif x_coords and y_coords:
                    x_valid = np.array(x_coords)[np.isfinite(x_coords)]
                    y_valid = np.array(y_coords)[np.isfinite(y_coords)]
                    if len(x_valid) > 0 and len(y_valid) > 0:
                        x_min, x_max = np.min(x_valid), np.max(x_valid)
                        y_min, y_max = np.min(y_valid), np.max(y_valid)
                        margin = 0.1
                        x_range = x_max - x_min if x_max > x_min else 1.0
                        y_range = y_max - y_min if y_max > y_min else 1.0
                        ax.set_xlim(x_min - margin * x_range, x_max + margin * x_range)
                        ax.set_ylim(y_min - margin * y_range, y_max + margin * y_range)
                _apply_plot_style(ax, d, task_key, plot_xlim, plot_ylim)
        else:
            ax.axis("off")
    fig.tight_layout()
    combined_path = plot_dir / f"{subj_id}_{task_key}.png"
    fig.savefig(combined_path, dpi=200)
    plt.close(fig)
    saved_paths.append(combined_path)

    for ses in sessions:
        fig, ax = plt.subplots(figsize=(6, 6))
        d = data.get(ses)
        if d is not None:
            trajs = d.get(traj_key, [])
            x_coords = []
            y_coords = []
            for tr in range(len(trajs)):
                xy = trajs[tr]
                if xy is None or len(xy) == 0 or np.asarray(xy).ndim != 2:
                    continue
                xy = np.asarray(xy, dtype=float)
                onset = d.get("imoveonset", [np.nan] * len(trajs))[tr]
                if np.isnan(onset):
                    seg = xy
                else:
                    onset = int(onset)
                    seg = xy[onset:, :] if onset < len(xy) else xy
                if seg.size == 0:
                    continue
                x_coords.extend(seg[:, 0])
                y_coords.extend(seg[:, 1])
                ax.plot(seg[:, 0], seg[:, 1], "b-", linewidth=0.8, alpha=0.5)
            if plot_xlim is not None and plot_ylim is not None:
                ax.set_xlim(*plot_xlim)
                ax.set_ylim(*plot_ylim)
            elif x_coords and y_coords:
                x_valid = np.array(x_coords)[np.isfinite(x_coords)]
                y_valid = np.array(y_coords)[np.isfinite(y_coords)]
                if len(x_valid) > 0 and len(y_valid) > 0:
                    x_min, x_max = np.min(x_valid), np.max(x_valid)
                    y_min, y_max = np.min(y_valid), np.max(y_valid)
                    margin = 0.1
                    x_range = x_max - x_min if x_max > x_min else 1.0
                    y_range = y_max - y_min if y_max > y_min else 1.0
                    ax.set_xlim(x_min - margin * x_range, x_max + margin * x_range)
                    ax.set_ylim(y_min - margin * y_range, y_max + margin * y_range)
            ax.set_title(f"{subj_id} {ses}")
            _apply_plot_style(ax, d, task_key, plot_xlim, plot_ylim)
        fig.tight_layout()
        session_path = plot_dir / f"{subj_id}_{task_key}_{ses}.png"
        fig.savefig(session_path, dpi=200)
        plt.close(fig)
        saved_paths.append(session_path)
    return saved_paths


def build_ppt_summary(plot_paths: List[Path], output_dir: Path, filename: str = "summary_results.pptx") -> Optional[Path]:
    """Create a simple PowerPoint summary from the generated PNGs with proper sizing."""
    if Presentation is None or Inches is None:
        return None

    prs = Presentation()
    title_slide = prs.slides.add_slide(prs.slide_layouts[0])
    title_slide.shapes.title.text = "VR Assessment Preprocessing Results"
    title_slide.placeholders[1].text = "Trajectory plots for all preprocessed subjects"

    for plot_path in plot_paths:
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = plot_path.stem
        if plot_path.exists():
            left = Inches(0.5)
            top = Inches(1.0)
            # compute available area on the slide
            max_w = prs.slide_width - left - Inches(0.5)
            max_h = prs.slide_height - top - Inches(0.5)
            pic = slide.shapes.add_picture(str(plot_path), left, top)
            # scale to fit while preserving aspect ratio
            if pic.width > 0 and pic.height > 0:
                ratio = min(float(max_w) / pic.width, float(max_h) / pic.height)
                pic.width = int(pic.width * ratio)
                pic.height = int(pic.height * ratio)
                # center horizontally and vertically within available area
                pic.left = left + int((max_w - pic.width) / 2)
                pic.top = top + int((max_h - pic.height) / 2)
    output_path = output_dir / filename
    prs.save(str(output_path))
    return output_path


def run_prepro_all(m_path: Path = PREPRO_ALL_M, output_dir: Path = PREPRO_DIR) -> List[Path]:
    del m_path  # Kept for backward-compatible callers; jobs are discovered from Data.
    jobs = discover_jobs()
    # Preload all data to compute global plotting bounds (shared scale)
    data_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    gx_min = float("inf")
    gx_max = float("-inf")
    gy_min = float("inf")
    gy_max = float("-inf")
    for job in jobs:
        subj_name = job["subj_name"]
        task_name = job["task_name"]
        sessions = job["sessions"]
        try:
            data = load_subj_data(subj_name, [task_name], sessions, dataroot="./Data")
        except Exception:
            continue
        data_cache[(subj_name, task_name)] = data
        traj_key = "Cr" if job["task_key"] == "con" else "C"
        for ses in sessions:
            d = data.get(ses)
            if not d:
                continue
            trajs = d.get(traj_key, [])
            for tr in range(len(trajs)):
                xy = trajs[tr]
                if xy is None or len(xy) == 0 or np.asarray(xy).ndim != 2:
                    continue
                xy = np.asarray(xy, dtype=float)
                # use all points (onset handling will be applied when plotting)
                xv = xy[:, 0]
                yv = xy[:, 1]
                xv = xv[np.isfinite(xv)]
                yv = yv[np.isfinite(yv)]
                if xv.size > 0:
                    gx_min = min(gx_min, float(np.min(xv)))
                    gx_max = max(gx_max, float(np.max(xv)))
                if yv.size > 0:
                    gy_min = min(gy_min, float(np.min(yv)))
                    gy_max = max(gy_max, float(np.max(yv)))

    # Determine global limits if any valid data found
    if gx_min == float("inf") or gy_min == float("inf"):
        global_xlim = None
        global_ylim = None
    else:
        mx = gx_max - gx_min if gx_max > gx_min else 1.0
        my = gy_max - gy_min if gy_max > gy_min else 1.0
        margin = 0.1
        global_xlim = (gx_min - margin * mx, gx_max + margin * mx)
        global_ylim = (gy_min - margin * my, gy_max + margin * my)

    clear_output_dir(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_sessions = max((len(job["sessions"]) for job in jobs), default=4)

    saved_paths: List[Path] = []
    plot_paths: List[Path] = []
    for job in jobs:
        subj_name = job["subj_name"]
        task_name = job["task_name"]
        task_key = job["task_key"]
        sessions = job["sessions"]

        try:
            subj_id = canonical_id(subj_name)
        except Exception:
            print(f"Skipping {subj_name}: could not derive a subject ID")
            continue

        # The .m file uses the same subject name for the data directory, with
        # oc_048 etc as the actual folder names.
        data = data_cache.get((subj_name, task_name))
        if data is None:
            try:
                data = load_subj_data(subj_name, [task_name], sessions, dataroot="./Data")
            except Exception as exc:
                print(f"Skipping {subj_name} {task_name}: {exc}")
                continue

        if task_key == "con":
            try:
                R = process_subj_data(data, subj_id, Task="con", Sessions=sessions, MakePlots=False)
            except Exception as exc:
                print(f"Failed {subj_name} {task_name}: {exc}")
                continue
            payload = {"data": data, "R": R}
        else:
            try:
                R = process_subj_data_reaching(data, subj_id, Task="rea", Sessions=sessions, MakePlots=False)
            except Exception as exc:
                print(f"Failed {subj_name} {task_name}: {exc}")
                continue
            payload = {"data": data, "R": R}

        stem = job_output_stem(job)
        output_path = choose_output_path(output_dir, stem)
        with output_path.open("wb") as f:
            pickle.dump(payload, f)
        saved_paths.append(output_path)
        print(f"Saved {output_path.name}")

        plot_paths.extend(
            save_trajectory_plots(
                data, subj_id, task_key, sessions, output_dir, max_sessions, xlim=global_xlim, ylim=global_ylim
            )
        )

    ppt_path = build_ppt_summary(plot_paths, output_dir)
    if ppt_path is not None:
        print(f"Saved PowerPoint summary: {ppt_path.name}")

    return saved_paths


if __name__ == "__main__":
    saved = run_prepro_all()
    print(f"Completed. Saved {len(saved)} files in {PREPRO_DIR}")
