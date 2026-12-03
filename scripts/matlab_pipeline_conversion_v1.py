"""Converted Python implementation of the MATLAB pipeline.

This file provides Python equivalents for:
- loadSubjData.m
- processSubjData_reaching.m
- processSubjData.m

It also includes lightweight helpers for Savitzky-Golay filtering, shaded
error bars, and sliding-window smoothing.

The implementation is designed to be close to the MATLAB behavior while
remaining usable in a pure Python environment.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
except Exception:
    matplotlib = None


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """Lightweight trapezoidal integration fallback.

    Uses numpy.trapz when available, otherwise computes manually.
    """
    try:
        return float(np.trapz(y, x))
    except Exception:
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        if y.size < 2:
            return 0.0
        dx = np.diff(x)
        return float(np.sum((y[:-1] + y[1:]) * dx / 2.0))


try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    from scipy.signal import savgol_filter, find_peaks
except Exception:  # pragma: no cover
    savgol_filter = None
    find_peaks = None


START_X = 0.0
START_Z = 0.0


def state_to_code(x: Any) -> float:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, str):
        s = x
    elif isinstance(x, (list, tuple)):
        s = str(x[0]) if x else ""
    else:
        s = str(x)
    mapping = {
        "GoToStart": 0.0,
        "Holding": 1.0,
        "Reaching": 2.0,
    }
    return mapping.get(s, np.nan)


def apply_savgolay(xy: np.ndarray, poly: int = 3, frame: int = 7) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    if xy.size == 0:
        return xy
    if xy.ndim == 1:
        xy = xy.reshape(-1, 1)
    if xy.shape[1] == 1:
        xy = np.column_stack([xy[:, 0], np.zeros_like(xy[:, 0])])
    out = np.empty_like(xy, dtype=float)
    if savgol_filter is not None:
        window = min(frame, max(5, 2 * int(frame // 2) + 1))
        if window % 2 == 0:
            window += 1
        if window <= poly:
            window = poly + 2 if poly + 2 > 0 else 5
        for j in range(xy.shape[1]):
            out[:, j] = savgol_filter(xy[:, j], window_length=window, polyorder=poly, mode="interp")
        return out

    for j in range(xy.shape[1]):
        y = xy[:, j]
        n = len(y)
        if n < 3:
            out[:, j] = y
            continue
        yhat = np.empty(n, dtype=float)
        half = max(1, frame // 2)
        if n <= 2 * half:
            yhat[:] = y
            out[:, j] = yhat
            continue
        for i in range(n):
            if i < half:
                start = 0
                stop = min(n, 2 * half + 1)
                window = y[start:stop]
                idx = np.arange(len(window))
            elif i >= n - half:
                start = max(0, n - (2 * half + 1))
                stop = n
                window = y[start:stop]
                idx = np.arange(start, n)
            else:
                start = i - half
                stop = i + half + 1
                window = y[start:stop]
                idx = np.arange(start, stop)
            if len(window) < poly + 1:
                yhat[i] = y[i]
                continue
            coeffs = np.polyfit(idx - idx[len(idx) // 2], window, poly)
            yhat[i] = np.polyval(coeffs, 0)
        out[:, j] = yhat
    return out


def savgolay_filt(y: Any, order: int = 3, half_width: int = 7) -> np.ndarray:
    return apply_savgolay(np.asarray(y, dtype=float), poly=order, frame=2 * half_width + 1)


def sliding_window(x: Sequence[float], y: Sequence[float], xplot: Sequence[float], w: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xplot = np.asarray(xplot, dtype=float)
    out = np.empty_like(xplot, dtype=float)
    for i, xp in enumerate(xplot):
        mask = (x > xp - w / 2.0) & (x <= xp + w / 2.0)
        if np.any(mask):
            out[i] = np.nanmean(y[mask])
        else:
            out[i] = np.nan
    return out


def shaded_error_bar(x: Sequence[float], y: Sequence[float], err_bar: Any, line_props: Optional[Sequence[str]] = None, transparent: bool = False) -> Dict[str, Any]:
    if plt is None:
        raise RuntimeError("matplotlib is required for shaded_error_bar")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(1, -1)
    if x.ndim == 0:
        x = np.arange(y.shape[1])
    if err_bar is None:
        err_bar = np.zeros_like(y[0])
    err_bar = np.asarray(err_bar, dtype=float)
    if err_bar.ndim == 1:
        err_bar = np.vstack([err_bar, err_bar])
    if err_bar.shape[1] != y.shape[1]:
        err_bar = np.resize(err_bar, (err_bar.shape[0], y.shape[1]))
    if y.shape[1] != len(x):
        raise ValueError("x and y must have the same length")
    if line_props is None:
        line_props = ['-k']
    fig = plt.gcf()
    main_line = plt.plot(x, y[0], *line_props)
    color = main_line[0].get_color()
    edge_color = color + (1.0 - np.asarray(color)) * 0.55
    patch_saturation = 0.15
    if transparent:
        face_alpha = patch_saturation
        patch_color = color
    else:
        face_alpha = 1.0
        patch_color = color + (1.0 - np.asarray(color)) * (1.0 - patch_saturation)
    u_e = y[0] + err_bar[0]
    l_e = y[0] - err_bar[1]
    x_patch = np.concatenate([x, x[::-1]])
    y_patch = np.concatenate([l_e, u_e[::-1]])
    patch = plt.fill(x_patch, y_patch, facecolor=patch_color, edgecolor='none', alpha=face_alpha)
    plt.plot(x, l_e, color=edge_color)
    plt.plot(x, u_e, color=edge_color)
    return {"patch": patch, "main_line": main_line}


def load_subj_data(subjname: str, tasknames: Sequence[str], sessionnames: Sequence[str], dataroot: str = "./Data") -> Dict[str, Any]:
    """Load per-trial trajectory data from the MATLAB-style folder structure."""
    if isinstance(tasknames, str):
        tasknames = [tasknames]
    if isinstance(sessionnames, str):
        sessionnames = [sessionnames]

    data: Dict[str, Any] = {}
    data["meta"] = {
        "subjname": subjname,
        "sessionnames": list(sessionnames),
        "tasknames": list(tasknames),
        "dataroot": dataroot,
    }
    data["ALL"] = []

    for task in tasknames:
        is_reach_task = "reach" in task.lower()
        for sess in sessionnames:
            candidates = [
                os.path.join(dataroot, task, subjname, sess, "trackers"),
                os.path.join(dataroot, task, subjname, sess),
            ]
            datadir = None
            for cand in candidates:
                if os.path.isdir(cand):
                    datadir = cand
                    break
            if datadir is None:
                warnings.warn(f"Directory not found: {os.path.join(dataroot, sess)}")
                continue

            files = sorted(Path(datadir).glob("cursorMovement_*_T*.csv"))
            if not files:
                warnings.warn(f"No files in: {datadir}")
                continue

            trial_ids = []
            for path in files:
                m = re.search(r"_T(\d{3})\.csv$", path.name)
                if m:
                    trial_ids.append(int(m.group(1)))
            if not trial_ids:
                warnings.warn(f"No trial-tagged files in: {datadir}")
                continue
            trial_ids = sorted(set(trial_ids))
            ntrials_max = max(trial_ids)

            R = [None] * (ntrials_max + 1)
            C_raw = [None] * (ntrials_max + 1)
            C = [None] * (ntrials_max + 1)
            Cr_raw = [None] * (ntrials_max + 1)
            Cr = [None] * (ntrials_max + 1)
            state = [None] * (ntrials_max + 1)
            time = [None] * (ntrials_max + 1)
            start = np.full((ntrials_max + 1, 2), np.nan)
            target_rel = np.full((ntrials_max + 1, 2), np.nan)
            target_abs = np.full((ntrials_max + 1, 2), np.nan)
            imoveonset = np.full(ntrials_max + 1, np.nan)
            theta = np.full(ntrials_max + 1, np.nan)
            data_tables = [None] * (ntrials_max + 1)
            files_out = [None] * (ntrials_max + 1)
            all_task_rows = []

            for tr in trial_ids:
                pattern = f"cursorMovement_*_T{tr:03d}.csv"
                matches = sorted(Path(datadir).glob(pattern))
                if not matches:
                    continue

                ts = []
                for path in matches:
                    m = re.match(r"cursorMovement_(\d{8}_\d{6})_T(\d{3})\.csv$", path.name)
                    if m:
                        try:
                            dt = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
                        except ValueError:
                            dt = None
                        ts.append(dt)
                    else:
                        ts.append(None)
                valid_pairs = [(i, t) for i, t in enumerate(ts) if t is not None]
                if valid_pairs:
                    idx, file_time = max(valid_pairs, key=lambda item: item[1])
                    chosen = matches[idx]
                else:
                    chosen = matches[0]
                    file_time = None
                files_out[tr] = str(chosen)

                if pd is None:
                    raise RuntimeError("pandas is required to read the CSV files")
                df = pd.read_csv(chosen)
                numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                if len(numeric_cols) < 7:
                    warnings.warn(f"Unexpected numeric column layout ({len(numeric_cols)} cols): {chosen}")
                    continue

                numeric_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
                num_array = numeric_df.to_numpy(dtype=float)
                state_array = np.full(len(df), np.nan, dtype=float)
                if "state" in df.columns:
                    for j, val in enumerate(df["state"]):
                        state_array[j] = state_to_code(val)

                if num_array.shape[1] < 7:
                    warnings.warn(f"Unexpected numeric column layout (cols<7): {chosen}")
                    continue

                ti = df.copy()
                ti["Trial"] = tr
                ti["FileTime"] = file_time
                ti["SourceFile"] = str(chosen)
                ti["Session"] = sess
                ti["Task"] = task
                all_task_rows.append(ti)
                data_tables[tr] = ti

                d = np.column_stack([num_array, state_array])
                idx_reach = int(np.where(state_array == 2)[0][0]) if np.any(state_array == 2) else -1
                if idx_reach < 0:
                    imoveonset[tr] = np.nan
                    R[tr] = np.array([[np.nan, np.nan]])
                    C_raw[tr] = np.array([[np.nan, np.nan]])
                    C[tr] = np.array([[np.nan, np.nan]])
                    state[tr] = state_array
                    time[tr] = np.array(df.iloc[:, 0].to_numpy(dtype=float))
                    start[tr] = [START_X, START_Z]
                    if not is_reach_task:
                        target_rel[tr] = [np.nan, np.nan]
                        target_abs[tr] = [np.nan, np.nan]
                    continue

                R[tr] = d[:, [4, 6]]
                C_raw[tr] = d[:, [4, 6]]
                imoveonset[tr] = idx_reach
                state[tr] = state_array
                time[tr] = np.asarray(df.iloc[:, 0].to_numpy(dtype=float), dtype=float)
                start[tr] = [START_X, START_Z]

                if not is_reach_task:
                    target_x = d[idx_reach, 1]
                    target_z = d[idx_reach, 3]
                    target_rel[tr] = [target_x + START_X, target_z + START_Z]
                    target_abs[tr] = [target_x, target_z]

            if not all_task_rows:
                continue

            for tr in trial_ids:
                xy = C_raw[tr]
                if xy is None or len(xy) == 0:
                    C[tr] = np.array([])
                    Cr[tr] = np.array([])
                    continue
                xy2 = xy[~np.isnan(xy).any(axis=1), :]
                if xy2.shape[0] >= 3:
                    C[tr] = apply_savgolay(xy2, 3, 7)
                else:
                    C[tr] = xy2 if xy2.size else xy

            if not is_reach_task:
                for tr in trial_ids:
                    xy = np.array(C_raw[tr], dtype=float)
                    if xy is None or len(xy) == 0:
                        Cr[tr] = np.array([])
                        continue
                    if np.isnan(target_rel[tr]).any():
                        theta[tr] = np.nan
                        Cr_raw[tr] = np.array([])
                        continue
                    dx, dz = target_rel[tr]
                    angle_to_target = math.atan2(dz, dx)
                    theta[tr] = math.pi / 2.0 - angle_to_target
                    rot = np.array([[math.cos(theta[tr]), -math.sin(theta[tr])], [math.sin(theta[tr]), math.cos(theta[tr])]])
                    centered = xy + start[tr]
                    Cr_raw[tr] = (rot @ centered.T).T
                    xy2 = Cr_raw[tr][~np.isnan(Cr_raw[tr]).any(axis=1), :]
                    if xy2.shape[0] >= 3:
                        Cr[tr] = apply_savgolay(xy2, 3, 7)
                    else:
                        Cr[tr] = xy2 if xy2.size else Cr_raw[tr]

            sess_struct = {
                "trial_ids": np.array(trial_ids, dtype=int),
                "Ntrials_max": int(ntrials_max),
                "R": R,
                "C_raw": C_raw,
                "C": C,
                "imoveonset": imoveonset,
                "state": state,
                "time": time,
                "start": start,
                "tables": data_tables,
                "files": files_out,
            }
            if not is_reach_task:
                sess_struct["Cr_raw"] = Cr_raw
                sess_struct["Cr"] = Cr
                sess_struct["targetRel"] = target_rel
                sess_struct["targetAbs"] = target_abs
                sess_struct["theta"] = theta
            else:
                sess_struct["Cr_raw"] = Cr_raw
                sess_struct["Cr"] = Cr
            data[f"{sess}"] = sess_struct
            data["ALL"].extend(all_task_rows)

    if data["ALL"]:
        data["ALL"] = pd.concat(data["ALL"], ignore_index=True) if pd is not None else data["ALL"]
    return data


def process_subj_data_reaching(data: Dict[str, Any], subj_id: Any, **kwargs: Any) -> Dict[str, Any]:
    """Simplified port of processSubjData_reaching.m."""
    task = kwargs.get("Task", "rea")
    sessions = kwargs.get("Sessions", [])
    make_plots = kwargs.get("MakePlots", True)
    xlim = kwargs.get("XLim", [-0.05, 0.05])
    ylim = kwargs.get("YLim", [0.0, 0.5])

    id_field = canonical_id(subj_id)
    task_field = str(task)
    session_names = [k for k in data.keys() if k not in {"meta", "ALL"} and isinstance(data[k], dict)]
    if sessions:
        session_names = [s for s in session_names if s in sessions]
    if not session_names:
        raise ValueError(f"No sessions found for {id_field}")

    result: Dict[str, Any] = {}
    if make_plots and plt is not None:
        fig, axes = plt.subplots(1, max(1, len(session_names)), figsize=(4 * max(1, len(session_names)), 4))
        if not isinstance(axes, np.ndarray):
            axes = [axes]
    else:
        axes = [None] * len(session_names)

    for si, ses in enumerate(session_names):
        d = data[ses]
        need = {"C", "time", "imoveonset"}
        if not need.issubset(d.keys()):
            warnings.warn(f"{ses} missing required fields (C/time/imoveonset); skipped")
            continue

        ntrials = len(d["C"])
        range_y = np.full(ntrials, np.nan)
        if make_plots and plt is not None:
            ax = axes[si]
            ax.set_title(f"{id_field} {ses}")
            ax.set_xlabel("X")
            ax.set_ylabel("Z")
            ax.grid(True)
        for tr in range(ntrials):
            xy = d["C"][tr]
            if xy is None or len(xy) == 0 or np.asarray(xy).ndim != 2:
                continue
            xy = np.asarray(xy, dtype=float)
            if np.isnan(xy).all():
                continue
            onset = d["imoveonset"][tr]
            if np.isnan(onset):
                seg = xy
            else:
                onset = int(onset)
                seg = xy[onset:, :] if onset < len(xy) else xy
            if seg.size == 0:
                continue
            y = seg[:, 1]
            if np.any(np.isfinite(y)):
                range_y[tr] = np.nanmax(y) - np.nanmin(y)
            if make_plots and plt is not None and tr > 3:
                ax.plot(seg[:, 0], seg[:, 1], "b-")
        if make_plots and plt is not None:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
        idx = np.arange(3, ntrials) if ntrials >= 4 else []
        range_mean = np.nanmean(range_y[idx]) if len(idx) > 0 else np.nan
        range_std = np.nanstd(range_y[idx]) if len(idx) > 0 else np.nan
        result[ses] = {
            "rangeY": range_y,
            "rangeMean": float(range_mean),
            "rangeStd": float(range_std),
        }
    return result


def process_subj_data(data: Dict[str, Any], subj_id: Any, **kwargs: Any) -> Dict[str, Any]:
    """Simplified port of processSubjData.m with per-trial and block metrics."""
    task = kwargs.get("Task", "con")
    sessions = kwargs.get("Sessions", [])
    targ = np.asarray(kwargs.get("Targ", [0.0, 0.09]), dtype=float)
    targ_for_fig = np.asarray(kwargs.get("TargForFig", [0.0, 0.10]), dtype=float)
    s0 = np.asarray(kwargs.get("S0", [0.0, 0.0]), dtype=float)
    use_first_point_as_start = kwargs.get("UseFirstPointAsStart", True)
    use_last_point_as_target = kwargs.get("UseLastPointAsTarget", False)
    smooth_win = kwargs.get("SmoothWin", 5)
    min_peak_dist_sec = kwargs.get("MinPeakDistSec", 0.05)
    min_rows = kwargs.get("MinRows", 5)
    block_size = kwargs.get("BlockSize", 10)
    make_plots = kwargs.get("MakePlots", True)

    id_field = canonical_id(subj_id)
    task_field = str(task)
    session_names = [k for k in data.keys() if k not in {"meta", "ALL"} and isinstance(data[k], dict)]
    if sessions:
        session_names = [s for s in session_names if s in sessions]
    if not session_names:
        raise ValueError(f"No sessions found for {id_field}")

    result: Dict[str, Any] = {}
    for ses in session_names:
        d = data[ses]
        need = {"Cr", "time", "imoveonset"}
        if not need.issubset(d.keys()):
            warnings.warn(f"{ses} missing required fields (Cr/time/imoveonset); skipped")
            continue

        ntrials = len(d["Cr"])
        dev_err = np.full(ntrials, np.nan)
        dev_mean = np.full(ntrials, np.nan)
        dev_rms = np.full(ntrials, np.nan)
        length = np.full(ntrials, np.nan)
        length_ideal = np.full(ntrials, np.nan)
        ratio = np.full(ntrials, np.nan)
        num_peaks = np.zeros(ntrials, dtype=int)
        peak_idx = [None] * ntrials
        peak_heights = [None] * ntrials
        max_vel = np.full(ntrials, np.nan)
        ldj = np.full(ntrials, np.nan)
        vmax = np.full(ntrials, np.nan)
        tspan = np.full(ntrials, np.nan)
        init_d_err = np.full(ntrials, np.nan)

        for tr in range(ntrials):
            if tr >= len(d["Cr"]) or d["Cr"][tr] is None or len(d["Cr"][tr]) == 0:
                continue
            on = d["imoveonset"][tr]
            xy_full = np.asarray(d["Cr"][tr], dtype=float)
            t_full = np.asarray(d["time"][tr], dtype=float)
            if np.isnan(on):
                continue
            on = int(on)
            if on < 1 or on >= len(xy_full) or on >= len(t_full):
                continue
            xy = xy_full[on:, :]
            t = t_full[on:]
            seg_xy, seg_t, ok = preprocess_xy_t(xy, t, min_rows)
            if not ok:
                continue
            if use_first_point_as_start and len(seg_xy) > 0:
                start_point = seg_xy[0]
            else:
                start_point = s0
            if use_last_point_as_target:
                target = seg_xy[-1]
            else:
                target = targ
            tan_vel, smooth_vel, pk_vel, ipk_vel, yvel = compute_peak_velocity(seg_xy, seg_t, 0.02)
            ivel, i_dir, init_dir = compute_init_direction(tan_vel, yvel, ipk_vel, 7, 0.02)
            if not np.isnan(init_dir):
                init_d_err[tr] = abs(normalize_angle(init_dir))
            length[tr], ratio[tr], ratio_t, cum_len, ratio_t_norm, cum_len_norm, u = actual_pathlength(seg_xy, target, start_point, 100)
            dev_err[tr], dev_mean[tr], dev_rms[tr], length[tr] = deviation_error_st(seg_xy, start_point, target)
            num_peaks[tr], peak_idx[tr], peak_heights[tr], max_vel[tr] = vel_peaks(seg_xy, seg_t, min_peak_dist_sec)
            ldj[tr], _, tspan[tr], vmax[tr], _ = log_dimless_jerk(seg_t, seg_xy[:, 0], seg_xy[:, 1], 1, len(seg_t), smooth_win)

        rat_mean, rat_std = block_stats(ratio, block_size)
        len_mean, len_std = block_stats(length, block_size)
        de_mean, de_std = block_stats(dev_mean, block_size)
        peaks_mean, peaks_std = block_stats(num_peaks, block_size)
        max_vel_mean, max_vel_std = block_stats(max_vel, block_size)
        ldj_mean, ldj_std = block_stats(ldj, block_size)
        init_mean, init_std = block_stats(init_d_err, block_size)

        result[ses] = {
            "metrics": {
                "devErr": dev_err,
                "devMean": dev_mean,
                "devRMS": dev_rms,
                "L": length,
                "Lideal": length_ideal,
                "Ratio": ratio,
                "numPeaks": num_peaks,
                "peakIdx": peak_idx,
                "peakHeights": peak_heights,
                "maxVel": max_vel,
                "VMAX": vmax,
                "Tspan": tspan,
                "LDJ": ldj,
                "InitDirError": init_d_err,
            },
            "blocks": {
                "BlockSize": block_size,
                "RatMean": rat_mean,
                "RatStd": rat_std,
                "LenMean": len_mean,
                "LenStd": len_std,
                "DevMean": de_mean,
                "DevStd": de_std,
                "PeaksMean": peaks_mean,
                "PeaksStd": peaks_std,
                "MaxVelMean": max_vel_mean,
                "MaxVelStd": max_vel_std,
                "LDJMean": ldj_mean,
                "LDJStd": ldj_std,
                "initDErrMean": init_mean,
                "initDErrStd": init_std,
            },
        }
    return result


def canonical_id(x: Any) -> str:
    if isinstance(x, str):
        s = str(x)
        m = re.search(r"(\d+)$", s)
        if m:
            n = int(m.group(1))
        else:
            n = int(float(s)) if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s) else np.nan
    else:
        n = int(x)
    if np.isnan(n):
        raise ValueError(f"Invalid subjID: {x}")
    return f"ID{int(n):03d}"


def isnan_index(v: Sequence[float], i: int) -> bool:
    return (i < 1) or (i > len(v)) or (np.isnan(v[i - 1]) if len(v) > 0 else True)


def preprocess_xy_t(xy: np.ndarray, t: np.ndarray, min_rows: int = 5) -> Tuple[np.ndarray, np.ndarray, bool]:
    if xy is None or len(xy) == 0 or np.asarray(xy).ndim != 2 or np.asarray(xy).shape[1] < 2:
        return np.empty((0, 2)), np.empty(0), False
    xy = np.asarray(xy, dtype=float)
    t = np.asarray(t, dtype=float).reshape(-1)
    mask = ~np.isnan(xy).any(axis=1) & np.isfinite(t)
    xy = xy[mask, :]
    t = t[mask]
    if len(xy) < max(3, min_rows):
        return np.empty((0, 2)), np.empty(0), False
    seg_xy = xy
    seg_t = t
    return seg_xy, seg_t, True


def actual_pathlength(xy: np.ndarray, target: np.ndarray, start: np.ndarray, k: int = 100, method: str = "linear") -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if xy is None or len(xy) < 2:
        return np.nan, np.nan, np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    xy = np.asarray(xy, dtype=float)
    valid = np.isfinite(xy).all(axis=1)
    xy = xy[valid, :]
    if len(xy) < 2:
        return np.nan, np.nan, np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
    d = np.diff(xy, axis=0)
    seg_len = np.hypot(d[:, 0], d[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(seg_len)])
    length = cum_len[-1]
    ideal_len = np.hypot(target[0] - start[0], target[1] - start[1])
    if ideal_len == 0:
        ratio = np.nan
        ratio_t = np.full_like(cum_len, np.nan)
    else:
        ratio_t = cum_len / ideal_len
        ratio = ratio_t[-1]
    if k is not None and np.isfinite(ratio_t).all():
        x = np.linspace(0.0, 1.0, len(ratio_t))
        u = np.linspace(0.0, 1.0, int(k))
        ratio_t_norm = np.interp(u, x, ratio_t)
        cum_len_norm = np.interp(u, x, cum_len)
    else:
        ratio_t_norm = np.array([])
        cum_len_norm = np.array([])
        u = np.array([])
    return length, ratio, ratio_t, cum_len, ratio_t_norm, cum_len_norm, u


def deviation_error_st(xy: np.ndarray, start: np.ndarray, target: np.ndarray) -> Tuple[float, float, float, float]:
    xy = np.asarray(xy, dtype=float)
    xy = xy[~np.isnan(xy).any(axis=1), :]
    if len(xy) < 2 or np.isnan(start).any() or np.isnan(target).any():
        return np.nan, np.nan, np.nan, np.nan
    x = xy[:, 0]
    y = xy[:, 1]
    ds = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    length = s[-1]
    if length <= 0:
        return np.nan, np.nan, np.nan, np.nan
    u = target - start
    un = np.hypot(u[0], u[1])
    if un <= np.finfo(float).eps:
        return np.nan, np.nan, np.nan, np.nan
    apx = x - start[0]
    apy = y - start[1]
    e = np.abs(apx * u[1] - apy * u[0]) / un
    dev_err = _trapz(e, s)
    dev_mean = dev_err / length
    dev_rms = math.sqrt(_trapz(e ** 2, s) / length)
    return dev_err, dev_mean, dev_rms, length


def compute_peak_velocity(xy: np.ndarray, t: np.ndarray, threshold: float = 0.02) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    xy = np.asarray(xy, dtype=float)
    t = np.asarray(t, dtype=float)
    if len(xy) < 2:
        return np.array([]), np.array([]), np.nan, np.nan, np.array([])
    vx = np.gradient(xy[:, 0], t)
    vy = np.gradient(xy[:, 1], t)
    tan_vel = np.hypot(vx, vy)
    yvel = np.diff(xy, axis=0)
    smooth_vel = np.abs(np.convolve(tan_vel, np.ones(5) / 5.0, mode="same"))
    if find_peaks is not None:
        peaks, _ = find_peaks(smooth_vel, height=threshold)
        if peaks is not None and len(peaks) > 0:
            pk_idx = int(peaks[0])
            pk_vel = float(tan_vel[pk_idx]) if pk_idx < len(tan_vel) else np.nan
            ipk_vel = float(pk_idx)
        else:
            pk_vel = np.nan
            ipk_vel = np.nan
    else:
        peak_idx = np.argmax(smooth_vel)
        pk_vel = tan_vel[peak_idx] if len(tan_vel) > 0 else np.nan
        ipk_vel = peak_idx if len(tan_vel) > 0 else np.nan
    return tan_vel, smooth_vel, float(pk_vel), float(ipk_vel), yvel


def compute_init_direction(tan_vel: np.ndarray, yvel: np.ndarray, ipk_vel: float, timeth: int = 7, threshold: float = 0.02) -> Tuple[float, int, float]:
    if np.isnan(ipk_vel):
        return np.nan, np.nan, np.nan
    max_len = min(len(tan_vel), len(yvel))
    if max_len == 0:
        return np.nan, np.nan, np.nan
    j = min(int(ipk_vel), max_len - 1)
    while j > 1 and abs(tan_vel[j]) > threshold:
        j -= 1
    if j == 0:
        return np.nan, np.nan, np.nan
    ivel = int(j)
    i_dir = int(ivel + timeth)
    if i_dir > max_len:
        return float(ivel), i_dir, np.nan
    init_dir = math.degrees(math.atan2(yvel[i_dir - 1, 1], yvel[i_dir - 1, 0]))
    return float(ivel), i_dir, init_dir


def normalize_angle(angle: float) -> float:
    if np.isnan(angle):
        return np.nan
    angle = angle - 90.0
    if angle < -180.0:
        angle += 360.0
    elif angle > 180.0:
        angle -= 360.0
    return angle


def vel_peaks(xy: np.ndarray, t: np.ndarray, min_peak_dist_sec: float = 0.05) -> Tuple[int, np.ndarray, np.ndarray, float]:
    xy = np.asarray(xy, dtype=float)
    t = np.asarray(t, dtype=float)
    if len(xy) < 3 or len(t) < 3:
        return 0, np.array([]), np.array([]), np.nan
    vx = np.gradient(xy[:, 0], t)
    vy = np.gradient(xy[:, 1], t)
    v = np.hypot(vx, vy)
    vmax = np.nanmax(v)
    if not np.isfinite(vmax) or vmax <= 0:
        return 0, np.array([]), np.array([]), np.nan
    thr = 0.05 * vmax
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(dt) == 0:
        mpd = 5
    else:
        fs_eff = 1.0 / np.mean(dt)
        mpd = max(1, int(round(min_peak_dist_sec * fs_eff)))
    if find_peaks is not None:
        pks, _ = find_peaks(v, height=thr, distance=mpd)
        return len(pks), pks, v[pks], float(vmax)
    peak_idx = np.where(v >= thr)[0]
    return len(peak_idx), peak_idx, v[peak_idx], float(vmax)


def log_dimless_jerk(t: np.ndarray, x: np.ndarray, y: np.ndarray, i1: Optional[int] = None, i2: Optional[int] = None, smooth_win: int = 5) -> Tuple[float, float, float, float, float]:
    if i1 is None:
        i1 = 1
    if i2 is None:
        i2 = len(t)
    t = np.asarray(t, dtype=float).reshape(-1)
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    t = t[i1 - 1:i2]
    x = x[i1 - 1:i2]
    y = y[i1 - 1:i2]
    if len(t) < 5 or np.any(~np.isfinite(t)):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    order = np.argsort(t)
    t = t[order]
    x = x[order]
    y = y[order]
    if np.any(np.diff(t) <= 0):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    vx = np.gradient(x, t)
    vy = np.gradient(y, t)
    v = np.hypot(vx, vy)
    if smooth_win > 1:
        kernel = np.ones(smooth_win) / smooth_win
        v = np.convolve(v, kernel, mode="same")
    dv_dt = np.gradient(v, t)
    d2v_dt2 = np.gradient(dv_dt, t)
    iv2 = _trapz(d2v_dt2 ** 2, t)
    ts = t[-1] - t[0]
    vmax = np.nanmax(v)
    if not np.isfinite(iv2) or iv2 <= 0 or not np.isfinite(ts) or ts <= 0 or not np.isfinite(vmax) or vmax <= 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    ndj = (ts ** 3 / (vmax ** 2)) * iv2
    ndj = max(ndj, np.finfo(float).eps)
    ldj = -math.log(ndj)
    return ldj, ndj, ts, vmax, iv2


def block_stats(x: np.ndarray, b: int) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float).reshape(-1)
    n = len(x)
    n_blocks = int(math.ceil(n / b))
    pad = n_blocks * b - n
    xpad = np.concatenate([x, np.full(pad, np.nan)])
    X = xpad.reshape((b, n_blocks), order="F")
    m = np.nanmean(X, axis=0)
    s = np.nanstd(X, axis=0)
    return m, s


def corner_text_anchor(ax: Any, fracx: float, fracy: float) -> Tuple[float, float]:
    xr = ax.get_xlim()
    yr = ax.get_ylim()
    x0 = xr[0] + fracx * (xr[1] - xr[0])
    y0 = yr[1] - fracy * (yr[1] - yr[0])
    return x0, y0


def put_stat(x0: float, y0: float, row: int, label: str, m: np.ndarray, s: np.ndarray, idx: int) -> None:
    if plt is None:
        return
    lh = 0.035
    dy = row * lh * (plt.gca().get_ylim()[1] - plt.gca().get_ylim()[0])
    y = y0 - dy
    if idx > len(m) - 1 or not np.isfinite(m[idx]) or idx > len(s) - 1 or not np.isfinite(s[idx]):
        val = np.nan
        err = np.nan
    else:
        val = m[idx]
        err = s[idx]
    txt = f"{label} = {val:.3f} ± {err:.3f}"
    plt.text(x0, y, txt, fontsize=11, bbox=dict(facecolor="white", edgecolor=[0.85, 0.85, 0.85]))


if __name__ == "__main__":
    print("Converted MATLAB pipeline helpers are ready.")
