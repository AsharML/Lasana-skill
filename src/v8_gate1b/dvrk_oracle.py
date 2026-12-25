"""Within-trial 76D dVRK 3D physical-fidelity oracle & K-D concept extractor (Gate 1B).

Directly compares 2D video-derived tool kinematics (`tip_points` vs `centroids`,
Savitzky-Golay smoothed vs raw) against ground-truth 30 Hz 3D dVRK slave-arm
telemetry on every JIGSAWS trial, and extracts a finite, length-controlled
trial-level physical concept vector `c_i` for Stage-1 RidgeCV bottleneck fitting.
"""

from __future__ import annotations

import math
from typing import Any
import warnings

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import ConstantInputWarning, spearmanr, wilcoxon

from src.v8_gate1a.kinematics import (
    compute_kinematic_derivatives,
    compute_welch_bandpower,
    savgol_window_frames,
)
from src.v8_gate1b import DVRK_FPS, TARGET_FPS

CONCEPT_NAMES: tuple[str, ...] = (
    "path_economy",
    "vel_mean",
    "vel_std",
    "vel_p90",
    "acc_mean",
    "jerk_mean",
    "jerk_p90",
    "bandpower_3_6hz",
    "idle_pause_ratio",
    "bimanual_spread_mean",
    "bimanual_speed_corr",
    "pca_angle_std",
    "mask_area_mean",
)

IDLE_SPEED_THRESH = 0.015


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 10:
        return None
    x, y = a[ok], b[ok]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        r = float(spearmanr(x, y).statistic)
    return r if np.isfinite(r) else None


def _compute_dvrk_3d_tracks(dvrk: dict[str, np.ndarray], dvrk_fps: float = DVRK_FPS) -> dict[str, np.ndarray]:
    ts = np.asarray(dvrk["timestamps_s"], dtype=np.float64)
    p1_v = np.asarray(dvrk["psm1_vel"], dtype=np.float64)
    p2_v = np.asarray(dvrk["psm2_vel"], dtype=np.float64)
    if not np.isfinite(p1_v).all() or np.std(p1_v) < 1e-12:
        dt = 1.0 / float(dvrk_fps)
        p1_v = np.gradient(np.asarray(dvrk["psm1_pos"], dtype=np.float64), dt, axis=0)
    if not np.isfinite(p2_v).all() or np.std(p2_v) < 1e-12:
        dt = 1.0 / float(dvrk_fps)
        p2_v = np.gradient(np.asarray(dvrk["psm2_pos"], dtype=np.float64), dt, axis=0)

    spd1 = np.linalg.norm(p1_v, axis=1)
    spd2 = np.linalg.norm(p2_v, axis=1)
    speed_3d = 0.5 * (spd1 + spd2)

    dt = 1.0 / float(dvrk_fps)
    sg_win = savgol_window_frames(fps=dvrk_fps, window_s=0.5, polyorder=3)
    if speed_3d.shape[0] >= sg_win:
        p1_v_s = savgol_filter(p1_v, window_length=sg_win, polyorder=3, axis=0)
        p2_v_s = savgol_filter(p2_v, window_length=sg_win, polyorder=3, axis=0)
    else:
        p1_v_s, p2_v_s = p1_v, p2_v

    a1 = np.gradient(p1_v_s, dt, axis=0)
    a2 = np.gradient(p2_v_s, dt, axis=0)
    j1 = np.gradient(a1, dt, axis=0)
    j2 = np.gradient(a2, dt, axis=0)
    jerk_3d = 0.5 * (np.linalg.norm(j1, axis=1) + np.linalg.norm(j2, axis=1))
    spread_3d = np.asarray(dvrk["bimanual_dist_3d"], dtype=np.float64)
    return {
        "timestamps_s": ts,
        "speed_3d": speed_3d,
        "jerk_3d": jerk_3d,
        "spread_3d": spread_3d,
    }


def _row_nanmean(arr_ne: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(arr_ne, axis=1)
    return out


def _bimanual_spread_2d(pts_ne2: np.ndarray) -> np.ndarray:
    if pts_ne2.shape[1] < 2:
        return np.full((pts_ne2.shape[0],), np.nan, dtype=np.float64)
    return np.linalg.norm(pts_ne2[:, 0, :] - pts_ne2[:, 1, :], axis=1)


def evaluate_trial_dvrk_oracle(
    primitives: dict[str, Any],
    dvrk: dict[str, np.ndarray],
    fps: float = TARGET_FPS,
    dvrk_fps: float = DVRK_FPS,
) -> dict[str, Any]:
    """Measure within-trial Spearman rho between 2D video kinematics and 3D dVRK telemetry."""
    vid_ts = np.asarray(primitives["timestamps_s"], dtype=np.float64)
    d3 = _compute_dvrk_3d_tracks(dvrk, dvrk_fps=dvrk_fps)
    d_ts = d3["timestamps_s"]
    if vid_ts.size < 10 or d_ts.size < 10:
        return {"trial_id": str(primitives.get("video_id", "unknown")), "valid": False, "metrics": {}}

    # Clamp dVRK interpolation strictly inside overlapping time window.
    t_max = float(min(vid_ts[-1], d_ts[-1]))
    in_overlap = vid_ts <= t_max + 1e-6
    ts_ov = vid_ts[in_overlap]
    if ts_ov.size < 10:
        return {"trial_id": str(primitives.get("video_id", "unknown")), "valid": False, "metrics": {}}

    spd_3d = np.interp(ts_ov, d_ts, d3["speed_3d"])
    jerk_3d = np.interp(ts_ov, d_ts, d3["jerk_3d"])
    spr_3d = np.interp(ts_ov, d_ts, d3["spread_3d"])

    centroids = np.asarray(primitives["centroids"], dtype=np.float64)[in_overlap]
    tips = np.asarray(primitives.get("tip_points", primitives["centroids"]), dtype=np.float64)[in_overlap]

    kin_c = compute_kinematic_derivatives(centroids, fps=fps)
    kin_t = compute_kinematic_derivatives(tips, fps=fps)

    metrics = {
        "centroid_raw_speed": _safe_spearman(_row_nanmean(kin_c["raw_vel"]), spd_3d),
        "centroid_smooth_speed": _safe_spearman(_row_nanmean(kin_c["smooth_vel"]), spd_3d),
        "centroid_smooth_jerk": _safe_spearman(_row_nanmean(kin_c["smooth_jerk"]), jerk_3d),
        "tip_raw_speed": _safe_spearman(_row_nanmean(kin_t["raw_vel"]), spd_3d),
        "tip_smooth_speed": _safe_spearman(_row_nanmean(kin_t["smooth_vel"]), spd_3d),
        "tip_smooth_jerk": _safe_spearman(_row_nanmean(kin_t["smooth_jerk"]), jerk_3d),
        "bimanual_spread_centroid": _safe_spearman(_bimanual_spread_2d(kin_c["centroids_smooth"]), spr_3d),
        "bimanual_spread_tip": _safe_spearman(_bimanual_spread_2d(kin_t["centroids_smooth"]), spr_3d),
    }
    return {
        "trial_id": str(primitives.get("video_id", "unknown")),
        "valid": True,
        "num_overlap_frames": int(ts_ov.size),
        "metrics": {k: (round(float(v), 4) if v is not None else None) for k, v in metrics.items()},
    }


def aggregate_dvrk_oracle(trial_oracle_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize within-trial dVRK Spearman rho (median, IQR, one-sided Wilcoxon p)."""
    metric_keys = (
        "centroid_raw_speed",
        "centroid_smooth_speed",
        "centroid_smooth_jerk",
        "tip_raw_speed",
        "tip_smooth_speed",
        "tip_smooth_jerk",
        "bimanual_spread_centroid",
        "bimanual_spread_tip",
    )
    summary: dict[str, dict[str, Any]] = {}
    valid_rows = [r for r in trial_oracle_rows if r.get("valid")]
    for key in metric_keys:
        vals = np.array(
            [float(r["metrics"][key]) for r in valid_rows if r["metrics"].get(key) is not None],
            dtype=np.float64,
        )
        if vals.size == 0:
            summary[key] = {"n": 0, "median": None, "iqr": None, "wilcoxon_p_gt0": None}
            continue
        q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        p_val: float | None = None
        if vals.size >= 3 and np.any(np.abs(vals) > 1e-12):
            try:
                p_val = float(wilcoxon(vals, alternative="greater").pvalue)
            except Exception:
                p_val = None
        summary[key] = {
            "n": int(vals.size),
            "median": round(float(med), 4),
            "iqr": [round(float(q25), 4), round(float(q75), 4)],
            "wilcoxon_p_gt0": round(p_val, 6) if p_val is not None else None,
        }

    c_med = summary["centroid_smooth_speed"]["median"]
    t_med = summary["tip_smooth_speed"]["median"]
    if t_med is not None and (c_med is None or t_med >= c_med):
        preferred = "tip_points"
        primary_key = "tip_smooth_speed"
    else:
        preferred = "centroids"
        primary_key = "centroid_smooth_speed"

    return {
        "num_trials_evaluated": len(valid_rows),
        "preferred_point_source": preferred,
        "primary_speed_metric": primary_key,
        "primary_speed_median_rho": summary[primary_key]["median"],
        "primary_speed_wilcoxon_p": summary[primary_key]["wilcoxon_p_gt0"],
        "summary": summary,
    }


def _finite_or_zero(val: float) -> float:
    return float(val) if np.isfinite(val) else 0.0


def extract_trial_physical_concepts(
    primitives: dict[str, Any],
    *,
    point_source: str = "tip_points",
    fps: float = TARGET_FPS,
    idle_thresh: float = IDLE_SPEED_THRESH,
) -> tuple[np.ndarray, list[str]]:
    """Extract deterministic K=13 length-controlled physical concept vector ``c_i``."""
    pts = np.asarray(
        primitives.get(point_source, primitives["centroids"]),
        dtype=np.float64,
    )
    kin = compute_kinematic_derivatives(pts, fps=fps)
    dur = float(primitives.get("duration_s", pts.shape[0] / max(fps, 1e-6)))
    safe_dur = max(dur, 1.0 / max(fps, 1e-6))

    sm_pos = kin["centroids_smooth"]
    sm_vel = kin["smooth_vel"]
    sm_acc = kin["smooth_acc"]
    sm_jerk = kin["smooth_jerk"]

    # Path economy = total smoothed path length / duration_s (length-invariant average speed).
    total_path = 0.0
    for e in range(sm_pos.shape[1]):
        diffs = np.diff(sm_pos[:, e, :], axis=0)
        ok = np.isfinite(diffs[:, 0]) & np.isfinite(diffs[:, 1])
        if ok.any():
            total_path += float(np.linalg.norm(diffs[ok], axis=1).sum())
    path_economy = total_path / (safe_dur * max(sm_pos.shape[1], 1))

    vel_flat = sm_vel[np.isfinite(sm_vel)]
    acc_flat = sm_acc[np.isfinite(sm_acc)]
    jerk_flat = sm_jerk[np.isfinite(sm_jerk)]

    vel_mean = float(vel_flat.mean()) if vel_flat.size else 0.0
    vel_std = float(vel_flat.std()) if vel_flat.size else 0.0
    vel_p90 = float(np.percentile(vel_flat, 90)) if vel_flat.size else 0.0
    acc_mean = float(acc_flat.mean()) if acc_flat.size else 0.0
    jerk_mean = float(jerk_flat.mean()) if jerk_flat.size else 0.0
    jerk_p90 = float(np.percentile(jerk_flat, 90)) if jerk_flat.size else 0.0
    idle_ratio = float((vel_flat < idle_thresh).mean()) if vel_flat.size else 1.0

    bp_vals: list[float] = []
    for e in range(sm_vel.shape[1]):
        v_ok = np.isfinite(sm_vel[:, e])
        bp_s, _ = compute_welch_bandpower(sm_vel[:, e], v_ok, fps=fps)
        if np.isfinite(bp_s):
            bp_vals.append(bp_s)
    bandpower_3_6hz = float(np.mean(bp_vals)) if bp_vals else 0.0

    spread = _bimanual_spread_2d(sm_pos)
    spr_ok = spread[np.isfinite(spread)]
    bimanual_spread_mean = float(spr_ok.mean()) if spr_ok.size else 0.0

    bimanual_speed_corr = 0.0
    if sm_vel.shape[1] >= 2:
        both = np.isfinite(sm_vel[:, 0]) & np.isfinite(sm_vel[:, 1])
        if int(both.sum()) >= 10:
            v0, v1 = sm_vel[both, 0], sm_vel[both, 1]
            if np.std(v0) > 1e-12 and np.std(v1) > 1e-12:
                bimanual_speed_corr = float(np.corrcoef(v0, v1)[0, 1])

    angles = np.asarray(primitives.get("angles", np.zeros((0,))), dtype=np.float64)
    ang_ok = angles[np.isfinite(angles)]
    if ang_ok.size >= 3:
        # Undirected PCA axes lie in [-pi/2, pi/2]; double angle for circular dispersion.
        r_len = math.hypot(float(np.cos(2.0 * ang_ok).mean()), float(np.sin(2.0 * ang_ok).mean()))
        pca_angle_std = float(math.sqrt(max(0.0, 1.0 - r_len)))
    else:
        pca_angle_std = 0.0

    areas = np.asarray(primitives.get("areas", np.zeros((0,))), dtype=np.float64)
    area_ok = areas[np.isfinite(areas) & (areas > 0.0)]
    mask_area_mean = float(area_ok.mean()) if area_ok.size else 0.0

    vec = np.array(
        [
            _finite_or_zero(path_economy),
            _finite_or_zero(vel_mean),
            _finite_or_zero(vel_std),
            _finite_or_zero(vel_p90),
            _finite_or_zero(acc_mean),
            _finite_or_zero(jerk_mean),
            _finite_or_zero(jerk_p90),
            _finite_or_zero(bandpower_3_6hz),
            _finite_or_zero(idle_ratio),
            _finite_or_zero(bimanual_spread_mean),
            _finite_or_zero(bimanual_speed_corr),
            _finite_or_zero(pca_angle_std),
            _finite_or_zero(mask_area_mean),
        ],
        dtype=np.float32,
    )
    return vec, list(CONCEPT_NAMES)


__all__ = [
    "CONCEPT_NAMES",
    "evaluate_trial_dvrk_oracle",
    "aggregate_dvrk_oracle",
    "extract_trial_physical_concepts",
]
