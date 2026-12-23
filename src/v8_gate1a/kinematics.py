"""Savitzky-Golay denoising & stationary-tool noise-floor gate (SPEC 02 Section 2.2 & 2.4).

Key guarantees:
- ZERO camera-motion stabilization on static JIGSAWS and AIxSuture.
- Linearly interpolates ONLY interior occlusion gaps <= 0.5 s (<= 7 frames @ 15 FPS);
  longer gaps remain strictly NaN-masked so derivatives never bridge long occlusions.
- Applies Savitzky-Golay smoothing (polyorder=3, odd window ~0.5 s) per contiguous valid
  segment BEFORE differentiating velocity, acceleration, and jerk.
- Computes Welch 3-6 Hz bandpower over contiguous valid segments (>= 2.0 s).
- Compares raw vs. smoothed active-to-stationary SNR and emits explicit admissibility flags
  and PASS / PARTIAL / FAIL dual-domain Gate 1A verdicts.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import savgol_filter, welch

from src.v8_gate1a import (
    BANDPOWER_FMAX_HZ,
    BANDPOWER_FMIN_HZ,
    BANDPOWER_MIN_SEG_S,
    DEFAULT_SNR_THRESHOLD,
    GRID_SIZE,
    MAX_INTERP_GAP_S,
    SAVGOL_POLYORDER,
    SAVGOL_WINDOW_S,
    SURVIVAL_PASS_THRESHOLD,
    TARGET_FPS,
    TELEPORT_NORM_THRESHOLD,
)
from src.v8_gate1a.trackers import dilate_14x14_masks, unpack_binary_masks

_EPS = 1e-8
_FULL_DATASET_COUNTS: dict[str, int] = {"jigsaws": 103, "aixsuture": 314}


def _contiguous_true_runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open ``[start, end)`` index ranges of contiguous True values."""
    m = np.asarray(mask_1d, dtype=bool)
    if m.size == 0 or not m.any():
        return []
    padded = np.concatenate(([False], m, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.nonzero(changes == 1)[0]
    ends = np.nonzero(changes == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]


def savgol_window_frames(
    fps: float = TARGET_FPS,
    window_s: float = SAVGOL_WINDOW_S,
    polyorder: int = SAVGOL_POLYORDER,
) -> int:
    """Return an odd Savitzky-Golay window length (frames) spanning ~``window_s`` seconds."""
    win = int(round(float(window_s) * float(fps)))
    if win % 2 == 0:
        win += 1
    min_win = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3
    return max(win, min_win)


def interpolate_short_gaps(
    centroids: np.ndarray,
    fps: float = TARGET_FPS,
    max_gap_s: float = MAX_INTERP_GAP_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate ONLY interior NaN gaps <= ``max_gap_s`` seconds per entity.

    Args:
        centroids: ``float32``/``float64`` array ``[N, E, 2]`` (``NaN`` on missed frames).
        fps: Tracking frame rate (Hz).
        max_gap_s: Maximum gap duration (s) eligible for linear interpolation.

    Returns:
        interp: Array ``[N, E, 2]`` with short interior gaps filled and longer/boundary gaps NaN.
        valid_mask: ``bool`` array ``[N, E]`` marking valid finite frames after short-gap fill.
    """
    arr = np.asarray(centroids, dtype=np.float64).copy()
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"Expected centroids shape [N, E, 2], got {arr.shape}")
    n_frames, n_entities, _ = arr.shape
    max_gap_frames = int(math.floor(float(max_gap_s) * float(fps) + 1e-9))

    for e in range(n_entities):
        valid = np.isfinite(arr[:, e, 0]) & np.isfinite(arr[:, e, 1])
        invalid_runs = _contiguous_true_runs(~valid)
        for s, end in invalid_runs:
            run_len = end - s
            # Leave leading/trailing missing runs and gaps > max_gap_frames strictly masked.
            if s == 0 or end == n_frames or run_len > max_gap_frames:
                arr[s:end, e, :] = np.nan
                continue
            left_idx = s - 1
            right_idx = end
            alpha = np.linspace(0.0, 1.0, run_len + 2, dtype=np.float64)[1:-1, None]
            arr[s:end, e, :] = (1.0 - alpha) * arr[left_idx, e, :] + alpha * arr[right_idx, e, :]

    valid_mask = np.isfinite(arr[:, :, 0]) & np.isfinite(arr[:, :, 1])
    return arr, valid_mask


def _finite_diff_magnitude(pos_xy: np.ndarray, valid_1d: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute velocity, acceleration, and jerk vector magnitudes strictly inside valid runs."""
    n = pos_xy.shape[0]
    vel = np.full((n,), np.nan, dtype=np.float64)
    acc = np.full((n,), np.nan, dtype=np.float64)
    jerk = np.full((n,), np.nan, dtype=np.float64)

    for s, e in _contiguous_true_runs(valid_1d):
        seg = pos_xy[s:e]
        seg_len = e - s
        if seg_len >= 2:
            v = np.gradient(seg, dt, axis=0)
            vel[s:e] = np.linalg.norm(v, axis=1)
        if seg_len >= 3:
            a = np.gradient(v, dt, axis=0)
            acc[s:e] = np.linalg.norm(a, axis=1)
        if seg_len >= 4:
            j = np.gradient(a, dt, axis=0)
            jerk[s:e] = np.linalg.norm(j, axis=1)
    return vel, acc, jerk


def compute_kinematic_derivatives(
    centroids: np.ndarray,
    fps: float = TARGET_FPS,
    max_gap_s: float = MAX_INTERP_GAP_S,
    window_s: float = SAVGOL_WINDOW_S,
    polyorder: int = SAVGOL_POLYORDER,
) -> dict[str, np.ndarray]:
    """Interpolate short gaps and compute raw vs. Savitzky-Golay smoothed kinematics."""
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    interp, valid_mask = interpolate_short_gaps(centroids, fps=fps, max_gap_s=max_gap_s)
    n_frames, n_entities, _ = interp.shape
    dt = 1.0 / float(fps)
    sg_win = savgol_window_frames(fps=fps, window_s=window_s, polyorder=polyorder)

    smoothed = np.full_like(interp, np.nan)
    raw_vel = np.full((n_frames, n_entities), np.nan, dtype=np.float64)
    raw_acc = np.full((n_frames, n_entities), np.nan, dtype=np.float64)
    raw_jerk = np.full((n_frames, n_entities), np.nan, dtype=np.float64)
    sm_vel = np.full((n_frames, n_entities), np.nan, dtype=np.float64)
    sm_acc = np.full((n_frames, n_entities), np.nan, dtype=np.float64)
    sm_jerk = np.full((n_frames, n_entities), np.nan, dtype=np.float64)

    for e in range(n_entities):
        vm = valid_mask[:, e]
        rv, ra, rj = _finite_diff_magnitude(interp[:, e, :], vm, dt)
        raw_vel[:, e] = rv
        raw_acc[:, e] = ra
        raw_jerk[:, e] = rj

        for s, end in _contiguous_true_runs(vm):
            seg_len = end - s
            if seg_len >= sg_win:
                smoothed[s:end, e, 0] = savgol_filter(interp[s:end, e, 0], window_length=sg_win, polyorder=polyorder)
                smoothed[s:end, e, 1] = savgol_filter(interp[s:end, e, 1], window_length=sg_win, polyorder=polyorder)
            elif seg_len >= polyorder + 2:
                local_win = seg_len if seg_len % 2 == 1 else seg_len - 1
                if local_win > polyorder:
                    smoothed[s:end, e, 0] = savgol_filter(interp[s:end, e, 0], window_length=local_win, polyorder=polyorder)
                    smoothed[s:end, e, 1] = savgol_filter(interp[s:end, e, 1], window_length=local_win, polyorder=polyorder)
                else:
                    smoothed[s:end, e, :] = interp[s:end, e, :]
            else:
                smoothed[s:end, e, :] = interp[s:end, e, :]

        sv, sa, sj = _finite_diff_magnitude(smoothed[:, e, :], vm, dt)
        sm_vel[:, e] = sv
        sm_acc[:, e] = sa
        sm_jerk[:, e] = sj

    return {
        "centroids_interp": interp,
        "centroids_smooth": smoothed,
        "valid_mask": valid_mask,
        "raw_vel": raw_vel,
        "raw_acc": raw_acc,
        "raw_jerk": raw_jerk,
        "smooth_vel": sm_vel,
        "smooth_acc": sm_acc,
        "smooth_jerk": sm_jerk,
        "savgol_window_frames": np.array([sg_win], dtype=np.int32),
    }


def _integrate_band(freqs: np.ndarray, psd: np.ndarray, fmin: float, fmax: float) -> float:
    trap_fn = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")
    band = (freqs >= fmin) & (freqs <= fmax)
    if int(band.sum()) < 2:
        # Interpolate endpoints if coarse frequency grid has <2 bins in band.
        if freqs.size < 2:
            return 0.0
        grid = np.linspace(fmin, fmax, 8)
        vals = np.interp(grid, freqs, psd, left=0.0, right=0.0)
        return float(max(trap_fn(vals, grid), 0.0))
    return float(max(trap_fn(psd[band], freqs[band]), 0.0))


def compute_welch_bandpower(
    signal_1d: np.ndarray,
    valid_1d: np.ndarray,
    fps: float = TARGET_FPS,
    fmin: float = BANDPOWER_FMIN_HZ,
    fmax: float = BANDPOWER_FMAX_HZ,
    min_seg_s: float = BANDPOWER_MIN_SEG_S,
) -> tuple[float, np.ndarray]:
    """Compute Welch PSD bandpower in ``[fmin, fmax]`` Hz across contiguous segments >= ``min_seg_s``."""
    sig = np.asarray(signal_1d, dtype=np.float64)
    val = np.asarray(valid_1d, dtype=bool) & np.isfinite(sig)
    n = sig.shape[0]
    track = np.full((n,), np.nan, dtype=np.float64)
    min_len = max(8, int(math.ceil(float(min_seg_s) * float(fps))))

    powers: list[float] = []
    weights: list[int] = []
    for s, e in _contiguous_true_runs(val):
        seg_len = e - s
        if seg_len < min_len:
            continue
        seg = sig[s:e]
        nperseg = min(seg_len, max(min_len, 64))
        freqs, psd = welch(seg - np.mean(seg), fs=float(fps), nperseg=nperseg)
        bp_seg = _integrate_band(freqs, psd, fmin, fmax)
        powers.append(bp_seg)
        weights.append(seg_len)

        # Rolling window track so we can compute active-vs-stationary bandpower SNR.
        step = max(1, min_len // 4)
        counts = np.zeros((seg_len,), dtype=np.float64)
        accum = np.zeros((seg_len,), dtype=np.float64)
        win_starts = list(range(0, seg_len - min_len + 1, step))
        if not win_starts or win_starts[-1] != seg_len - min_len:
            win_starts.append(seg_len - min_len)
        for ws in win_starts:
            we = ws + min_len
            w_seg = seg[ws:we]
            wf, wp = welch(w_seg - np.mean(w_seg), fs=float(fps), nperseg=min_len)
            bp_w = _integrate_band(wf, wp, fmin, fmax)
            accum[ws:we] += bp_w
            counts[ws:we] += 1.0
        nz = counts > 0
        track[s:e][nz] = accum[nz] / counts[nz]

    if not powers:
        return float("nan"), track
    overall = float(np.average(powers, weights=weights))
    return overall, track


def compute_active_stationary_snr(
    values: np.ndarray,
    ref_speed: np.ndarray,
) -> float:
    """Compute ``median(active) / (median(stationary) + eps)`` using top-50% vs lowest-10% speed."""
    v = np.asarray(values, dtype=np.float64).ravel()
    spd = np.asarray(ref_speed, dtype=np.float64).ravel()
    ok = np.isfinite(v) & np.isfinite(spd)
    if int(ok.sum()) < 10:
        return float("nan")
    v_ok = np.abs(v[ok])
    s_ok = spd[ok]
    p10 = float(np.percentile(s_ok, 10))
    p50 = float(np.percentile(s_ok, 50))
    stat_mask = s_ok <= p10
    act_mask = s_ok >= p50
    if not stat_mask.any() or not act_mask.any():
        return float("nan")
    med_stat = float(np.median(v_ok[stat_mask]))
    med_act = float(np.median(v_ok[act_mask]))
    return float(med_act / (med_stat + _EPS))


def compute_id_swap_and_teleport_metrics(
    centroids: np.ndarray,
    teleport_thresh: float = TELEPORT_NORM_THRESHOLD,
) -> dict[str, float]:
    """Measure abrupt single-frame centroid jumps (> 0.15) and left/right bimanual swaps."""
    arr = np.asarray(centroids, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 2 or arr.shape[0] < 2:
        return {
            "teleport_rate": 0.0,
            "lr_swap_rate": 0.0,
            "id_swap_or_jump_rate": 0.0,
            "transitions_checked": 0.0,
        }
    n_frames, n_entities, _ = arr.shape
    total_trans = 0
    teleports = 0
    for e in range(n_entities):
        p0 = arr[:-1, e, :]
        p1 = arr[1:, e, :]
        ok = np.isfinite(p0[:, 0]) & np.isfinite(p0[:, 1]) & np.isfinite(p1[:, 0]) & np.isfinite(p1[:, 1])
        if ok.any():
            dists = np.linalg.norm(p1[ok] - p0[ok], axis=1)
            total_trans += int(ok.sum())
            teleports += int((dists > float(teleport_thresh)).sum())

    bimanual_trans = 0
    lr_swaps = 0
    if n_entities >= 2:
        p0_a, p0_b = arr[:-1, 0, :], arr[:-1, 1, :]
        p1_a, p1_b = arr[1:, 0, :], arr[1:, 1, :]
        both_ok = (
            np.isfinite(p0_a[:, 0]) & np.isfinite(p0_a[:, 1])
            & np.isfinite(p0_b[:, 0]) & np.isfinite(p0_b[:, 1])
            & np.isfinite(p1_a[:, 0]) & np.isfinite(p1_a[:, 1])
            & np.isfinite(p1_b[:, 0]) & np.isfinite(p1_b[:, 1])
        )
        bimanual_trans = int(both_ok.sum())
        if bimanual_trans > 0:
            sign0 = np.sign(p0_a[both_ok, 0] - p0_b[both_ok, 0])
            sign1 = np.sign(p1_a[both_ok, 0] - p1_b[both_ok, 0])
            flipped = (sign0 * sign1) < 0
            stay_dist = np.linalg.norm(p1_a[both_ok] - p0_a[both_ok], axis=1) + np.linalg.norm(
                p1_b[both_ok] - p0_b[both_ok], axis=1
            )
            cross_dist = np.linalg.norm(p1_b[both_ok] - p0_a[both_ok], axis=1) + np.linalg.norm(
                p1_a[both_ok] - p0_b[both_ok], axis=1
            )
            lr_swaps = int((flipped & (cross_dist < stay_dist)).sum())

    tp_rate = float(teleports / max(total_trans, 1))
    sw_rate = float(lr_swaps / max(bimanual_trans, 1))
    return {
        "teleport_rate": round(tp_rate, 6),
        "lr_swap_rate": round(sw_rate, 6),
        "id_swap_or_jump_rate": round(max(tp_rate, sw_rate), 6),
        "transitions_checked": float(total_trans),
    }


def _safe_finite_mean(values: list[float]) -> float | None:
    finite = [float(x) for x in values if x is not None and np.isfinite(x)]
    if not finite:
        return None
    return round(float(np.mean(finite)), 4)


def _safe_finite_median(values: list[float]) -> float | None:
    finite = [float(x) for x in values if x is not None and np.isfinite(x)]
    if not finite:
        return None
    return round(float(np.median(finite)), 4)


def evaluate_ring_coverage(
    masks_14x14_or_tubelets: np.ndarray,
    radii: tuple[int, ...] = (0, 1, 2),
) -> dict[str, dict[str, float]]:
    """Measure active 14x14 patch fraction & empty global-fallback rate for ``r_dil in {0, 1, 2}``."""
    arr = np.asarray(masks_14x14_or_tubelets)
    if arr.ndim == 4:
        # [N, E, 14, 14] -> union per frame [N, 14, 14]
        union = np.any(arr > 0, axis=1).astype(np.uint8)
    elif arr.ndim == 3:
        union = (arr > 0).astype(np.uint8)
    else:
        raise ValueError(f"Expected 3D or 4D mask array, got {arr.shape}")

    out: dict[str, dict[str, float]] = {}
    for r in radii:
        dil, empty_flags = dilate_14x14_masks(union, r_dil=int(r))
        mean_cov = float(dil.mean()) if dil.size > 0 else 0.0
        fb_rate = float(empty_flags.mean()) if empty_flags.size > 0 else 1.0
        out[f"r{r}"] = {
            "mean_active_patch_fraction": round(mean_cov, 5),
            "empty_global_fallback_rate": round(fb_rate, 5),
        }
    return out


def evaluate_clip_noise_floor(
    primitives: dict[str, Any],
    fps: float = TARGET_FPS,
    snr_threshold: float = DEFAULT_SNR_THRESHOLD,
) -> dict[str, Any]:
    """Compute per-clip Gate 1A tracking survival, ID-swap, ring coverage, and SNR metrics."""
    centroids = np.asarray(primitives["centroids"], dtype=np.float64)
    n_frames = int(centroids.shape[0])
    occ = np.asarray(primitives["occlusion_flags"], dtype=bool)
    flood = np.asarray(primitives.get("flood_flags", np.zeros_like(occ, dtype=bool)), dtype=bool)
    flood_rejected_rate = float(flood.mean()) if flood.size > 0 else 0.0
    any_detected = np.any(~occ, axis=1) if occ.size > 0 else np.zeros((n_frames,), dtype=bool)
    survival_rate = float(any_detected.mean()) if n_frames > 0 else 0.0

    kin = compute_kinematic_derivatives(centroids, fps=fps)
    swap_metrics = compute_id_swap_and_teleport_metrics(centroids)

    tip_vel_snr = float("nan")
    tip_jerk_snr = float("nan")
    tip_bp_snr = float("nan")
    if "tip_points" in primitives:
        tips = np.asarray(primitives["tip_points"], dtype=np.float64)
        kin_tip = compute_kinematic_derivatives(tips, fps=fps)
        tip_bp_tracks: list[np.ndarray] = []
        for e in range(tips.shape[1]):
            tv_ok = np.isfinite(kin_tip["smooth_vel"][:, e])
            _, tbp_t = compute_welch_bandpower(kin_tip["smooth_vel"][:, e], tv_ok, fps=fps)
            tip_bp_tracks.append(tbp_t)
        tip_vel_snr = compute_active_stationary_snr(kin_tip["smooth_vel"], kin_tip["smooth_vel"])
        tip_jerk_snr = compute_active_stationary_snr(kin_tip["smooth_jerk"], kin_tip["smooth_vel"])
        tip_bp_snr = (
            compute_active_stationary_snr(np.stack(tip_bp_tracks, axis=1), kin_tip["smooth_vel"])
            if tip_bp_tracks
            else float("nan")
        )

    # Welch 3-6 Hz bandpower on raw vs. smoothed speed tracks per entity.
    raw_bp_tracks: list[np.ndarray] = []
    sm_bp_tracks: list[np.ndarray] = []
    raw_bp_scalars: list[float] = []
    sm_bp_scalars: list[float] = []
    for e in range(centroids.shape[1]):
        rv_ok = np.isfinite(kin["raw_vel"][:, e])
        sv_ok = np.isfinite(kin["smooth_vel"][:, e])
        rbp_s, rbp_t = compute_welch_bandpower(kin["raw_vel"][:, e], rv_ok, fps=fps)
        sbp_s, sbp_t = compute_welch_bandpower(kin["smooth_vel"][:, e], sv_ok, fps=fps)
        if np.isfinite(rbp_s):
            raw_bp_scalars.append(rbp_s)
        if np.isfinite(sbp_s):
            sm_bp_scalars.append(sbp_s)
        raw_bp_tracks.append(rbp_t)
        sm_bp_tracks.append(sbp_t)

    ref_speed = kin["smooth_vel"]
    raw_vel_snr = compute_active_stationary_snr(kin["raw_vel"], ref_speed)
    sm_vel_snr = compute_active_stationary_snr(kin["smooth_vel"], ref_speed)
    raw_jerk_snr = compute_active_stationary_snr(kin["raw_jerk"], ref_speed)
    sm_jerk_snr = compute_active_stationary_snr(kin["smooth_jerk"], ref_speed)
    raw_bp_snr = (
        compute_active_stationary_snr(np.stack(raw_bp_tracks, axis=1), ref_speed) if raw_bp_tracks else float("nan")
    )
    sm_bp_snr = (
        compute_active_stationary_snr(np.stack(sm_bp_tracks, axis=1), ref_speed) if sm_bp_tracks else float("nan")
    )

    # Unpack 14x14 masks & aligned 8x14x14 tubelets if stored bit-packed.
    if "masks_14x14" in primitives:
        masks_14 = np.asarray(primitives["masks_14x14"])
    else:
        shape_14 = tuple(int(v) for v in primitives["masks_14x14_shape"])
        masks_14 = unpack_binary_masks(primitives["masks_14x14_packed"], grid_size=GRID_SIZE).reshape(shape_14)
    frame_ring = evaluate_ring_coverage(masks_14, radii=(0, 1, 2))

    if "window_masks_8x14x14_packed" in primitives and "window_masks_8x14x14_shape" in primitives:
        t_shape = tuple(int(v) for v in primitives["window_masks_8x14x14_shape"])
        tubelets = unpack_binary_masks(primitives["window_masks_8x14x14_packed"], grid_size=GRID_SIZE).reshape(t_shape)
        tubelet_ring = evaluate_ring_coverage(tubelets.reshape(-1, GRID_SIZE, GRID_SIZE), radii=(0, 1, 2))
    else:
        tubelet_ring = frame_ring

    def _clean(val: float) -> float | None:
        return round(float(val), 4) if np.isfinite(val) else None

    return {
        "video_id": str(primitives.get("video_id", "unknown")),
        "tracker": str(primitives.get("tracker", "unknown")),
        "decoder": str(primitives.get("decoder", "unknown")),
        "duration_s": round(float(primitives.get("duration_s", n_frames / max(fps, 1e-6))), 3),
        "num_frames": n_frames,
        "fps_measured": round(float(primitives.get("fps_measured", 0.0)), 3),
        "survival_rate": round(survival_rate, 5),
        "survival_pct": round(100.0 * survival_rate, 2),
        "flood_rejected_rate": round(flood_rejected_rate, 5),
        "id_swap": swap_metrics,
        "ring_coverage_14x14_per_frame": frame_ring,
        "ring_coverage_14x14_tubelets": tubelet_ring,
        "snr_raw": {
            "velocity": _clean(raw_vel_snr),
            "jerk": _clean(raw_jerk_snr),
            "bandpower_3_6hz": _clean(raw_bp_snr),
        },
        "snr_smoothed": {
            "velocity": _clean(sm_vel_snr),
            "jerk": _clean(sm_jerk_snr),
            "bandpower_3_6hz": _clean(sm_bp_snr),
        },
        "snr_smoothed_tip": {
            "velocity": _clean(tip_vel_snr),
            "jerk": _clean(tip_jerk_snr),
            "bandpower_3_6hz": _clean(tip_bp_snr),
        },
        "bandpower_3_6hz_mean": {
            "raw": _safe_finite_mean(raw_bp_scalars),
            "smoothed": _safe_finite_mean(sm_bp_scalars),
        },
        "admissibility": {
            "velocity": bool(
                (np.isfinite(sm_vel_snr) and sm_vel_snr > snr_threshold)
                or (np.isfinite(tip_vel_snr) and tip_vel_snr > snr_threshold)
            ),
            "jerk": bool(
                (np.isfinite(sm_jerk_snr) and sm_jerk_snr > snr_threshold)
                or (np.isfinite(tip_jerk_snr) and tip_jerk_snr > snr_threshold)
            ),
            "bandpower_3_6hz": bool(
                (np.isfinite(sm_bp_snr) and sm_bp_snr > snr_threshold)
                or (np.isfinite(tip_bp_snr) and tip_bp_snr > snr_threshold)
            ),
        },
        "savgol_window_frames": int(kin["savgol_window_frames"][0]),
    }


def aggregate_domain_report(
    domain: str,
    clip_reports: list[dict[str, Any]],
    *,
    full_dataset_count: int | None = None,
    snr_threshold: float = DEFAULT_SNR_THRESHOLD,
    survival_threshold: float = SURVIVAL_PASS_THRESHOLD,
    id_swap_max_rate: float = 0.05,
    avg_clip_duration_s: float | None = None,
    target_fps: float = TARGET_FPS,
) -> dict[str, Any]:
    """Aggregate clip-level metrics into a domain-level Gate 1A report."""
    key = domain.lower().strip()
    n_clips = len(clip_reports)
    full_count = int(full_dataset_count if full_dataset_count is not None else _FULL_DATASET_COUNTS.get(key, max(n_clips, 1)))
    if n_clips == 0:
        return {
            "domain": key,
            "num_clips": 0,
            "status": "NO_DATA",
            "admissibility": {},
        }

    fps_vals = [float(r["fps_measured"]) for r in clip_reports if r.get("fps_measured", 0.0) > 0.0]
    mean_fps = float(np.mean(fps_vals)) if fps_vals else 0.0
    durations = [float(r["duration_s"]) for r in clip_reports if r.get("duration_s", 0.0) > 0.0]
    est_dur_s = float(avg_clip_duration_s if avg_clip_duration_s is not None else (np.mean(durations) if durations else 0.0))
    projected_1gpu_h = (full_count * est_dur_s * target_fps / max(mean_fps, 1e-6)) / 3600.0 if mean_fps > 0 else None
    projected_2gpu_h = projected_1gpu_h / 2.0 if projected_1gpu_h is not None else None

    mean_survival = float(np.mean([float(r["survival_rate"]) for r in clip_reports]))
    mean_flood_rej = float(np.mean([float(r.get("flood_rejected_rate", 0.0)) for r in clip_reports]))
    mean_tp_rate = float(np.mean([float(r["id_swap"]["teleport_rate"]) for r in clip_reports]))
    mean_lr_swap = float(np.mean([float(r["id_swap"]["lr_swap_rate"]) for r in clip_reports]))
    mean_jump = float(np.mean([float(r["id_swap"]["id_swap_or_jump_rate"]) for r in clip_reports]))

    ring_agg: dict[str, dict[str, float]] = {}
    for r_key in ("r0", "r1", "r2"):
        covs = [float(r["ring_coverage_14x14_tubelets"][r_key]["mean_active_patch_fraction"]) for r in clip_reports]
        fbs = [float(r["ring_coverage_14x14_tubelets"][r_key]["empty_global_fallback_rate"]) for r in clip_reports]
        ring_agg[r_key] = {
            "mean_active_patch_fraction": round(float(np.mean(covs)), 5),
            "empty_global_fallback_rate": round(float(np.mean(fbs)), 5),
        }

    def _agg_snr(group: str, metric: str) -> float | None:
        return _safe_finite_median(
            [r[group][metric] for r in clip_reports if group in r and r[group].get(metric) is not None]
        )

    snr_raw = {m: _agg_snr("snr_raw", m) for m in ("velocity", "jerk", "bandpower_3_6hz")}
    snr_sm = {m: _agg_snr("snr_smoothed", m) for m in ("velocity", "jerk", "bandpower_3_6hz")}
    snr_sm_tip = {m: _agg_snr("snr_smoothed_tip", m) for m in ("velocity", "jerk", "bandpower_3_6hz")}

    def _clears(a: float | None, b: float | None) -> bool:
        return bool((a is not None and a > snr_threshold) or (b is not None and b > snr_threshold))

    admit_vel = _clears(snr_sm["velocity"], snr_sm_tip["velocity"])
    admit_jerk = _clears(snr_sm["jerk"], snr_sm_tip["jerk"])
    admit_bp = _clears(snr_sm["bandpower_3_6hz"], snr_sm_tip["bandpower_3_6hz"])
    admit_bimanual = bool(mean_lr_swap <= id_swap_max_rate and mean_tp_rate <= id_swap_max_rate)
    r0_cov = float(ring_agg["r0"]["mean_active_patch_fraction"])
    admit_ring = bool(
        ring_agg["r1"]["empty_global_fallback_rate"] <= (1.0 - survival_threshold + 0.05)
        and 0.005 <= r0_cov <= 0.35
    )

    survival_ok = mean_survival >= survival_threshold
    if survival_ok and admit_ring and admit_vel and admit_jerk and admit_bimanual:
        domain_status = "PASS"
    elif survival_ok and admit_ring and admit_vel:
        domain_status = "PARTIAL"
    else:
        domain_status = "FAIL"

    return {
        "domain": key,
        "num_clips": n_clips,
        "mean_t4_fps": round(mean_fps, 3),
        "projected_full_dataset": {
            "dataset_clips": full_count,
            "assumed_avg_duration_s": round(est_dur_s, 2),
            "target_fps": float(target_fps),
            "projected_hours_1gpu": round(projected_1gpu_h, 2) if projected_1gpu_h is not None else None,
            "projected_hours_2gpu": round(projected_2gpu_h, 2) if projected_2gpu_h is not None else None,
        },
        "survival_rate": round(mean_survival, 5),
        "survival_pct": round(100.0 * mean_survival, 2),
        "survival_pass_target_pct": round(100.0 * survival_threshold, 1),
        "flood_rejected_rate": round(mean_flood_rej, 5),
        "teleport_rate": round(mean_tp_rate, 6),
        "lr_swap_rate": round(mean_lr_swap, 6),
        "id_swap_or_jump_rate": round(mean_jump, 6),
        "ring_coverage_14x14_tubelets": ring_agg,
        "snr_raw_median": snr_raw,
        "snr_smoothed_median": snr_sm,
        "snr_smoothed_tip_median": snr_sm_tip,
        "snr_threshold": float(snr_threshold),
        "admissibility": {
            "admit_velocity": admit_vel,
            "admit_jerk": admit_jerk,
            "admit_bandpower_3_6hz": admit_bp,
            "admit_bimanual_lr": admit_bimanual,
            "admit_peritool_ring": admit_ring,
        },
        "status": domain_status,
        "clips": clip_reports,
    }


def compute_dual_domain_verdict(
    jigsaws_report: dict[str, Any] | None,
    aixsuture_report: dict[str, Any] | None,
) -> dict[str, Any]:
    """Combine JIGSAWS and AIxSuture domain statuses into SPEC 02 Gate 1A verdict."""
    j_status = (jigsaws_report or {}).get("status", "NO_DATA")
    a_status = (aixsuture_report or {}).get("status", "NO_DATA")

    if j_status == "PASS" and a_status == "PASS":
        verdict = "PASS"
        note = "Both JIGSAWS and AIxSuture passed survival (>=80%), ID stability, and smoothed SNR checks."
    elif j_status == "PASS" and a_status in ("PARTIAL", "FAIL") and (aixsuture_report or {}).get("admissibility", {}).get("admit_peritool_ring", False):
        verdict = "PARTIAL"
        note = (
            "JIGSAWS passed cleanly; AIxSuture flagged for graceful degradation "
            "(peritool-ring pooling + ID-invariant macro motion only; drop 3rd-derivative jerk & L/R bimanual features)."
        )
    elif j_status == "NO_DATA" and a_status in ("PASS", "PARTIAL"):
        verdict = a_status
        note = "Evaluated AIxSuture only (JIGSAWS not provided)."
    elif a_status == "NO_DATA" and j_status in ("PASS", "PARTIAL"):
        verdict = j_status
        note = "Evaluated JIGSAWS only (AIxSuture not provided)."
    else:
        verdict = "FAIL"
        note = "Gate 1A failed on one or both domains; swap OD-1 tracker/prompter or prune noisy derivatives."

    return {
        "gate1a_verdict": verdict,
        "jigsaws_status": j_status,
        "aixsuture_status": a_status,
        "note": note,
        "od1_locked": False,
    }


__all__ = [
    "savgol_window_frames",
    "interpolate_short_gaps",
    "compute_kinematic_derivatives",
    "compute_welch_bandpower",
    "compute_active_stationary_snr",
    "compute_id_swap_and_teleport_metrics",
    "evaluate_ring_coverage",
    "evaluate_clip_noise_floor",
    "aggregate_domain_report",
    "compute_dual_domain_verdict",
]
