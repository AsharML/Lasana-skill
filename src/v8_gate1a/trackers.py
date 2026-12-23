"""Pluggable OD-1 tool tracker adapters & on-the-fly 15 FPS decoder (SPEC 02 Section 2.1).

Key guarantees:
- On-the-fly video decoding at 15 FPS using decord with automatic sequential cv2 fallback
  (required for AIxSuture GoPro MP4 seek errors).
- ZERO raw 15 FPS frame caching and ZERO .png/.jpg writes to disk (optional QC overlay strips
  are encoded strictly in memory via cv2.imencode).
- Compact reusable primitives: bit-packed 14x14 per-frame masks & 8x14x14 window-aligned
  tubelet masks (using Gate 0's compute_window_bounds for 1-to-1 SurgMotion-vitl alignment),
  normalized centroids, boxes, areas, PCA orientation angles, confidences, occlusion flags.
- Pluggable adapter interface supporting sam2_vanilla, surgsam2, optional sm_75-safe hooks
  (resurgsam2, surgslot_sam2, ofl_sam2), and deterministic mock tracker for CPU unit tests.
- Open Decision OD-1 is intentionally NOT locked here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
import functools
import importlib.util
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_dilation
import torch

from src.v8_gate0.extract_surgmotion_global import compute_window_bounds
from src.v8_gate1a import (
    GRID_SIZE,
    STRIDE_S,
    TARGET_FPS,
    TUBELET_T,
    WINDOW_S,
    seed_everything,
)
from src.v8_gate1a.prompters import (
    GroundingDINOToolPrompter,
    build_video_init_prompts,
    refine_box_with_metal_and_blue_points,
)

SAM2_VANILLA_HF_REPO = "facebook/sam2.1-hiera-small"
SAM2_VANILLA_FILENAME = "sam2.1_hiera_small.pt"
SAM2_VANILLA_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM2_TINY_HF_REPO = "facebook/sam2.1-hiera-tiny"
SAM2_TINY_FILENAME = "sam2.1_hiera_tiny.pt"
SAM2_TINY_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
SURGSAM2_CONFIG = "configs/sam2/sam2_hiera_s.yaml"
SURGSAM2_FILENAME = "sam2_hiera_s_endo18.pth"
SURGSAM2_ALT_FILENAMES: tuple[str, ...] = ("sam2_hiera_s_endo18.pth", "sam2.1_hiera_s_endo18.pth")
SURGSAM2_GDRIVE_URL = "https://drive.google.com/uc?id=102AsbwpntPfUV96ANO2AWe7L6feskYnM"
SAM2_DEFAULT_CHUNK_FRAMES = 150
MASK_GEOM_SIDE = 256
MAX_VALID_MASK_AREA = 0.20
CHUNK_CARRY_MIN_AREA = 0.0005
CHUNK_CARRY_MAX_AREA = 0.18
QC_OVERLAY_COUNT = 4
ENTITY_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (60, 220, 60),
    (255, 165, 30),
    (50, 90, 255),
    (220, 70, 220),
)


# ---------------------------------------------------------------------------
# Bit-packing, 14x14 grid downsampling, tubelet alignment & dilation helpers
# ---------------------------------------------------------------------------


def pack_binary_masks(masks: np.ndarray) -> np.ndarray:
    """Bit-pack binary masks ``[..., H, W]`` into ``uint8`` ``[..., ceil(H*W/8)]``."""
    arr = (np.asarray(masks) > 0).astype(np.uint8)
    if arr.ndim < 2:
        raise ValueError(f"Expected mask array with ndim >= 2, got shape {arr.shape}")
    lead = arr.shape[:-2]
    flat = arr.reshape(*lead, arr.shape[-2] * arr.shape[-1])
    return np.packbits(flat, axis=-1, bitorder="big")


def unpack_binary_masks(packed: np.ndarray, grid_size: int = GRID_SIZE) -> np.ndarray:
    """Unpack bit-packed ``uint8`` masks back to ``{0, 1}`` ``[..., grid_size, grid_size]``."""
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim < 1:
        raise ValueError(f"Expected packed mask array with ndim >= 1, got shape {arr.shape}")
    n_bits = grid_size * grid_size
    expected_bytes = math.ceil(n_bits / 8)
    if arr.shape[-1] != expected_bytes:
        raise ValueError(
            f"Expected last dim {expected_bytes} bytes for {grid_size}x{grid_size} mask, got {arr.shape[-1]}"
        )
    unpacked = np.unpackbits(arr, axis=-1, bitorder="big")[..., :n_bits]
    return unpacked.reshape(*arr.shape[:-1], grid_size, grid_size).astype(np.uint8)


def downsample_mask_to_14x14(
    mask_hw: np.ndarray,
    grid_size: int = GRID_SIZE,
    center_crop: bool = True,
    area_threshold: float = 0.02,
) -> np.ndarray:
    """Downsample a binary mask to ``grid_size x grid_size`` aligned to SurgMotion center-crop."""
    m = (np.asarray(mask_hw) > 0).astype(np.float32)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D mask [H, W], got shape {m.shape}")
    h, w = m.shape
    if h < 1 or w < 1:
        return np.zeros((grid_size, grid_size), dtype=np.uint8)
    if center_crop and h != w:
        side = min(h, w)
        left = (w - side) // 2
        top = (h - side) // 2
        m = m[top : top + side, left : left + side]
    resized = cv2.resize(m, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
    return (resized > area_threshold).astype(np.uint8)


def build_window_tubelet_masks(
    masks_14x14: np.ndarray,
    timestamps_s: np.ndarray,
    duration_s: float,
    window_s: float = WINDOW_S,
    stride_s: float = STRIDE_S,
    tubelet_t: int = TUBELET_T,
) -> tuple[np.ndarray, np.ndarray]:
    """Align per-frame ``[N, E, 14, 14]`` masks to SurgMotion ``[T_i, 8, 14, 14]`` tubelets."""
    arr = np.asarray(masks_14x14)
    ts = np.asarray(timestamps_s, dtype=np.float32)
    if arr.ndim == 4:
        union_n = np.any(arr > 0, axis=1)  # [N, 14, 14]
    elif arr.ndim == 3:
        union_n = arr > 0
    else:
        raise ValueError(f"Expected [N, E, H, W] or [N, H, W] masks, got {arr.shape}")

    n_frames, grid_h, grid_w = union_n.shape
    if ts.shape[0] != n_frames:
        raise ValueError(f"Timestamp count {ts.shape[0]} != frame count {n_frames}")
    safe_dur = float(duration_s) if np.isfinite(duration_s) and duration_s > 0.0 else max(float(ts[-1]) if n_frames else 1.0, 1.0 / TARGET_FPS)
    bounds = compute_window_bounds(safe_dur, window_s=window_s, stride_s=stride_s)
    num_windows = bounds.shape[0]
    out = np.zeros((num_windows, tubelet_t, grid_h, grid_w), dtype=np.uint8)
    if n_frames == 0:
        return out, bounds.astype(np.float32)

    for w_idx, (s_t, e_t) in enumerate(bounds):
        edges = np.linspace(float(s_t), float(e_t), tubelet_t + 1)
        for b_idx in range(tubelet_t):
            b_start = float(edges[b_idx])
            b_end = float(edges[b_idx + 1])
            if b_idx == tubelet_t - 1:
                sel = (ts >= b_start - 1e-6) & (ts <= b_end + 1e-6)
            else:
                sel = (ts >= b_start - 1e-6) & (ts < b_end - 1e-6)
            if np.any(sel):
                out[w_idx, b_idx] = np.any(union_n[sel], axis=0).astype(np.uint8)
            else:
                mid = 0.5 * (b_start + b_end)
                nearest = int(np.argmin(np.abs(ts - mid)))
                # Only borrow nearest frame if within half a bin width; otherwise keep empty.
                half_bin = max(0.5 * (b_end - b_start), 1.0 / TARGET_FPS)
                if abs(float(ts[nearest]) - mid) <= half_bin:
                    out[w_idx, b_idx] = union_n[nearest].astype(np.uint8)
    return out, bounds.astype(np.float32)


def dilate_14x14_masks(masks: np.ndarray, r_dil: int) -> tuple[np.ndarray, np.ndarray]:
    """Morphologically dilate ``[..., H, W]`` binary masks by radius ``r_dil``.

    Returns:
        dilated: ``uint8`` binary mask of identical shape.
        empty_fallback_flags: ``bool`` array of shape ``masks.shape[:-2]`` marking slices
            where ``sum(R_t) == 0`` (triggering Pass-2 global-token fallback).
    """
    if r_dil < 0:
        raise ValueError(f"r_dil must be >= 0, got {r_dil}")
    base = (np.asarray(masks) > 0).astype(bool)
    if base.ndim < 2:
        raise ValueError(f"Expected masks with ndim >= 2, got {base.shape}")
    if r_dil == 0:
        dilated = base.astype(np.uint8)
    else:
        struct = np.ones((2 * r_dil + 1, 2 * r_dil + 1), dtype=bool)
        lead = base.shape[:-2]
        h, w = base.shape[-2], base.shape[-1]
        flat = base.reshape(-1, h, w)
        out = np.zeros_like(flat, dtype=bool)
        for i in range(flat.shape[0]):
            if flat[i].any():
                out[i] = binary_dilation(flat[i], structure=struct)
        dilated = out.reshape(*lead, h, w).astype(np.uint8)
    empty_fallback = dilated.sum(axis=(-2, -1)) == 0
    return dilated, empty_fallback


# ---------------------------------------------------------------------------
# Mask geometry extraction & in-memory QC overlay strip rendering
# ---------------------------------------------------------------------------


def _lowres_geom_hw(orig_h: int, orig_w: int, max_side: int = MASK_GEOM_SIDE) -> tuple[int, int]:
    """Compute aspect-ratio-preserving low-res mask size (e.g. 144x256 for 1080p, 192x256 for 480p)."""
    if orig_h <= max_side and orig_w <= max_side:
        return max(1, orig_h), max(1, orig_w)
    scale = float(max_side) / float(max(orig_h, orig_w, 1))
    gh = max(16, int(round(orig_h * scale)))
    gw = max(16, int(round(orig_w * scale)))
    return gh, gw


def extract_mask_geometry(
    mask_hw: np.ndarray,
    *,
    max_valid_area: float = MAX_VALID_MASK_AREA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, bool, bool]:
    """Compute normalized centroid, PCA distal tip, box, area, PCA angle, occluded & flooded flags.

    Masks exceeding ``max_valid_area`` (>20% of the frame) are rejected as background/drape
    floods (``occluded=True, flooded=True`` and ``NaN`` geometry).
    """
    ys, xs = np.nonzero(mask_hw)
    h, w = mask_hw.shape[:2]
    nan2 = np.array([np.nan, np.nan], dtype=np.float32)
    nan4 = np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
    if ys.size == 0 or h < 1 or w < 1:
        return nan2, nan2.copy(), nan4, 0.0, float("nan"), True, False

    area_ratio = float(ys.size) / float(h * w)
    if area_ratio > float(max_valid_area):
        return nan2, nan2.copy(), nan4, area_ratio, float("nan"), True, True

    denom_w = float(max(w - 1, 1))
    denom_h = float(max(h - 1, 1))
    cx = float(xs.mean()) / denom_w if w > 1 else 0.5
    cy = float(ys.mean()) / denom_h if h > 1 else 0.5
    x1 = float(xs.min()) / denom_w if w > 1 else 0.0
    y1 = float(ys.min()) / denom_h if h > 1 else 0.0
    x2 = float(xs.max()) / denom_w if w > 1 else 1.0
    y2 = float(ys.max()) / denom_h if h > 1 else 1.0
    centroid = np.array([cx, cy], dtype=np.float32)
    tip = centroid.copy()

    angle_rad = 0.0
    n_pts = int(ys.size)
    if n_pts >= 3:
        pts_px = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        mean_px = pts_px.mean(axis=0, keepdims=True)
        centered = pts_px - mean_px
        cov = (centered.T @ centered) / float(max(n_pts - 1, 1))
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        angle_rad = float(math.atan2(principal[1], principal[0]))
        if angle_rad > math.pi / 2.0:
            angle_rad -= math.pi
        elif angle_rad < -math.pi / 2.0:
            angle_rad += math.pi

        # Distal tip: outlier-trimmed fixed-cap pixels at each shaft extremity, picking the
        # inward-pointing extremity closest to workspace center (0.5, 0.5). Invariant to
        # partial hand/glove occlusion along the proximal tool shaft.
        proj = centered @ principal
        order = np.argsort(proj)
        trim = min(3, n_pts // 200) if n_pts >= 60 else 0
        k_tip = min(12, max(1, n_pts - 2 * trim))
        lo_px = pts_px[order[trim : trim + k_tip]].mean(axis=0)
        hi_px = pts_px[order[n_pts - trim - k_tip : n_pts - trim]].mean(axis=0)
        lo_norm = np.array([lo_px[0] / denom_w if w > 1 else 0.5, lo_px[1] / denom_h if h > 1 else 0.5], dtype=np.float32)
        hi_norm = np.array([hi_px[0] / denom_w if w > 1 else 0.5, hi_px[1] / denom_h if h > 1 else 0.5], dtype=np.float32)
        ws_center = np.array([0.5, 0.5], dtype=np.float32)
        tip = lo_norm if float(np.linalg.norm(lo_norm - ws_center)) <= float(np.linalg.norm(hi_norm - ws_center)) else hi_norm

    box = np.array([x1, y1, x2, y2], dtype=np.float32)
    return centroid, tip, box, area_ratio, angle_rad, False, False


def render_qc_overlay_jpeg(
    frame_rgb: np.ndarray,
    masks_ehw: np.ndarray,
    *,
    label: str = "",
    tip_points_e2: np.ndarray | None = None,
    prompt_boxes_norm: list[list[float]] | None = None,
    prompt_points_norm: list[list[list[float]]] | None = None,
    prompt_point_labels: list[list[int]] | None = None,
    max_width: int = 480,
    jpeg_quality: int = 75,
) -> bytes:
    """Render a compact mask + tip + prompt overlay strictly in memory and return JPEG bytes."""
    h, w = frame_rgb.shape[:2]
    scale = min(1.0, float(max_width) / float(max(w, 1)))
    if scale < 1.0:
        out_w = max(64, int(round(w * scale)))
        out_h = max(64, int(round(h * scale)))
        canvas = cv2.resize(frame_rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    else:
        canvas = frame_rgb.copy()
        out_h, out_w = h, w

    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR).astype(np.float32)
    for e_idx in range(masks_ehw.shape[0]):
        m = (masks_ehw[e_idx] > 0).astype(np.uint8)
        if m.shape != (out_h, out_w):
            m = cv2.resize(m, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        if not m.any():
            continue
        color = np.array(ENTITY_COLORS_BGR[e_idx % len(ENTITY_COLORS_BGR)], dtype=np.float32)
        sel = m > 0
        bgr[sel] = 0.58 * bgr[sel] + 0.42 * color

    img = np.clip(bgr, 0, 255).astype(np.uint8)
    if prompt_boxes_norm:
        for e_idx, b_norm in enumerate(prompt_boxes_norm):
            col = ENTITY_COLORS_BGR[e_idx % len(ENTITY_COLORS_BGR)]
            p1 = (int(round(b_norm[0] * (out_w - 1))), int(round(b_norm[1] * (out_h - 1))))
            p2 = (int(round(b_norm[2] * (out_w - 1))), int(round(b_norm[3] * (out_h - 1))))
            cv2.rectangle(img, p1, p2, col, 1, cv2.LINE_AA)
    if prompt_points_norm and prompt_point_labels:
        for pts_e, lbls_e in zip(prompt_points_norm, prompt_point_labels):
            for pt, lbl in zip(pts_e, lbls_e):
                px = int(round(pt[0] * (out_w - 1)))
                py = int(round(pt[1] * (out_h - 1)))
                pt_col = (40, 245, 40) if int(lbl) == 1 else (40, 40, 245)
                cv2.circle(img, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (px, py), 3, pt_col, -1, cv2.LINE_AA)
    if tip_points_e2 is not None:
        tips = np.asarray(tip_points_e2, dtype=np.float32)
        for e_idx in range(tips.shape[0]):
            if np.all(np.isfinite(tips[e_idx])):
                tx = int(round(float(tips[e_idx, 0]) * (out_w - 1)))
                ty = int(round(float(tips[e_idx, 1]) * (out_h - 1)))
                cv2.drawMarker(img, (tx, ty), (255, 255, 0), cv2.MARKER_CROSS, 9, 2, cv2.LINE_AA)

    if label:
        cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed for in-memory QC overlay.")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# On-the-fly 15 FPS decoding (decord with automatic sequential cv2 fallback)
# ---------------------------------------------------------------------------


def sample_15fps_indices(
    total_frames: int,
    native_fps: float,
    target_fps: float = TARGET_FPS,
    max_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute monotonic frame indices & timestamps (s) for sampling at ``target_fps``."""
    if total_frames < 1 or not np.isfinite(native_fps) or native_fps <= 0.0:
        raise ValueError(f"Invalid video metadata: total_frames={total_frames}, native_fps={native_fps}")
    if not np.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")
    duration_s = float(total_frames / native_fps)
    eff_fps = min(float(target_fps), float(native_fps))
    n_target = max(1, int(math.floor(duration_s * eff_fps + 1e-6)))
    if max_frames is not None:
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}")
        n_target = min(n_target, int(max_frames))

    if n_target == 1:
        idxs = np.array([0], dtype=np.int64)
    else:
        times = np.arange(n_target, dtype=np.float64) / eff_fps
        idxs = np.clip(np.rint(times * native_fps).astype(np.int64), 0, total_frames - 1)
    timestamps_s = (idxs.astype(np.float64) / float(native_fps)).astype(np.float32)
    return idxs, timestamps_s, duration_s


def iter_video_chunks_15fps(
    video_path: Path,
    target_fps: float = TARGET_FPS,
    max_frames: int | None = None,
    chunk_size: int = SAM2_DEFAULT_CHUNK_FRAMES,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]]:
    """Stream video frames at ``target_fps`` in bounded RAM chunks (zero PNG writes).

    Uses ``decord`` first; on any error (including GoPro MP4 seek errors in ``get_batch``)
    before yielding chunks, cleanly falls back to single-pass sequential ``cv2.VideoCapture``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    vp = Path(video_path)

    # Attempt decord in memory (buffer only first chunk before committing to avoid partial yields).
    decord_ok = False
    first_chunk: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None = None
    vr_ref: Any = None
    idxs_ref: np.ndarray | None = None
    ts_ref: np.ndarray | None = None
    meta_ref: dict[str, Any] = {}
    try:
        import decord  # type: ignore

        vr = decord.VideoReader(str(vp), ctx=decord.cpu(0))
        total_frames = len(vr)
        native_fps = float(vr.get_avg_fps())
        if total_frames > 0 and np.isfinite(native_fps) and native_fps > 0.0:
            idxs, ts, duration_s = sample_15fps_indices(total_frames, native_fps, target_fps, max_frames)
            c_idxs = idxs[:chunk_size]
            c_ts = ts[:chunk_size]
            batch = vr.get_batch(c_idxs.tolist()).asnumpy().astype(np.uint8)
            h, w = int(batch.shape[1]), int(batch.shape[2])
            meta_ref = {
                "duration_s": float(duration_s),
                "native_fps": float(native_fps),
                "total_frames": int(total_frames),
                "height": h,
                "width": w,
                "n_target_frames": int(idxs.shape[0]),
                "decoder": "decord",
            }
            first_chunk = (c_idxs, c_ts, batch, meta_ref)
            vr_ref = vr
            idxs_ref = idxs
            ts_ref = ts
            decord_ok = True
    except Exception as exc:
        print(f"decord failed on {vp.name} ({type(exc).__name__}); falling back to sequential cv2.", flush=True)

    if decord_ok and first_chunk is not None and vr_ref is not None and idxs_ref is not None and ts_ref is not None:
        yield first_chunk
        for start in range(chunk_size, idxs_ref.shape[0], chunk_size):
            end = min(start + chunk_size, idxs_ref.shape[0])
            c_idxs = idxs_ref[start:end]
            c_ts = ts_ref[start:end]
            batch = vr_ref.get_batch(c_idxs.tolist()).asnumpy().astype(np.uint8)
            yield c_idxs, c_ts, batch, meta_ref
        return

    # Sequential single-pass cv2 fallback (no CAP_PROP_POS_FRAMES seeking).
    cap = cv2.VideoCapture(str(vp))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video: {vp}")
        native_fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(native_fps) or native_fps <= 0.0:
            native_fps = float(target_fps)
        if total_frames < 1:
            # Unknown container length: decode sequentially at stride = round(native/target).
            step = max(1, int(round(native_fps / target_fps)))
            buf_idxs: list[int] = []
            buf_ts: list[float] = []
            buf_frames: list[np.ndarray] = []
            cur_idx = 0
            yielded = 0
            meta_dyn: dict[str, Any] = {
                "duration_s": 0.0,
                "native_fps": float(native_fps),
                "total_frames": 0,
                "height": 0,
                "width": 0,
                "n_target_frames": 0,
                "decoder": "cv2",
            }
            while True:
                if max_frames is not None and yielded + len(buf_frames) >= max_frames:
                    break
                ok, bgr = cap.read()
                if not ok:
                    break
                if cur_idx % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)
                    if meta_dyn["height"] == 0:
                        meta_dyn["height"], meta_dyn["width"] = int(rgb.shape[0]), int(rgb.shape[1])
                    buf_idxs.append(cur_idx)
                    buf_ts.append(float(cur_idx / native_fps))
                    buf_frames.append(rgb)
                    if len(buf_frames) >= chunk_size:
                        yielded += len(buf_frames)
                        yield (
                            np.array(buf_idxs, dtype=np.int64),
                            np.array(buf_ts, dtype=np.float32),
                            np.stack(buf_frames, axis=0),
                            meta_dyn,
                        )
                        buf_idxs.clear()
                        buf_ts.clear()
                        buf_frames.clear()
                cur_idx += 1
            meta_dyn["total_frames"] = cur_idx
            meta_dyn["duration_s"] = float(cur_idx / native_fps)
            meta_dyn["n_target_frames"] = yielded + len(buf_frames)
            if buf_frames:
                yield (
                    np.array(buf_idxs, dtype=np.int64),
                    np.array(buf_ts, dtype=np.float32),
                    np.stack(buf_frames, axis=0),
                    meta_dyn,
                )
            elif yielded == 0:
                raise OSError(f"Failed to decode any frame from {vp}")
            return

        idxs, ts, duration_s = sample_15fps_indices(total_frames, native_fps, target_fps, max_frames)
        # Map each source frame index -> list of output positions (handles rare duplicate indices).
        idx_to_positions: dict[int, list[int]] = {}
        for out_pos, src_idx in enumerate(idxs.tolist()):
            idx_to_positions.setdefault(src_idx, []).append(out_pos)
        max_needed = int(idxs[-1])

        buf_idxs_list: list[int] = []
        buf_ts_list: list[float] = []
        buf_frames_list: list[np.ndarray] = []
        meta_cv2: dict[str, Any] = {
            "duration_s": float(duration_s),
            "native_fps": float(native_fps),
            "total_frames": int(total_frames),
            "height": 0,
            "width": 0,
            "n_target_frames": int(idxs.shape[0]),
            "decoder": "cv2",
        }
        cur_idx = 0
        yielded_any = False
        while cur_idx <= max_needed:
            ok, bgr = cap.read()
            if not ok:
                break
            positions = idx_to_positions.get(cur_idx)
            if positions:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)
                if meta_cv2["height"] == 0:
                    meta_cv2["height"], meta_cv2["width"] = int(rgb.shape[0]), int(rgb.shape[1])
                for out_pos in positions:
                    buf_idxs_list.append(int(idxs[out_pos]))
                    buf_ts_list.append(float(ts[out_pos]))
                    buf_frames_list.append(rgb)
                    if len(buf_frames_list) >= chunk_size:
                        yielded_any = True
                        yield (
                            np.array(buf_idxs_list, dtype=np.int64),
                            np.array(buf_ts_list, dtype=np.float32),
                            np.stack(buf_frames_list, axis=0),
                            meta_cv2,
                        )
                        buf_idxs_list.clear()
                        buf_ts_list.clear()
                        buf_frames_list.clear()
            cur_idx += 1

        if buf_frames_list:
            yielded_any = True
            yield (
                np.array(buf_idxs_list, dtype=np.int64),
                np.array(buf_ts_list, dtype=np.float32),
                np.stack(buf_frames_list, axis=0),
                meta_cv2,
            )
        if not yielded_any:
            raise OSError(f"Failed to decode any frame from {vp}")
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Deterministic shared Frame-0 prompt initializer (identical across trackers)
# ---------------------------------------------------------------------------


def generate_shared_frame0_prompts(
    frame0_rgb: np.ndarray,
    user_prompts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return deterministic normalized Frame-0 boxes shared across Phase 0b trackers."""
    if user_prompts is not None and user_prompts.get("boxes_norm"):
        boxes = [[float(v) for v in b] for b in user_prompts["boxes_norm"]]
        names = list(user_prompts.get("entity_names") or [f"tool_{i}" for i in range(len(boxes))])
        return {
            "boxes_norm": boxes,
            "entity_names": names,
            "source": str(user_prompts.get("source", "user_supplied")),
        }

    gray = cv2.cvtColor(frame0_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape[:2]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    defaults = (
        [0.06, 0.22, 0.46, 0.84],
        [0.54, 0.22, 0.94, 0.84],
    )
    boxes_out: list[list[float]] = []
    half_w = max(w // 2, 1)
    for side_idx, (x0, x1) in enumerate(((0, half_w), (half_w, w))):
        roi = mag[:, x0:x1]
        if roi.size == 0 or float(roi.max()) <= 1e-6:
            boxes_out.append(defaults[side_idx])
            continue
        thresh = float(np.percentile(roi, 88))
        ys, xs = np.nonzero(roi >= thresh)
        if ys.size < 20:
            boxes_out.append(defaults[side_idx])
            continue
        bx1 = float(np.clip((x0 + np.percentile(xs, 10)) / max(w - 1, 1), 0.02, 0.90))
        bx2 = float(np.clip((x0 + np.percentile(xs, 90)) / max(w - 1, 1), bx1 + 0.08, 0.98))
        by1 = float(np.clip(np.percentile(ys, 10) / max(h - 1, 1), 0.02, 0.90))
        by2 = float(np.clip(np.percentile(ys, 90) / max(h - 1, 1), by1 + 0.08, 0.98))
        boxes_out.append([round(bx1, 4), round(by1, 4), round(bx2, 4), round(by2, 4)])

    return {
        "boxes_norm": boxes_out,
        "entity_names": ["tool_left", "tool_right"],
        "source": "auto_frame0_salience",
    }


def load_first_frame_rgb(video_path: Path) -> np.ndarray:
    """Decode only Frame 0 in memory for deterministic prompt initialization."""
    for _, _, frames, _ in iter_video_chunks_15fps(video_path, target_fps=TARGET_FPS, max_frames=1, chunk_size=1):
        return frames[0]
    raise OSError(f"Could not read Frame 0 from {video_path}")


# ---------------------------------------------------------------------------
# Checkpoint pre-staging (parent process only — avoids multi-GPU race conditions)
# ---------------------------------------------------------------------------


def _search_mounted_checkpoint(filename: str, search_roots: tuple[Path, ...] = (Path("/kaggle/input"),)) -> Path | None:
    for root in search_roots:
        if not root.is_dir():
            continue
        for p in root.rglob(filename):
            if p.is_file():
                return p
    return None


def prestage_tracker_weights(
    tracker_name: str,
    weights_dir: Path,
    ckpt_path: Path | None = None,
) -> Path | None:
    """Download or locate tracker checkpoint once in the parent process before spawning workers."""
    name = tracker_name.lower().strip()
    if name in ("mock", "resurgsam2", "surgslot_sam2", "ofl_sam2"):
        return ckpt_path
    if ckpt_path is not None:
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"Explicit checkpoint for {name} not found: {ckpt_path}")
        return Path(ckpt_path)

    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    if name in ("sam2_vanilla", "sam2_tiny_512"):
        repo_id = SAM2_TINY_HF_REPO if name == "sam2_tiny_512" else SAM2_VANILLA_HF_REPO
        fname = SAM2_TINY_FILENAME if name == "sam2_tiny_512" else SAM2_VANILLA_FILENAME
        local_hit = weights_dir / fname
        if local_hit.is_file():
            return local_hit
        mounted = _search_mounted_checkpoint(fname)
        if mounted is not None:
            return mounted
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                local_dir=str(weights_dir),
            )
        )

    if name == "surgsam2":
        for fname in SURGSAM2_ALT_FILENAMES:
            local_hit = weights_dir / fname
            if local_hit.is_file():
                return local_hit
            mounted = _search_mounted_checkpoint(fname)
            if mounted is not None:
                return mounted
        out_path = weights_dir / SURGSAM2_FILENAME
        import gdown  # type: ignore

        gdown.download(SURGSAM2_GDRIVE_URL, str(out_path), quiet=False)
        if not out_path.is_file():
            raise RuntimeError(f"Failed to download SurgSAM-2 checkpoint to {out_path}")
        return out_path

    raise ValueError(f"Unknown tracker name: {tracker_name}")


# ---------------------------------------------------------------------------
# Pluggable BaseToolTracker & OD-1 Candidate Adapters
# ---------------------------------------------------------------------------


class BaseToolTracker(ABC):
    """Abstract interface for OD-1 surgical tool tracker candidates."""

    name: str = "base"

    def __init__(self, device: str = "cpu", seed: int = 42) -> None:
        self.device = device
        self.seed = seed

    def check_compatibility(self, device: str | None = None) -> dict[str, Any]:
        target = device or self.device
        return {"tracker": self.name, "device": target, "compatible": True, "status": "ok", "reason": ""}

    @abstractmethod
    def track_video(
        self,
        video_path: Path,
        fps: float = TARGET_FPS,
        init_prompts: dict[str, Any] | None = None,
        max_frames: int | None = None,
        domain: str = "auto",
    ) -> dict[str, Any]:
        """Track surgical tools in ``video_path`` and return compact reusable primitives."""

    def _finalize_primitives(
        self,
        *,
        video_path: Path,
        timestamps_s: np.ndarray,
        duration_s: float,
        masks_14x14: np.ndarray,
        centroids: np.ndarray,
        tip_points: np.ndarray,
        boxes: np.ndarray,
        areas: np.ndarray,
        angles: np.ndarray,
        confidences: np.ndarray,
        occlusion_flags: np.ndarray,
        flood_flags: np.ndarray,
        elapsed_s: float,
        decoder: str,
        init_prompts: dict[str, Any],
        qc_overlays_jpeg: list[tuple[int, bytes]],
    ) -> dict[str, Any]:
        n_frames = int(timestamps_s.shape[0])
        masks_u8 = (np.asarray(masks_14x14) > 0).astype(np.uint8)
        ts_arr = np.asarray(timestamps_s, dtype=np.float32)
        # Clamp tubelet horizon to decoded range when --max-frames truncates a clip so
        # empty_global_fallback_rate reflects actual tracking coverage, not un-decoded tails.
        tubelet_dur = float(duration_s)
        if ts_arr.size > 0 and float(ts_arr[-1]) + 2.0 < float(duration_s):
            tubelet_dur = max(float(ts_arr[-1]) + 1.0 / TARGET_FPS, 1.0 / TARGET_FPS)
        tubelets_u8, window_bounds = build_window_tubelet_masks(
            masks_u8,
            ts_arr,
            duration_s=tubelet_dur,
            window_s=WINDOW_S,
            stride_s=STRIDE_S,
            tubelet_t=TUBELET_T,
        )
        fps_measured = float(n_frames / max(elapsed_s, 1e-6))
        flood_arr = np.asarray(flood_flags, dtype=bool)
        return {
            "tracker": self.name,
            "device": self.device,
            "compatibility": self.check_compatibility(self.device),
            "video_id": Path(video_path).stem,
            "decoder": decoder,
            "duration_s": float(duration_s),
            "fps_measured": round(fps_measured, 3),
            "elapsed_s": round(float(elapsed_s), 3),
            "num_frames": n_frames,
            "num_entities": int(masks_u8.shape[1]),
            "timestamps_s": np.asarray(timestamps_s, dtype=np.float32),
            "masks_14x14_packed": pack_binary_masks(masks_u8),
            "masks_14x14_shape": np.array(masks_u8.shape, dtype=np.int32),
            "window_masks_8x14x14_packed": pack_binary_masks(tubelets_u8),
            "window_masks_8x14x14_shape": np.array(tubelets_u8.shape, dtype=np.int32),
            "window_bounds": window_bounds.astype(np.float32),
            "centroids": np.asarray(centroids, dtype=np.float32),
            "tip_points": np.asarray(tip_points, dtype=np.float32),
            "boxes": np.asarray(boxes, dtype=np.float32),
            "areas": np.asarray(areas, dtype=np.float32),
            "angles": np.asarray(angles, dtype=np.float32),
            "confidences": np.asarray(confidences, dtype=np.float32),
            "occlusion_flags": np.asarray(occlusion_flags, dtype=bool),
            "flood_flags": flood_arr,
            "flood_rejected_rate": round(float(flood_arr.mean()) if flood_arr.size else 0.0, 5),
            "init_prompts_source": str(init_prompts.get("source", "auto")),
            "qc_overlays_jpeg": qc_overlays_jpeg,
        }


class MockToolTracker(BaseToolTracker):
    """Deterministic CPU-friendly tracker stub for local unit tests and --dry-run."""

    name = "mock"

    def __init__(
        self,
        device: str = "cpu",
        seed: int = 42,
        variant_tag: str = "mock",
        prompter_mode: str = "auto_salience",
    ) -> None:
        super().__init__(device=device, seed=seed)
        self.name = variant_tag
        self.prompter_mode = prompter_mode

    def track_video(
        self,
        video_path: Path,
        fps: float = TARGET_FPS,
        init_prompts: dict[str, Any] | None = None,
        max_frames: int | None = None,
        domain: str = "auto",
    ) -> dict[str, Any]:
        seed_everything(self.seed)
        t0 = time.monotonic()
        rng = np.random.default_rng(self.seed + (hash(Path(video_path).stem) & 0xFFFF))

        all_ts: list[np.ndarray] = []
        masks_14_list: list[np.ndarray] = []
        centroids_list: list[np.ndarray] = []
        tips_list: list[np.ndarray] = []
        boxes_list: list[np.ndarray] = []
        areas_list: list[np.ndarray] = []
        angles_list: list[np.ndarray] = []
        confs_list: list[np.ndarray] = []
        occs_list: list[np.ndarray] = []
        floods_list: list[np.ndarray] = []
        qc_overlays: list[tuple[int, bytes]] = []

        resolved_prompts: dict[str, Any] | None = None
        duration_s = 0.0
        decoder = "cv2"
        global_idx = 0

        for _, c_ts, c_frames, meta in iter_video_chunks_15fps(
            video_path, target_fps=fps, max_frames=max_frames, chunk_size=150
        ):
            duration_s = float(meta["duration_s"])
            decoder = str(meta["decoder"])
            n_total = int(meta["n_target_frames"])
            overlay_targets = set(np.linspace(0, max(n_total - 1, 0), min(QC_OVERLAY_COUNT, max(n_total, 1)), dtype=int).tolist())
            if resolved_prompts is None:
                resolved_prompts = build_video_init_prompts(
                    c_frames,
                    c_ts,
                    prompter_mode="auto_salience",
                    domain=domain,
                    user_prompts=init_prompts,
                )

            all_ts.append(c_ts)
            h, w = c_frames.shape[1], c_frames.shape[2]
            num_entities = len(resolved_prompts["boxes_norm"])

            for local_i in range(c_frames.shape[0]):
                t_val = float(c_ts[local_i])
                frame_masks_14 = np.zeros((num_entities, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
                frame_masks_hw = np.zeros((num_entities, h, w), dtype=np.uint8)
                frame_c = np.full((num_entities, 2), np.nan, dtype=np.float32)
                frame_tip = np.full((num_entities, 2), np.nan, dtype=np.float32)
                frame_b = np.full((num_entities, 4), np.nan, dtype=np.float32)
                frame_a = np.zeros((num_entities,), dtype=np.float32)
                frame_ang = np.full((num_entities,), np.nan, dtype=np.float32)
                frame_conf = np.zeros((num_entities,), dtype=np.float32)
                frame_occ = np.ones((num_entities,), dtype=bool)
                frame_flood = np.zeros((num_entities,), dtype=bool)

                # Deterministic active + stationary phases for realistic SNR tests.
                phase = (global_idx % 60) / 60.0
                active_factor = 0.0 if phase < 0.25 else 1.0
                for e_idx in range(num_entities):
                    # Inject a short 3-frame occlusion gap on entity 1 to exercise <=0.5 s interp.
                    if e_idx == 1 and 18 <= (global_idx % 90) < 21:
                        continue
                    base_x = 0.28 if e_idx == 0 else 0.72
                    cx = base_x + active_factor * 0.12 * math.sin(2.0 * math.pi * 0.35 * t_val + e_idx * 1.1)
                    cy = 0.50 + active_factor * 0.10 * math.cos(2.0 * math.pi * 0.28 * t_val + e_idx * 0.7)
                    cx = float(np.clip(cx + rng.normal(0.0, 0.0025), 0.08, 0.92))
                    cy = float(np.clip(cy + rng.normal(0.0, 0.0025), 0.08, 0.92))

                    px = int(round(cx * (w - 1)))
                    py = int(round(cy * (h - 1)))
                    rx = max(3, int(round(0.06 * w)))
                    ry = max(3, int(round(0.04 * h)))
                    cv2.ellipse(frame_masks_hw[e_idx], (px, py), (rx, ry), 25.0 * (e_idx + 1), 0, 360, 1, -1)
                    cent, tip, box, area, ang, occ, flooded = extract_mask_geometry(frame_masks_hw[e_idx])
                    if not flooded:
                        frame_masks_14[e_idx] = downsample_mask_to_14x14(frame_masks_hw[e_idx])
                    else:
                        frame_masks_hw[e_idx] = 0
                    frame_c[e_idx] = cent
                    frame_tip[e_idx] = tip
                    frame_b[e_idx] = box
                    frame_a[e_idx] = area
                    frame_ang[e_idx] = ang
                    frame_conf[e_idx] = 0.0 if occ else float(0.88 + 0.08 * (1 - e_idx % 2))
                    frame_occ[e_idx] = occ
                    frame_flood[e_idx] = flooded

                if global_idx in overlay_targets:
                    is_prompt_frame = global_idx == int(resolved_prompts.get("prompt_frame_idx", 0))
                    jpg = render_qc_overlay_jpeg(
                        c_frames[local_i],
                        frame_masks_hw,
                        label=f"{self.name} f={global_idx} t={t_val:.1f}s",
                        tip_points_e2=frame_tip,
                        prompt_boxes_norm=resolved_prompts["boxes_norm"] if is_prompt_frame else None,
                        prompt_points_norm=resolved_prompts.get("points_norm") if is_prompt_frame else None,
                        prompt_point_labels=resolved_prompts.get("point_labels") if is_prompt_frame else None,
                    )
                    qc_overlays.append((global_idx, jpg))

                masks_14_list.append(frame_masks_14)
                centroids_list.append(frame_c)
                tips_list.append(frame_tip)
                boxes_list.append(frame_b)
                areas_list.append(frame_a)
                angles_list.append(frame_ang)
                confs_list.append(frame_conf)
                occs_list.append(frame_occ)
                floods_list.append(frame_flood)
                global_idx += 1

        elapsed_s = time.monotonic() - t0
        ts_arr = np.concatenate(all_ts, axis=0) if all_ts else np.zeros((0,), dtype=np.float32)
        if resolved_prompts is None:
            resolved_prompts = {"boxes_norm": [], "source": "empty"}
        return self._finalize_primitives(
            video_path=video_path,
            timestamps_s=ts_arr,
            duration_s=duration_s,
            masks_14x14=np.stack(masks_14_list, axis=0),
            centroids=np.stack(centroids_list, axis=0),
            tip_points=np.stack(tips_list, axis=0),
            boxes=np.stack(boxes_list, axis=0),
            areas=np.stack(areas_list, axis=0),
            angles=np.stack(angles_list, axis=0),
            confidences=np.stack(confs_list, axis=0),
            occlusion_flags=np.stack(occs_list, axis=0),
            flood_flags=np.stack(floods_list, axis=0),
            elapsed_s=elapsed_s,
            decoder=decoder,
            init_prompts=resolved_prompts,
            qc_overlays_jpeg=qc_overlays,
        )


def _frames_rgb_to_sam2_tensor(
    frames_rgb: np.ndarray,
    image_size: int,
    compute_device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    """Convert in-memory RGB frames ``[T, H, W, 3]`` directly into normalized SAM 2 tensor."""
    t_len, orig_h, orig_w = int(frames_rgb.shape[0]), int(frames_rgb.shape[1]), int(frames_rgb.shape[2])
    img_mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
    img_std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
    resized = np.empty((t_len, image_size, image_size, 3), dtype=np.uint8)
    for i in range(t_len):
        resized[i] = cv2.resize(frames_rgb[i], (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(0, 3, 1, 2).float() / 255.0
    tensor = (tensor - img_mean) / img_std
    # Keep on CPU when offload requested (SAM 2 moves per-frame slices to GPU on demand).
    return tensor.to(compute_device), orig_h, orig_w


@contextmanager
def _quiet_sam2_tqdm_if_headless() -> Iterator[None]:
    """Suppress SAM 2's per-frame tqdm stderr spam during headless Kaggle Commit runs."""
    is_tty = False
    try:
        is_tty = bool(sys.stderr and sys.stderr.isatty())
    except Exception:
        is_tty = False
    if is_tty:
        yield
        return

    import sam2.sam2_video_predictor as sam2_vp_mod  # type: ignore

    orig_tqdm = getattr(sam2_vp_mod, "tqdm", None)
    if orig_tqdm is not None:
        sam2_vp_mod.tqdm = functools.partial(orig_tqdm, disable=True)
    try:
        yield
    finally:
        if orig_tqdm is not None:
            sam2_vp_mod.tqdm = orig_tqdm


def _add_sam2_box_and_points(
    predictor: Any,
    state: dict[str, Any],
    *,
    frame_idx: int,
    obj_id: int,
    box_px: np.ndarray,
    pts_px: np.ndarray | None,
    lbls_np: np.ndarray | None,
) -> None:
    """Register box + positive/negative refinement points jointly on ``frame_idx``."""
    if pts_px is not None and lbls_np is not None and pts_px.shape[0] > 0:
        try:
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                box=box_px,
                points=pts_px,
                labels=lbls_np,
            )
            return
        except (TypeError, ValueError):
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                box=box_px,
            )
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=pts_px,
                labels=lbls_np,
                clear_old_points=False,
            )
            return

    predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=frame_idx,
        obj_id=obj_id,
        box=box_px,
    )


class SAM2BaseTracker(BaseToolTracker):
    """Chunked in-memory SAM 2.1 video predictor wrapper (zero PNG/JPG writes)."""

    config_name: str = SAM2_VANILLA_CONFIG
    hydra_overrides_extra: tuple[str, ...] = ()

    def __init__(
        self,
        device: str = "cuda:0",
        ckpt_path: Path | None = None,
        weights_dir: Path = Path("/tmp/gate1a_weights"),
        chunk_frames: int = SAM2_DEFAULT_CHUNK_FRAMES,
        prompter_mode: str = "grounding_dino",
        seed: int = 42,
    ) -> None:
        super().__init__(device=device, seed=seed)
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self.weights_dir = Path(weights_dir)
        self.chunk_frames = int(chunk_frames)
        self.prompter_mode = str(prompter_mode)
        self._predictor: Any = None
        self._dino_prompter: GroundingDINOToolPrompter | None = None

    def _get_dino_prompter(self) -> GroundingDINOToolPrompter | None:
        if self.prompter_mode.lower().strip() != "grounding_dino":
            return None
        if self._dino_prompter is None:
            self._dino_prompter = GroundingDINOToolPrompter(device=self.device, weights_dir=self.weights_dir)
        return self._dino_prompter

    def check_compatibility(self, device: str | None = None) -> dict[str, Any]:
        target = device or self.device
        if importlib.util.find_spec("sam2") is None:
            return {
                "tracker": self.name,
                "device": target,
                "compatible": False,
                "status": "missing_dependency",
                "reason": "Python package 'sam2' is not installed.",
            }
        cap = None
        if target.startswith("cuda") and torch.cuda.is_available():
            idx = int(target.split(":")[1]) if ":" in target else 0
            cap = list(torch.cuda.get_device_capability(idx))
        return {
            "tracker": self.name,
            "device": target,
            "compatible": True,
            "status": "ok",
            "cuda_capability": cap,
            "reason": "",
        }

    def _load_predictor(self) -> Any:
        if self._predictor is not None:
            return self._predictor
        if self.ckpt_path is None:
            self.ckpt_path = prestage_tracker_weights(self.name, self.weights_dir, None)
        if self.ckpt_path is None or not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing for {self.name}: {self.ckpt_path}")

        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        dev = torch.device(self.device)
        kwargs: dict[str, Any] = {"device": dev}
        if self.hydra_overrides_extra:
            kwargs["hydra_overrides_extra"] = list(self.hydra_overrides_extra)
        predictor = build_sam2_video_predictor(self.config_name, str(self.ckpt_path), **kwargs)
        self._predictor = predictor
        return predictor

    def _init_state_from_memory(self, predictor: Any, frames_rgb: np.ndarray) -> dict[str, Any]:
        """Initialize SAM 2 video state strictly from RAM without touching disk."""
        import sam2.sam2_video_predictor as sam2_vp_mod  # type: ignore

        orig_loader = sam2_vp_mod.load_video_frames
        offload_cpu = self.device.startswith("cuda")

        def _in_mem_loader(
            video_path: Any,
            image_size: int,
            offload_video_to_cpu: bool,
            img_mean: Any = (0.485, 0.456, 0.406),
            img_std: Any = (0.229, 0.224, 0.225),
            async_loading_frames: bool = False,
            compute_device: Any = torch.device("cpu"),
        ) -> tuple[torch.Tensor, int, int]:
            del video_path, img_mean, img_std, async_loading_frames
            store_dev = torch.device("cpu") if offload_video_to_cpu else compute_device
            return _frames_rgb_to_sam2_tensor(frames_rgb, image_size, store_dev)

        sam2_vp_mod.load_video_frames = _in_mem_loader
        try:
            return predictor.init_state(
                video_path="<in_memory>",
                offload_video_to_cpu=offload_cpu,
                offload_state_to_cpu=offload_cpu,
            )
        finally:
            sam2_vp_mod.load_video_frames = orig_loader

    def track_video(
        self,
        video_path: Path,
        fps: float = TARGET_FPS,
        init_prompts: dict[str, Any] | None = None,
        max_frames: int | None = None,
        domain: str = "auto",
    ) -> dict[str, Any]:
        compat = self.check_compatibility(self.device)
        if not compat["compatible"]:
            return {"tracker": self.name, "video_id": Path(video_path).stem, "compatibility": compat, "skipped": True}

        seed_everything(self.seed)
        predictor = self._load_predictor()
        use_cuda_fp16 = self.device.startswith("cuda") and torch.cuda.is_available()
        t0 = time.monotonic()

        all_ts: list[np.ndarray] = []
        masks_14_list: list[np.ndarray] = []
        centroids_list: list[np.ndarray] = []
        tips_list: list[np.ndarray] = []
        boxes_list: list[np.ndarray] = []
        areas_list: list[np.ndarray] = []
        angles_list: list[np.ndarray] = []
        confs_list: list[np.ndarray] = []
        occs_list: list[np.ndarray] = []
        floods_list: list[np.ndarray] = []
        qc_overlays: list[tuple[int, bytes]] = []

        resolved_prompts: dict[str, Any] | None = None
        prev_masks_low: np.ndarray | None = None
        prev_boxes_norm: list[list[float]] | None = None
        duration_s = 0.0
        decoder = "cv2"
        global_idx = 0
        chunk_idx = 0

        for _, c_ts, c_frames, meta in iter_video_chunks_15fps(
            video_path, target_fps=fps, max_frames=max_frames, chunk_size=self.chunk_frames
        ):
            duration_s = float(meta["duration_s"])
            decoder = str(meta["decoder"])
            n_total = int(meta["n_target_frames"])
            h, w = int(c_frames.shape[1]), int(c_frames.shape[2])
            gh, gw = _lowres_geom_hw(h, w, max_side=MASK_GEOM_SIDE)

            if resolved_prompts is None:
                resolved_prompts = build_video_init_prompts(
                    c_frames,
                    c_ts,
                    prompter_mode=self.prompter_mode,
                    domain=domain,
                    user_prompts=init_prompts,
                    dino_prompter=self._get_dino_prompter(),
                )
                prev_boxes_norm = [list(b) for b in resolved_prompts["boxes_norm"]]

            prompt_fidx_chunk0 = int(np.clip(int(resolved_prompts.get("prompt_frame_idx", 0)), 0, c_frames.shape[0] - 1))
            overlay_targets = set(
                np.linspace(0, max(n_total - 1, 0), min(QC_OVERLAY_COUNT, max(n_total, 1)), dtype=int).tolist()
            )
            if chunk_idx == 0:
                overlay_targets.add(prompt_fidx_chunk0)

            num_entities = len(resolved_prompts["boxes_norm"])
            all_ts.append(c_ts)

            # On chunk boundaries (chunk_idx > 0), re-detect if any entity's carry-over mask is lost or flooded.
            reprompt_det: dict[str, Any] | None = None
            if chunk_idx > 0:
                need_reprompt = prev_masks_low is None
                if not need_reprompt and prev_masks_low is not None:
                    for e_idx in range(num_entities):
                        m_area = float((prev_masks_low[e_idx] > 0).mean())
                        if m_area < CHUNK_CARRY_MIN_AREA or m_area > CHUNK_CARRY_MAX_AREA:
                            need_reprompt = True
                            break
                if need_reprompt:
                    reprompt_det = build_video_init_prompts(
                        c_frames[:1],
                        c_ts[:1],
                        prompter_mode=self.prompter_mode,
                        domain=domain,
                        user_prompts=None,
                        dino_prompter=self._get_dino_prompter(),
                        onset_times_s=(0.0,),
                        max_entities=num_entities,
                    )

            ctx = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if use_cuda_fp16
                else torch.no_grad()
            )
            with torch.inference_mode(), ctx:
                state = self._init_state_from_memory(predictor, c_frames)
                cond_fidx = prompt_fidx_chunk0 if chunk_idx == 0 else 0
                for e_idx in range(num_entities):
                    obj_id = e_idx + 1
                    carry_ok = False
                    if chunk_idx > 0 and prev_masks_low is not None:
                        prev_area = float((prev_masks_low[e_idx] > 0).mean())
                        carry_ok = CHUNK_CARRY_MIN_AREA <= prev_area <= CHUNK_CARRY_MAX_AREA
                    if carry_ok and prev_masks_low is not None:
                        mask_full = prev_masks_low[e_idx]
                        if mask_full.shape != (h, w):
                            mask_full = cv2.resize(mask_full, (w, h), interpolation=cv2.INTER_NEAREST)
                        predictor.add_new_mask(
                            inference_state=state,
                            frame_idx=0,
                            obj_id=obj_id,
                            mask=mask_full.astype(bool),
                        )
                    else:
                        if chunk_idx == 0:
                            b_norm = resolved_prompts["boxes_norm"][e_idx]
                            pts_list = (resolved_prompts.get("points_norm") or [])[e_idx] if resolved_prompts.get("points_norm") else []
                            lbls_list = (resolved_prompts.get("point_labels") or [])[e_idx] if resolved_prompts.get("point_labels") else []
                        elif reprompt_det is not None and e_idx < len(reprompt_det.get("boxes_norm", [])):
                            b_norm = reprompt_det["boxes_norm"][e_idx]
                            pts_list = reprompt_det["points_norm"][e_idx]
                            lbls_list = reprompt_det["point_labels"][e_idx]
                        else:
                            b_norm = (prev_boxes_norm or resolved_prompts["boxes_norm"])[e_idx]
                            pts_list, lbls_list = refine_box_with_metal_and_blue_points(c_frames[0], b_norm)

                        box_px = np.array(
                            [b_norm[0] * (w - 1), b_norm[1] * (h - 1), b_norm[2] * (w - 1), b_norm[3] * (h - 1)],
                            dtype=np.float32,
                        )
                        pts_px = (
                            np.array([[pt[0] * (w - 1), pt[1] * (h - 1)] for pt in pts_list], dtype=np.float32)
                            if pts_list
                            else None
                        )
                        lbls_np = np.array(lbls_list, dtype=np.int32) if lbls_list else None
                        _add_sam2_box_and_points(
                            predictor,
                            state,
                            frame_idx=cond_fidx,
                            obj_id=obj_id,
                            box_px=box_px,
                            pts_px=pts_px,
                            lbls_np=lbls_np,
                        )

                chunk_masks: dict[int, tuple[np.ndarray, np.ndarray]] = {}

                def _collect_propagation(prop_iter: Any) -> None:
                    for out_frame_idx, out_obj_ids, out_mask_logits in prop_iter:
                        # Resize mask logits on GPU to aspect-preserving low-res (e.g. 144x256)
                        # before .cpu().numpy() to eliminate 1080p PCIe transfers and speed up PCA ~50x.
                        logits_low = out_mask_logits.detach().float()
                        if logits_low.shape[-2:] != (gh, gw):
                            logits_low = torch.nn.functional.interpolate(
                                logits_low, size=(gh, gw), mode="bilinear", align_corners=False
                            )
                        logits_np = logits_low[:, 0].cpu().numpy()

                        fm_low = np.zeros((num_entities, gh, gw), dtype=np.uint8)
                        fc = np.zeros((num_entities,), dtype=np.float32)
                        for slot, oid in enumerate(out_obj_ids):
                            e_i = int(oid) - 1
                            if 0 <= e_i < num_entities:
                                l_arr = logits_np[slot]
                                mask_bool = l_arr > 0.0
                                fm_low[e_i] = mask_bool.astype(np.uint8)
                                if mask_bool.any():
                                    prob = 1.0 / (1.0 + np.exp(-np.clip(l_arr[mask_bool], -20.0, 20.0)))
                                    fc[e_i] = float(prob.mean())
                        chunk_masks[int(out_frame_idx)] = (fm_low, fc)

                with _quiet_sam2_tqdm_if_headless():
                    if cond_fidx == 0:
                        _collect_propagation(predictor.propagate_in_video(state))
                    else:
                        _collect_propagation(predictor.propagate_in_video(state, start_frame_idx=cond_fidx, reverse=False))
                        _collect_propagation(predictor.propagate_in_video(state, start_frame_idx=cond_fidx, reverse=True))

                predictor.reset_state(state)

            if use_cuda_fp16:
                torch.cuda.empty_cache()

            last_fm_low: np.ndarray | None = None
            for local_i in range(c_frames.shape[0]):
                fm_low, fc = chunk_masks.get(
                    local_i,
                    (np.zeros((num_entities, gh, gw), dtype=np.uint8), np.zeros((num_entities,), dtype=np.float32)),
                )
                fm_14 = np.zeros((num_entities, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
                f_cent = np.full((num_entities, 2), np.nan, dtype=np.float32)
                f_tip = np.full((num_entities, 2), np.nan, dtype=np.float32)
                f_box = np.full((num_entities, 4), np.nan, dtype=np.float32)
                f_area = np.zeros((num_entities,), dtype=np.float32)
                f_ang = np.full((num_entities,), np.nan, dtype=np.float32)
                f_occ = np.ones((num_entities,), dtype=bool)
                f_flood = np.zeros((num_entities,), dtype=bool)
                for e_idx in range(num_entities):
                    cent, tip, box, area, ang, occ, flooded = extract_mask_geometry(fm_low[e_idx])
                    if flooded:
                        # Purge flooded background mask so it cannot corrupt 14x14 tubelets, overlays, or chunk carry.
                        fm_low[e_idx] = 0
                        fc[e_idx] = 0.0
                    elif not occ:
                        fm_14[e_idx] = downsample_mask_to_14x14(fm_low[e_idx])
                        if prev_boxes_norm is not None:
                            prev_boxes_norm[e_idx] = [float(v) for v in box.tolist()]
                    f_cent[e_idx] = cent
                    f_tip[e_idx] = tip
                    f_box[e_idx] = box
                    f_area[e_idx] = area
                    f_ang[e_idx] = ang
                    f_occ[e_idx] = occ
                    f_flood[e_idx] = flooded

                last_fm_low = fm_low
                if global_idx in overlay_targets:
                    is_prompt_frame = chunk_idx == 0 and local_i == prompt_fidx_chunk0
                    jpg = render_qc_overlay_jpeg(
                        c_frames[local_i],
                        fm_low,
                        label=f"{self.name} f={global_idx} t={float(c_ts[local_i]):.1f}s",
                        tip_points_e2=f_tip,
                        prompt_boxes_norm=resolved_prompts["boxes_norm"] if is_prompt_frame else None,
                        prompt_points_norm=resolved_prompts.get("points_norm") if is_prompt_frame else None,
                        prompt_point_labels=resolved_prompts.get("point_labels") if is_prompt_frame else None,
                    )
                    qc_overlays.append((global_idx, jpg))

                masks_14_list.append(fm_14)
                centroids_list.append(f_cent)
                tips_list.append(f_tip)
                boxes_list.append(f_box)
                areas_list.append(f_area)
                angles_list.append(f_ang)
                confs_list.append(fc)
                occs_list.append(f_occ)
                floods_list.append(f_flood)
                global_idx += 1

            prev_masks_low = last_fm_low
            chunk_idx += 1

        elapsed_s = time.monotonic() - t0
        ts_arr = np.concatenate(all_ts, axis=0) if all_ts else np.zeros((0,), dtype=np.float32)
        return self._finalize_primitives(
            video_path=video_path,
            timestamps_s=ts_arr,
            duration_s=duration_s,
            masks_14x14=np.stack(masks_14_list, axis=0),
            centroids=np.stack(centroids_list, axis=0),
            tip_points=np.stack(tips_list, axis=0),
            boxes=np.stack(boxes_list, axis=0),
            areas=np.stack(areas_list, axis=0),
            angles=np.stack(angles_list, axis=0),
            confidences=np.stack(confs_list, axis=0),
            occlusion_flags=np.stack(occs_list, axis=0),
            flood_flags=np.stack(floods_list, axis=0),
            elapsed_s=elapsed_s,
            decoder=decoder,
            init_prompts=resolved_prompts or {"boxes_norm": [], "source": "empty"},
            qc_overlays_jpeg=qc_overlays,
        )


class SAM2VanillaTracker(SAM2BaseTracker):
    """Vanilla SAM 2.1 (hiera_small @ 1024 px) accuracy baseline tracker."""

    name = "sam2_vanilla"
    config_name = SAM2_VANILLA_CONFIG


class SAM2Tiny512Tracker(SAM2BaseTracker):
    """Fast T4 SAM 2.1 (hiera_tiny @ 512 px) candidate targeting 3-4x higher T4 FPS."""

    name = "sam2_tiny_512"
    config_name = SAM2_TINY_CONFIG
    hydra_overrides_extra = ("++model.image_size=512",)


class SurgSAM2Tracker(SAM2BaseTracker):
    """SurgSAM-2 (sam2_hiera_s_endo18.pth) tracker testing endoscopic->open shift."""

    name = "surgsam2"
    config_name = SURGSAM2_CONFIG

    def _load_predictor(self) -> Any:
        if self._predictor is not None:
            return self._predictor
        if self.ckpt_path is None:
            self.ckpt_path = prestage_tracker_weights(self.name, self.weights_dir, None)
        if self.ckpt_path is None or not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing for {self.name}: {self.ckpt_path}")

        # Auto-select SAM 2.1 vs SAM 2.0 config and handle bare state_dict checkpoints
        # (official SurgSAM-2 sam2_hiera_s_endo18.pth omits the outer {"model": ...} wrapper).
        sd = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        has_model_key = isinstance(sd, dict) and "model" in sd
        inner = sd["model"] if has_model_key else (sd if isinstance(sd, dict) else {})
        is_sam21 = any("no_obj_embed_spatial" in k for k in inner.keys())
        self.config_name = SAM2_VANILLA_CONFIG if is_sam21 else SURGSAM2_CONFIG
        if has_model_key:
            del sd, inner
            return super()._load_predictor()

        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        dev = torch.device(self.device)
        predictor = build_sam2_video_predictor(self.config_name, ckpt_path=None, device=dev)
        missing, unexpected = predictor.load_state_dict(inner, strict=False)
        if missing or unexpected:
            print(
                f"[{self.name}] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}",
                flush=True,
            )
        predictor.eval()
        self._predictor = predictor
        return predictor


# ---------------------------------------------------------------------------
# Optional sm_75-safe OD-1 plug-in hooks (no heavy installs, no crashes)
# ---------------------------------------------------------------------------


class _OptionalHookTracker(BaseToolTracker):
    required_module: str = ""
    blocks_on_sm75: bool = False
    hook_note: str = ""

    def check_compatibility(self, device: str | None = None) -> dict[str, Any]:
        target = device or self.device
        cap: list[int] | None = None
        if target.startswith("cuda") and torch.cuda.is_available():
            idx = int(target.split(":")[1]) if ":" in target else 0
            cap = list(torch.cuda.get_device_capability(idx))
        if self.blocks_on_sm75 and cap is not None and (cap[0] < 8):
            return {
                "tracker": self.name,
                "device": target,
                "cuda_capability": cap,
                "compatible": False,
                "status": "unsupported_on_sm75",
                "reason": (
                    f"{self.name} requires {self.required_module} / Ampere+ CUDA kernels; "
                    f"detected sm_{cap[0]}{cap[1]}. {self.hook_note}"
                ).strip(),
            }
        if importlib.util.find_spec(self.required_module) is None:
            return {
                "tracker": self.name,
                "device": target,
                "cuda_capability": cap,
                "compatible": False,
                "status": "unsupported_on_sm75" if self.blocks_on_sm75 else "optional_plugin_not_installed",
                "reason": (
                    f"Optional module '{self.required_module}' not installed (never auto-installed "
                    f"on Kaggle T4 sm_75 without user approval). {self.hook_note}"
                ).strip(),
            }
        return {
            "tracker": self.name,
            "device": target,
            "cuda_capability": cap,
            "compatible": False,
            "status": "hook_stub_only",
            "reason": f"'{self.required_module}' is present, awaiting explicit adapter wiring. {self.hook_note}".strip(),
        }

    def track_video(
        self,
        video_path: Path,
        fps: float = TARGET_FPS,
        init_prompts: dict[str, Any] | None = None,
        max_frames: int | None = None,
        domain: str = "auto",
    ) -> dict[str, Any]:
        del fps, init_prompts, max_frames, domain
        return {
            "tracker": self.name,
            "video_id": Path(video_path).stem,
            "compatibility": self.check_compatibility(self.device),
            "skipped": True,
        }


class ReSurgSAM2Hook(_OptionalHookTracker):
    name = "resurgsam2"
    required_module = "mamba_ssm"
    blocks_on_sm75 = True
    hook_note = "See SPEC 02 Section 2.1: do not install mamba_ssm on sm_75 without approval."


class SurgSLOTSAM2Hook(_OptionalHookTracker):
    name = "surgslot_sam2"
    required_module = "surgslot"
    blocks_on_sm75 = False
    hook_note = "Optional few-shot support-frame prompting plug-in (HeverLaw/SurgSLOT)."


class OFLSAM2Hook(_OptionalHookTracker):
    name = "ofl_sam2"
    required_module = "ofl_sam2"
    blocks_on_sm75 = False
    hook_note = "Optional few-shot support-frame prompting plug-in (OFL-SAM2 / FATE-SAM)."


TRACKER_REGISTRY: dict[str, type[BaseToolTracker]] = {
    "mock": MockToolTracker,
    "sam2_vanilla": SAM2VanillaTracker,
    "sam2_tiny_512": SAM2Tiny512Tracker,
    "surgsam2": SurgSAM2Tracker,
    "resurgsam2": ReSurgSAM2Hook,
    "surgslot_sam2": SurgSLOTSAM2Hook,
    "ofl_sam2": OFLSAM2Hook,
}


def create_tracker(
    name: str,
    *,
    device: str = "cpu",
    ckpt_path: Path | None = None,
    weights_dir: Path = Path("/tmp/gate1a_weights"),
    prompter_mode: str = "grounding_dino",
    seed: int = 42,
    variant_tag: str | None = None,
) -> BaseToolTracker:
    """Instantiate a registered OD-1 tracker adapter without locking OD-1."""
    key = name.lower().strip()
    if key not in TRACKER_REGISTRY:
        raise ValueError(f"Unknown tracker '{name}'. Options: {sorted(TRACKER_REGISTRY)}")
    cls = TRACKER_REGISTRY[key]
    if key == "mock":
        return MockToolTracker(
            device=device,
            seed=seed,
            variant_tag=variant_tag or "mock",
            prompter_mode=prompter_mode,
        )
    if issubclass(cls, SAM2BaseTracker):
        return cls(
            device=device,
            ckpt_path=ckpt_path,
            weights_dir=weights_dir,
            prompter_mode=prompter_mode,
            seed=seed,
        )
    return cls(device=device, seed=seed)


__all__ = [
    "TRACKER_REGISTRY",
    "MAX_VALID_MASK_AREA",
    "MASK_GEOM_SIDE",
    "BaseToolTracker",
    "MockToolTracker",
    "SAM2BaseTracker",
    "SAM2VanillaTracker",
    "SAM2Tiny512Tracker",
    "SurgSAM2Tracker",
    "ReSurgSAM2Hook",
    "SurgSLOTSAM2Hook",
    "OFLSAM2Hook",
    "pack_binary_masks",
    "unpack_binary_masks",
    "downsample_mask_to_14x14",
    "build_window_tubelet_masks",
    "dilate_14x14_masks",
    "extract_mask_geometry",
    "render_qc_overlay_jpeg",
    "sample_15fps_indices",
    "iter_video_chunks_15fps",
    "generate_shared_frame0_prompts",
    "load_first_frame_rgb",
    "prestage_tracker_weights",
    "create_tracker",
]
