"""Grounded active-onset surgical tool prompter for OD-1 / Gate 1A (SPEC 02).

Eliminates the Phase 0b mat/drape flooding caused by giant edge-salience boxes by combining:
1. GroundingDINO-tiny (`IDEA-Research/grounding-dino-tiny`) zero-shot surgical tool detection.
2. Strict box-area sanity filtering (`0.15% <= area <= 30%`) + white-card/pad rejection + IoU NMS.
3. Active-onset timestamp scanning (`t in {0, 3, 6, 10} s`) when tools start off-screen or idle.
4. Positive/negative point refinement: 1 low-saturation high-gradient metallic positive point
   plus up to 2 high-saturation blue HSV negative points (rejecting blue gloves & blue drapes
   on AIxSuture) or bright-pad negative points (on JIGSAWS).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

GROUNDING_DINO_REPO = "IDEA-Research/grounding-dino-tiny"
PROMPT_TEXT_OPEN = (
    "gold surgical needle holder . surgical needle holder . surgical clamp . "
    "surgical forceps . surgical tweezers . surgical scissors . metal surgical tool ."
)
PROMPT_TEXT_MIS = "robotic surgical instrument . surgical gripper jaw . endoscopic surgical tool ."
PROMPT_TEXT_AUTO = (
    "gold surgical needle holder . surgical needle holder . surgical forceps . "
    "surgical scissors . robotic surgical instrument . metal surgical tool ."
)

MIN_TOOL_BOX_AREA = 0.0015
MAX_TOOL_BOX_AREA = 0.30
NMS_IOU_THRESHOLD = 0.45
CONTAINMENT_THRESHOLD = 0.65
OPEN_MOTION_THRESH = 8.0
OPEN_CENTRAL_ROI: tuple[float, float, float, float] = (0.22, 0.18, 0.78, 0.85)
DEFAULT_ONSET_TIMES_S: tuple[float, ...] = (0.0, 3.0, 6.0, 10.0)


def _is_mis_domain(domain: str) -> bool:
    d = domain.lower().strip()
    return ("jig" in d) or ("lasana" in d) or ("mis" in d)


def _is_open_domain(domain: str) -> bool:
    d = domain.lower().strip()
    return ("aix" in d) or ("open" in d)


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-8))


def _box_containment(a: list[float], b: list[float]) -> float:
    """Intersection over min(area_a, area_b) to suppress nested tip-inside-arm duplicates."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(min(area_a, area_b), 1e-8))


def _box_nonblue_motion_score(
    frames_rgb: np.ndarray,
    f_idx: int,
    box_norm: list[float],
    ref_offset: int = 30,
) -> float:
    """Measure non-blue grayscale intensity change (~2 s offset) inside ``box_norm``."""
    n_frames = int(frames_rgb.shape[0])
    if n_frames < 2:
        return 0.0
    if f_idx + ref_offset < n_frames:
        ref_idx = f_idx + ref_offset
    elif f_idx - ref_offset >= 0:
        ref_idx = f_idx - ref_offset
    else:
        ref_idx = n_frames - 1 if f_idx == 0 else 0
    if ref_idx == f_idx:
        return 0.0

    h, w = frames_rgb.shape[1], frames_rgb.shape[2]
    x1 = int(np.clip(round(box_norm[0] * (w - 1)), 0, w - 2))
    y1 = int(np.clip(round(box_norm[1] * (h - 1)), 0, h - 2))
    x2 = int(np.clip(round(box_norm[2] * (w - 1)), x1 + 2, w))
    y2 = int(np.clip(round(box_norm[3] * (h - 1)), y1 + 2, h))

    roi_a = frames_rgb[f_idx, y1:y2, x1:x2]
    roi_b = frames_rgb[ref_idx, y1:y2, x1:x2]
    if roi_a.size == 0 or roi_b.size == 0:
        return 0.0

    hsv_a = cv2.cvtColor(roi_a, cv2.COLOR_RGB2HSV)
    hsv_b = cv2.cvtColor(roi_b, cv2.COLOR_RGB2HSV)
    blue_a = (hsv_a[:, :, 0] >= 85) & (hsv_a[:, :, 0] <= 135) & (hsv_a[:, :, 1] >= 55) & (hsv_a[:, :, 2] >= 35)
    blue_b = (hsv_b[:, :, 0] >= 85) & (hsv_b[:, :, 0] <= 135) & (hsv_b[:, :, 1] >= 55) & (hsv_b[:, :, 2] >= 35)
    nonblue = ~(blue_a & blue_b)
    if int(nonblue.sum()) < 20:
        return 0.0

    ga = cv2.cvtColor(roi_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(roi_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.abs(ga[nonblue] - gb[nonblue]).mean())


def _mis_side_fallback_box(frame_rgb: np.ndarray, side: str) -> list[float] | None:
    """Find a dark/metallic MIS instrument shaft entering from the missing left/right border."""
    h, w = frame_rgb.shape[:2]
    if h < 16 or w < 16:
        return None
    y_top = int(round(0.25 * h))
    gray = cv2.cvtColor(frame_rgb[y_top:, :], cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(frame_rgb[y_top:, :], cv2.COLOR_RGB2HSV)
    white_pad = (hsv[:, :, 1] < 38) & (hsv[:, :, 2] > 180)
    dark_or_metal = ((gray < 82) | ((hsv[:, :, 1] < 45) & (gray < 145))) & (~white_pad)
    # Exclude bright/orange side fixtures and isolate the target hemifield.
    is_left = side.lower().startswith("l")
    x_lo = 0 if is_left else w // 2
    x_hi = w // 2 if is_left else w
    sub = dark_or_metal[:, x_lo:x_hi].astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(sub, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    total_px = float(max(h * w, 1))
    best_score = -1.0
    best_box: list[float] | None = None
    sub_w = float(max(x_hi - x_lo, 1))
    for lbl in range(1, num_labels):
        x, y, bw, bh, area_px = (int(stats[lbl, k]) for k in range(5))
        if area_px < 120:
            continue
        gx1 = x_lo + x
        gx2 = x_lo + x + bw
        gy1 = y_top + y
        gy2 = y_top + y + bh
        touches_border = (gx1 < int(0.18 * w)) if is_left else (gx2 > int(0.82 * w))
        if not touches_border:
            continue
        box_area = (bw * bh) / total_px
        if box_area < MIN_TOOL_BOX_AREA or box_area > 0.25:
            continue
        # Prefer elongated shafts extending toward the workspace center.
        reach = (x + bw) / sub_w if is_left else (sub_w - x) / sub_w
        score = float(area_px) * (0.5 + reach)
        if score > best_score:
            best_score = score
            best_box = [
                round(float(np.clip(gx1 / max(w - 1, 1), 0.0, 1.0)), 4),
                round(float(np.clip(gy1 / max(h - 1, 1), 0.0, 1.0)), 4),
                round(float(np.clip(gx2 / max(w - 1, 1), 0.0, 1.0)), 4),
                round(float(np.clip(gy2 / max(h - 1, 1), 0.0, 1.0)), 4),
            ]
    return best_box


def _is_uniform_paper_or_drape(frame_rgb: np.ndarray, box_norm: list[float]) -> bool:
    """Reject boxes that mostly enclose a flat white suture pad/label card or uniform blue drape."""
    h, w = frame_rgb.shape[:2]
    x1 = int(np.clip(round(box_norm[0] * (w - 1)), 0, w - 1))
    y1 = int(np.clip(round(box_norm[1] * (h - 1)), 0, h - 1))
    x2 = int(np.clip(round(box_norm[2] * (w - 1)), x1 + 1, w))
    y2 = int(np.clip(round(box_norm[3] * (h - 1)), y1 + 1, h))
    roi = frame_rgb[y1:y2, x1:x2]
    if roi.size == 0:
        return True
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Uniform bright white/pink suture card (high V, very low S, low internal edge density).
    white_card = (s_ch < 32) & (v_ch > 175)
    blue_bg = (h_ch >= 85) & (h_ch <= 135) & (s_ch >= 55) & (v_ch >= 35)
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_frac = float((np.hypot(gx, gy) > 35.0).mean())
    if float(white_card.mean()) > 0.78 and edge_frac < 0.12:
        return True
    if float(blue_bg.mean()) > 0.88 and edge_frac < 0.08:
        return True
    return False


def filter_and_select_tool_boxes(
    boxes_norm: list[list[float]],
    scores: list[float],
    *,
    frame_rgb: np.ndarray | None = None,
    domain: str = "auto",
    max_entities: int = 2,
    min_area: float = MIN_TOOL_BOX_AREA,
    max_area: float = MAX_TOOL_BOX_AREA,
    iou_thresh: float = NMS_IOU_THRESHOLD,
    containment_thresh: float = CONTAINMENT_THRESHOLD,
    keep_all_after_nms: bool = False,
) -> tuple[list[list[float]], list[float]]:
    """Filter candidate tool boxes by area/background sanity, NMS + containment, and side balance."""
    is_mis = _is_mis_domain(domain)
    candidates: list[tuple[float, list[float]]] = []
    for box, sc in zip(boxes_norm, scores):
        x1 = float(np.clip(min(box[0], box[2]), 0.0, 1.0))
        y1 = float(np.clip(min(box[1], box[3]), 0.0, 1.0))
        x2 = float(np.clip(max(box[0], box[2]), 0.0, 1.0))
        y2 = float(np.clip(max(box[1], box[3]), 0.0, 1.0))
        bw, bh = x2 - x1, y2 - y1
        area = bw * bh
        if bw < 0.015 or bh < 0.015 or area < min_area or area > max_area:
            continue
        if is_mis and ((bw > 0.50 and y2 < 0.35) or bw > 0.72):
            # Reject wide static top-border gantry/fixture bars on JIGSAWS/LASANA.
            continue
        clean_box = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        if frame_rgb is not None and _is_uniform_paper_or_drape(frame_rgb, clean_box):
            continue
        candidates.append((float(sc), clean_box))

    candidates.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[float, list[float]]] = []
    for sc, box in candidates:
        if any(
            _box_iou(box, prev_box) > iou_thresh or _box_containment(box, prev_box) > containment_thresh
            for _, prev_box in kept
        ):
            continue
        kept.append((sc, box))

    if keep_all_after_nms:
        kept.sort(key=lambda item: 0.5 * (item[1][0] + item[1][2]))
        return [b for _, b in kept], [round(sc, 4) for sc, _ in kept]

    if is_mis and max_entities == 2:
        left_hits = [(sc, b) for sc, b in kept if 0.5 * (b[0] + b[2]) < 0.50]
        right_hits = [(sc, b) for sc, b in kept if 0.5 * (b[0] + b[2]) >= 0.50]
        chosen: list[tuple[float, list[float]]] = []
        if left_hits:
            chosen.append(left_hits[0])
        if right_hits:
            chosen.append(right_hits[0])
        kept = chosen
    elif len(kept) > max_entities and max_entities == 2:
        left_hits = [(sc, b) for sc, b in kept if 0.5 * (b[0] + b[2]) < 0.50]
        right_hits = [(sc, b) for sc, b in kept if 0.5 * (b[0] + b[2]) >= 0.50]
        if left_hits and right_hits:
            kept = [left_hits[0], right_hits[0]]
        else:
            kept = kept[:max_entities]
    else:
        kept = kept[:max_entities]

    # Canonicalize left-to-right by box center x so entity 0 = left, entity 1 = right.
    kept.sort(key=lambda item: 0.5 * (item[1][0] + item[1][2]))
    return [b for _, b in kept], [round(sc, 4) for sc, _ in kept]


def refine_box_with_metal_and_blue_points(
    frame_rgb: np.ndarray,
    box_norm: list[float],
) -> tuple[list[list[float]], list[int]]:
    """Sample 1 metallic/tool interior positive point + up to 2 glove/drape negative points."""
    h, w = frame_rgb.shape[:2]
    if h < 4 or w < 4:
        cx = round(0.5 * (box_norm[0] + box_norm[2]), 4)
        cy = round(0.5 * (box_norm[1] + box_norm[3]), 4)
        return [[cx, cy]], [1]

    hsv_full = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    blue_full = (hsv_full[:, :, 0] >= 85) & (hsv_full[:, :, 0] <= 135) & (hsv_full[:, :, 1] >= 55) & (hsv_full[:, :, 2] >= 35)
    is_blue_open_scene = float(blue_full.mean()) > 0.12

    x1 = int(np.clip(round(box_norm[0] * (w - 1)), 0, w - 2))
    y1 = int(np.clip(round(box_norm[1] * (h - 1)), 0, h - 2))
    x2 = int(np.clip(round(box_norm[2] * (w - 1)), x1 + 2, w))
    y2 = int(np.clip(round(box_norm[3] * (h - 1)), y1 + 2, h))

    roi_rgb = frame_rgb[y1:y2, x1:x2]
    roi_hsv = hsv_full[y1:y2, x1:x2]
    roi_blue = blue_full[y1:y2, x1:x2]
    rh, rw = roi_rgb.shape[:2]

    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Interior distance weight keeps positive point off the box border.
    yy, xx = np.mgrid[0:rh, 0:rw]
    wx = 1.0 - np.abs((xx + 0.5) / max(rw, 1) - 0.5) * 1.6
    wy = 1.0 - np.abs((yy + 0.5) / max(rh, 1) - 0.5) * 1.6
    center_weight = np.clip(wx, 0.15, 1.0) * np.clip(wy, 0.15, 1.0)

    s_ch = roi_hsv[:, :, 1].astype(np.float32)
    v_ch = roi_hsv[:, :, 2].astype(np.float32)
    if is_blue_open_scene:
        # Achromatic stainless-steel tool: non-blue, low saturation, strong metallic edge/glint.
        cand = (~roi_blue) & (s_ch < 70.0) & (v_ch > 30.0) & (v_ch < 248.0)
        score_map = (grad + 0.25 * (80.0 - np.minimum(s_ch, 80.0))) * center_weight
    else:
        # MIS / JIGSAWS: dark instrument shaft or high-gradient metallic jaw, not bright white pad.
        white_pad = (s_ch < 38.0) & (v_ch > 185.0)
        cand = (~white_pad) & (v_ch > 12.0)
        score_map = (grad + 0.35 * (200.0 - np.minimum(v_ch, 200.0))) * center_weight

    if cand.any():
        masked_scores = np.where(cand, score_map, -1e9)
        flat_idx = int(np.argmax(masked_scores))
        py_local, px_local = divmod(flat_idx, rw)
    else:
        py_local, px_local = rh // 2, rw // 2

    pos_x = float(np.clip((x1 + px_local) / max(w - 1, 1), 0.0, 1.0))
    pos_y = float(np.clip((y1 + py_local) / max(h - 1, 1), 0.0, 1.0))
    points: list[list[float]] = [[round(pos_x, 4), round(pos_y, 4)]]
    labels: list[int] = [1]

    min_sep_px = max(6.0, 0.22 * math.hypot(rw, rh))
    if is_blue_open_scene and float(roi_blue.mean()) > 0.05:
        bys, bxs = np.nonzero(roi_blue)
        dists = np.hypot(bxs - px_local, bys - py_local)
        far = dists >= min_sep_px
        if far.any():
            bxs_f, bys_f = bxs[far], bys[far]
            sat_f = s_ch[bys_f, bxs_f]
            # First negative point: highest-saturation blue pixel well separated from positive point.
            idx1 = int(np.argmax(sat_f))
            nx1, ny1 = int(bxs_f[idx1]), int(bys_f[idx1])
            points.append([
                round(float(np.clip((x1 + nx1) / max(w - 1, 1), 0.0, 1.0)), 4),
                round(float(np.clip((y1 + ny1) / max(h - 1, 1), 0.0, 1.0)), 4),
            ])
            labels.append(0)
            # Second negative point: blue pixel separated from BOTH positive and first negative point.
            dists2 = np.hypot(bxs_f - nx1, bys_f - ny1)
            far2 = dists2 >= min_sep_px
            if far2.any():
                bxs_f2, bys_f2 = bxs_f[far2], bys_f[far2]
                idx2 = int(np.argmax(s_ch[bys_f2, bxs_f2]))
                nx2, ny2 = int(bxs_f2[idx2]), int(bys_f2[idx2])
                points.append([
                    round(float(np.clip((x1 + nx2) / max(w - 1, 1), 0.0, 1.0)), 4),
                    round(float(np.clip((y1 + ny2) / max(h - 1, 1), 0.0, 1.0)), 4),
                ])
                labels.append(0)
    else:
        white_pad = (s_ch < 35.0) & (v_ch > 190.0)
        if float(white_pad.mean()) > 0.25:
            wys, wxs = np.nonzero(white_pad)
            dists = np.hypot(wxs - px_local, wys - py_local)
            far = dists >= min_sep_px
            if far.any():
                idx1 = int(np.argmax(dists[far]))
                nx1, ny1 = int(wxs[far][idx1]), int(wys[far][idx1])
                points.append([
                    round(float(np.clip((x1 + nx1) / max(w - 1, 1), 0.0, 1.0)), 4),
                    round(float(np.clip((y1 + ny1) / max(h - 1, 1), 0.0, 1.0)), 4),
                ])
                labels.append(0)

    return points, labels


def _contour_tool_fallback_boxes(frame_rgb: np.ndarray, max_entities: int = 2) -> tuple[list[list[float]], list[float]]:
    """Non-flooding geometric fallback finding elongated non-blue/non-paper metallic contours."""
    h, w = frame_rgb.shape[:2]
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    blue = (hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] >= 50) & (hsv[:, :, 2] >= 35)
    white_card = (hsv[:, :, 1] < 32) & (hsv[:, :, 2] > 180)
    is_blue_scene = float(blue.mean()) > 0.12

    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 45, 130) > 0
    if is_blue_scene:
        fg = ((~blue) & (~white_card) & (hsv[:, :, 1] < 70) & edges).astype(np.uint8)
    else:
        fg = (((gray < 95) | edges) & (~white_card)).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    raw_boxes: list[list[float]] = []
    raw_scores: list[float] = []
    total_px = float(max(h * w, 1))
    for lbl in range(1, num_labels):
        x, y, bw, bh, area_px = (int(stats[lbl, k]) for k in range(5))
        box_area = (bw * bh) / total_px
        if area_px < 40 or box_area < MIN_TOOL_BOX_AREA or box_area > 0.25:
            continue
        aspect = max(bw, bh) / float(max(min(bw, bh), 1))
        if aspect < 1.25:
            continue
        raw_boxes.append([x / max(w - 1, 1), y / max(h - 1, 1), (x + bw) / max(w - 1, 1), (y + bh) / max(h - 1, 1)])
        raw_scores.append(float(min(0.45, 0.10 + 0.05 * aspect + 2.0 * (area_px / total_px))))

    return filter_and_select_tool_boxes(raw_boxes, raw_scores, frame_rgb=frame_rgb, max_entities=max_entities)


def prestage_prompter_weights(
    prompter_name: str,
    weights_dir: Path = Path("/tmp/gate1a_weights"),
) -> Path | None:
    """Download GroundingDINO-tiny weights once in the parent process before multi-GPU spawn."""
    key = prompter_name.lower().strip()
    if key != "grounding_dino":
        return None
    cache_dir = Path(weights_dir) / "grounding_dino_tiny"
    cache_dir.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    AutoProcessor.from_pretrained(GROUNDING_DINO_REPO, cache_dir=str(cache_dir))
    AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_DINO_REPO, cache_dir=str(cache_dir))
    return cache_dir


class GroundingDINOToolPrompter:
    """Frozen GroundingDINO-tiny open-vocabulary surgical tool prompter."""

    def __init__(
        self,
        device: str = "cpu",
        weights_dir: Path = Path("/tmp/gate1a_weights"),
        box_threshold: float = 0.18,
        text_threshold: float = 0.15,
    ) -> None:
        self.device = device
        self.cache_dir = Path(weights_dir) / "grounding_dino_tiny"
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(GROUNDING_DINO_REPO, cache_dir=str(self.cache_dir))
        model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_DINO_REPO, cache_dir=str(self.cache_dir))
        self._model = model.to(torch.device(self.device)).eval()

    @staticmethod
    def _query_for_domain(domain: str) -> str:
        d = domain.lower().strip()
        if "aix" in d or "open" in d:
            return PROMPT_TEXT_OPEN
        if "jig" in d or "lasana" in d or "mis" in d:
            return PROMPT_TEXT_MIS
        return PROMPT_TEXT_AUTO

    def detect_on_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        domain: str = "auto",
        max_entities: int = 2,
        keep_all_after_nms: bool = False,
    ) -> dict[str, Any]:
        """Detect surgical tools on a single RGB frame."""
        from PIL import Image

        self._ensure_loaded()
        pil_img = Image.fromarray(frame_rgb)
        text = self._query_for_domain(domain)
        inputs = self._processor(images=pil_img, text=text, return_tensors="pt").to(torch.device(self.device))
        use_fp16 = self.device.startswith("cuda") and torch.cuda.is_available()
        ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_fp16 else torch.no_grad()
        with torch.inference_mode(), ctx:
            outputs = self._model(**inputs)

        h, w = frame_rgb.shape[:2]
        try:
            post = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(h, w)],
            )[0]
        except TypeError:
            post = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[(h, w)],
            )[0]

        boxes_px = post["boxes"].detach().float().cpu().numpy()
        scores_np = post["scores"].detach().float().cpu().numpy()
        raw_norm = [
            [
                float(b[0]) / max(w - 1, 1),
                float(b[1]) / max(h - 1, 1),
                float(b[2]) / max(w - 1, 1),
                float(b[3]) / max(h - 1, 1),
            ]
            for b in boxes_px
        ]
        boxes_kept, scores_kept = filter_and_select_tool_boxes(
            raw_norm,
            scores_np.tolist(),
            frame_rgb=frame_rgb,
            domain=domain,
            max_entities=max_entities,
            keep_all_after_nms=keep_all_after_nms,
        )
        source = "grounding_dino"
        if not boxes_kept:
            boxes_kept, scores_kept = _contour_tool_fallback_boxes(frame_rgb, max_entities=max_entities)
            source = "contour_metal_fallback"

        points_per_entity: list[list[list[float]]] = []
        labels_per_entity: list[list[int]] = []
        for box in boxes_kept:
            pts, lbls = refine_box_with_metal_and_blue_points(frame_rgb, box)
            points_per_entity.append(pts)
            labels_per_entity.append(lbls)

        names = ["tool_left", "tool_right"][: len(boxes_kept)]
        while len(names) < len(boxes_kept):
            names.append(f"tool_{len(names)}")
        return {
            "boxes_norm": boxes_kept,
            "scores": scores_kept,
            "points_norm": points_per_entity,
            "point_labels": labels_per_entity,
            "entity_names": names,
            "source": source,
        }


def build_video_init_prompts(
    frames_rgb: np.ndarray,
    timestamps_s: np.ndarray,
    *,
    prompter_mode: str = "grounding_dino",
    domain: str = "auto",
    user_prompts: dict[str, Any] | None = None,
    dino_prompter: GroundingDINOToolPrompter | None = None,
    onset_times_s: tuple[float, ...] = DEFAULT_ONSET_TIMES_S,
    max_entities: int = 2,
) -> dict[str, Any]:
    """Build clean Frame-0 / active-onset prompts for a clip."""
    if user_prompts is not None and user_prompts.get("boxes_norm"):
        boxes = [[float(v) for v in b] for b in user_prompts["boxes_norm"]]
        pts = user_prompts.get("points_norm")
        lbls = user_prompts.get("point_labels")
        if pts is None or lbls is None:
            pts, lbls = [], []
            for b in boxes:
                p_i, l_i = refine_box_with_metal_and_blue_points(frames_rgb[0], b)
                pts.append(p_i)
                lbls.append(l_i)
        names = list(user_prompts.get("entity_names") or [f"tool_{i}" for i in range(len(boxes))])
        return {
            "boxes_norm": boxes,
            "points_norm": pts,
            "point_labels": lbls,
            "entity_names": names,
            "prompt_frame_idx": int(user_prompts.get("prompt_frame_idx", 0)),
            "prompt_timestamp_s": float(user_prompts.get("prompt_timestamp_s", 0.0)),
            "source": str(user_prompts.get("source", "user_supplied")),
        }

    mode = prompter_mode.lower().strip()
    is_mis = _is_mis_domain(domain)
    is_open = _is_open_domain(domain)
    if mode == "grounding_dino" and dino_prompter is not None:
        best_res: dict[str, Any] | None = None
        best_key: tuple[Any, ...] = (-1, -1, -1.0)
        seen_fidx: set[int] = set()
        for target_t in onset_times_s:
            f_idx = int(np.argmin(np.abs(timestamps_s - float(target_t))))
            if f_idx >= frames_rgb.shape[0] or f_idx in seen_fidx:
                continue
            seen_fidx.add(f_idx)
            det = dino_prompter.detect_on_frame(
                frames_rgb[f_idx],
                domain=domain,
                max_entities=max_entities,
                keep_all_after_nms=is_open,
            )

            if is_open and det.get("boxes_norm"):
                # Rank candidate boxes to prefer active moving tools over the central suture pad
                # instead of spare stationary tools parked on the outer blue drape.
                ranked: list[tuple[tuple[int, int, float], float, list[float], float]] = []
                for box, sc in zip(det["boxes_norm"], det["scores"]):
                    motion = _box_nonblue_motion_score(frames_rgb, f_idx, box)
                    in_center = int(_box_iou(box, list(OPEN_CENTRAL_ROI)) > 0.05)
                    is_moving = int(motion >= OPEN_MOTION_THRESH)
                    ranked.append(((is_moving, in_center, float(sc)), motion, box, float(sc)))
                ranked.sort(key=lambda item: item[0], reverse=True)
                chosen_ranked = ranked[:max_entities]
                chosen_ranked.sort(key=lambda item: 0.5 * (item[2][0] + item[2][2]))
                c_boxes = [item[2] for item in chosen_ranked]
                c_scores = [round(item[3], 4) for item in chosen_ranked]
                c_motions = [round(item[1], 2) for item in chosen_ranked]
                c_pts, c_lbls = [], []
                for b in c_boxes:
                    p_i, l_i = refine_box_with_metal_and_blue_points(frames_rgb[f_idx], b)
                    c_pts.append(p_i)
                    c_lbls.append(l_i)
                n_active = sum(item[0][0] for item in chosen_ranked)
                n_center = sum(item[0][1] for item in chosen_ranked)
                key = (n_active, n_center, float(sum(c_motions)))
                det = {
                    "boxes_norm": c_boxes,
                    "scores": c_scores,
                    "motion_scores": c_motions,
                    "points_norm": c_pts,
                    "point_labels": c_lbls,
                    "entity_names": ["tool_left", "tool_right"][: len(c_boxes)],
                    "source": det["source"],
                    "prompt_frame_idx": f_idx,
                    "prompt_timestamp_s": round(float(timestamps_s[f_idx]), 3),
                }
                if key > best_key:
                    best_key = key
                    best_res = det
                # Do NOT early-break on AIxSuture at t=0; inspect all sparse onset frames so
                # active tools entering the suture pad beat stationary spare tools on the drape.
                continue

            n_found = len(det["boxes_norm"])
            score_sum = float(sum(det.get("scores", [])))
            det["prompt_frame_idx"] = f_idx
            det["prompt_timestamp_s"] = round(float(timestamps_s[f_idx]), 3)
            key = (n_found, 0, score_sum)
            if key > best_key:
                best_key = key
                best_res = det
            if n_found >= max_entities and det["source"] == "grounding_dino":
                break

        if best_res is not None and best_res.get("boxes_norm"):
            if is_mis and max_entities == 2 and len(best_res["boxes_norm"]) == 1:
                pf = int(best_res.get("prompt_frame_idx", 0))
                only_box = best_res["boxes_norm"][0]
                only_cx = 0.5 * (only_box[0] + only_box[2])
                missing_side = "right" if only_cx < 0.50 else "left"
                fb_box = _mis_side_fallback_box(frames_rgb[pf], missing_side)
                if fb_box is not None:
                    fb_pts, fb_lbls = refine_box_with_metal_and_blue_points(frames_rgb[pf], fb_box)
                    combined = [
                        (only_box, best_res["scores"][0], best_res["points_norm"][0], best_res["point_labels"][0]),
                        (fb_box, 0.15, fb_pts, fb_lbls),
                    ]
                    combined.sort(key=lambda item: 0.5 * (item[0][0] + item[0][2]))
                    best_res["boxes_norm"] = [x[0] for x in combined]
                    best_res["scores"] = [x[1] for x in combined]
                    best_res["points_norm"] = [x[2] for x in combined]
                    best_res["point_labels"] = [x[3] for x in combined]
                    best_res["entity_names"] = ["tool_left", "tool_right"]
                    best_res["source"] = f"{best_res['source']}+mis_side_fallback"
            return best_res

    # Non-flooding contour fallback (used for `auto_salience` / `mock` or when DINO is disabled).
    boxes_fb, scores_fb = _contour_tool_fallback_boxes(frames_rgb[0], max_entities=max_entities)
    if not boxes_fb:
        # Tight central-entry tool boxes (<12% area each — NEVER 60-75% half-screen drape boxes!).
        boxes_fb = [[0.14, 0.32, 0.38, 0.72], [0.62, 0.32, 0.86, 0.72]][:max_entities]
        scores_fb = [0.1] * len(boxes_fb)
    pts_fb, lbls_fb = [], []
    for b in boxes_fb:
        p_i, l_i = refine_box_with_metal_and_blue_points(frames_rgb[0], b)
        pts_fb.append(p_i)
        lbls_fb.append(l_i)
    return {
        "boxes_norm": boxes_fb,
        "scores": scores_fb,
        "points_norm": pts_fb,
        "point_labels": lbls_fb,
        "entity_names": ["tool_left", "tool_right"][: len(boxes_fb)],
        "prompt_frame_idx": 0,
        "prompt_timestamp_s": float(timestamps_s[0]) if timestamps_s.size else 0.0,
        "source": "contour_salience_safe",
    }


__all__ = [
    "GROUNDING_DINO_REPO",
    "MIN_TOOL_BOX_AREA",
    "MAX_TOOL_BOX_AREA",
    "CONTAINMENT_THRESHOLD",
    "OPEN_MOTION_THRESH",
    "_box_containment",
    "_box_nonblue_motion_score",
    "_mis_side_fallback_box",
    "filter_and_select_tool_boxes",
    "refine_box_with_metal_and_blue_points",
    "prestage_prompter_weights",
    "GroundingDINOToolPrompter",
    "build_video_init_prompts",
]
