"""Deterministic video windows and time-aligned student clips."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from lasana_skill.config import Sampling


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frames: int


def _step(video: VideoInfo, sampling: Sampling) -> float:
    if sampling.source_stride is not None:
        return sampling.source_stride
    if sampling.fps > video.fps + 1e-6:
        raise ValueError(f"Requested {sampling.fps:g} FPS from a {video.fps:g} FPS video")
    return max(1.0, video.fps / sampling.fps)


def window_indices(video: VideoInfo, sampling: Sampling) -> np.ndarray:
    """Use a regular grid, cover the tail, and repeat the last sample in short videos."""
    grid = np.rint(np.arange(0, video.frames, _step(video, sampling))).astype(np.int64)
    grid = grid[grid < video.frames]
    last = max(0, len(grid) - sampling.frames)
    starts = np.arange(0, last + 1, sampling.frames)
    if starts[-1] != last:
        starts = np.append(starts, last)
    positions = starts[:, None] + np.arange(sampling.frames)
    return grid[np.minimum(positions, len(grid) - 1)]


def aligned_student_indices(
    video: VideoInfo, teacher_frames: np.ndarray, sampling: Sampling, clips: int
) -> np.ndarray:
    """Cover the teacher's time span with local clips at the student's own cadence."""
    step = _step(video, sampling)
    first, last = map(int, (teacher_frames[0], teacher_frames[-1]))
    offsets = np.rint(np.arange(sampling.frames) * step).astype(np.int64)
    latest = max(first, last - offsets[-1])
    count = min(clips, 1 + (latest - first) // (offsets[-1] + 1))
    starts = np.rint(np.linspace(first, latest, count)).astype(np.int64)
    if count == 1:
        starts[0] = (first + latest) // 2
    return np.minimum(starts[:, None] + offsets, last)


@contextmanager
def open_video(path: Path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite([fps, count]).all() or fps <= 0 or count < 1:
            raise ValueError(f"Invalid frame rate or frame count in {path}")
        yield capture, VideoInfo(fps, int(count))
    finally:
        capture.release()


def _crop_rgb(frame: np.ndarray, side: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = side / min(height, width)
    size = (round(width * scale), round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, size, interpolation=interpolation)
    left, top = (size[0] - side) // 2, (size[1] - side) // 2
    return cv2.cvtColor(resized[top:top + side, left:left + side], cv2.COLOR_BGR2RGB)


def decode_clips(capture, path: Path, indices: np.ndarray, side: int) -> np.ndarray:
    unique, inverse = np.unique(indices, return_inverse=True)
    frames = []
    position = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
    for index in unique:
        if index < position or index - position > 30:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                raise OSError(f"Cannot seek to frame {index} in {path}")
            position = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
        if position > index:
            raise OSError(f"Decoder skipped frame {index} in {path}")
        while position < index:
            if not capture.grab():
                raise OSError(f"Cannot reach frame {index} in {path}")
            position += 1
        ok, frame = capture.read()
        if not ok:
            raise OSError(f"Cannot decode frame {index} in {path}")
        frames.append(_crop_rgb(frame, side))
        position = int(index) + 1
    return np.stack(frames)[inverse.reshape(indices.shape)]


def stream_windows(path: Path, sampling: Sampling, consume) -> VideoInfo:
    """Decode sequentially and pass one sampled window at a time to consume."""
    frames = deque(maxlen=sampling.frames)
    indices = deque(maxlen=sampling.frames)
    sample_count = 0
    decoded = 0
    with open_video(path) as (capture, reported):
        step = _step(reported, sampling)
        next_sample = 0
        while capture.grab():
            index = decoded
            decoded += 1
            if index != next_sample:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise OSError(f"Cannot retrieve frame {index} in {path}")
            frames.append(_crop_rgb(frame, sampling.crop_size))
            indices.append(index)
            sample_count += 1
            next_sample = round(sample_count * step)
            if sample_count % sampling.frames == 0:
                consume(np.asarray(indices, dtype=np.int64), np.stack(frames))

    if not indices:
        raise OSError(f"No readable frames in {path}")
    if decoded != reported.frames:
        print(f"{path.name}: decoded {decoded} frames; container reported {reported.frames}",
              flush=True)
    if sample_count % sampling.frames:
        pad = sampling.frames - len(indices)
        tail_indices = [*indices, *([indices[-1]] * pad)]
        tail_frames = [*frames, *([frames[-1]] * pad)]
        consume(np.asarray(tail_indices, dtype=np.int64), np.stack(tail_frames))
    return VideoInfo(reported.fps, decoded)
