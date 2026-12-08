"""Deterministic video windows and time-aligned student clips."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re

import cv2
import numpy as np

from lasana_skill.config import Sampling


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frames: int


def numbered_pngs(directory: Path) -> tuple[Path, ...]:
    """Read a case-named, one-based PNG sequence in time order."""
    pattern = re.compile(rf"{re.escape(directory.name)}_(\d+)\.png", re.IGNORECASE)
    files = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if not entry.name.lower().endswith(".png") or not entry.is_file():
                continue
            match = pattern.fullmatch(entry.name)
            if match is None:
                raise ValueError(f"Unexpected frame filename: {entry.path}")
            files.append((int(match[1]), Path(entry.path)))
    files.sort()
    if not files or any(number != index for index, (number, _) in enumerate(files, 1)):
        raise ValueError(f"Expected consecutive one-based PNG frames in {directory}")
    return tuple(path for _, path in files)


@dataclass(frozen=True)
class FrameSequence:
    paths: tuple[Path, ...]

    def read(self, index: int) -> np.ndarray:
        path = self.paths[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot decode frame: {path}")
        return image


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
def open_video(path: Path, *, frame_fps: float | None = None):
    if frame_fps is not None:
        if not np.isfinite(frame_fps) or frame_fps <= 0:
            raise ValueError(f"Invalid PNG frame rate for {path}")
        paths = numbered_pngs(path)
        yield FrameSequence(paths), VideoInfo(frame_fps, len(paths))
        return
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


def _resize_short_side(frame: np.ndarray, side: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = side / min(height, width)
    size = (round(width * scale), round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, size, interpolation=interpolation)


def center_crop(frame: np.ndarray, side: int) -> np.ndarray:
    height, width = frame.shape[:2]
    left, top = (width - side) // 2, (height - side) // 2
    return frame[top:top + side, left:left + side]


def _crop_rgb(frame: np.ndarray, side: int) -> np.ndarray:
    crop = center_crop(_resize_short_side(frame, side), side)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def decode_clips(capture, path: Path, indices: np.ndarray, side: int, *, seek: bool = True) -> np.ndarray:
    unique, inverse = np.unique(indices, return_inverse=True)
    if isinstance(capture, FrameSequence):
        if (unique < 0).any() or (unique >= len(capture.paths)).any():
            raise OSError(f"Frame index outside sequence: {path}")
        frames = [_crop_rgb(capture.read(index), side) for index in unique]
        return np.stack(frames)[inverse.reshape(indices.shape)]
    frames = []
    position = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
    for index in unique:
        if seek and (index < position or index - position > 30):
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


def stream_samples(
    path: Path, sampling: Sampling, consume, *, uncropped=False, frame_fps: float | None = None,
) -> VideoInfo:
    """Decode the sampling grid once and emit each sampled frame and its source index."""
    sample_count = 0
    decoded = 0
    with open_video(path, frame_fps=frame_fps) as (capture, reported):
        step = _step(reported, sampling)
        if isinstance(capture, FrameSequence):
            for offset in np.arange(0, reported.frames, step):
                index = round(float(offset))
                if index >= reported.frames:
                    break
                image = capture.read(index)
                if uncropped:
                    frame = cv2.cvtColor(_resize_short_side(image, sampling.crop_size), cv2.COLOR_BGR2RGB)
                else:
                    frame = _crop_rgb(image, sampling.crop_size)
                consume(index, frame)
            return reported
        next_sample = 0
        while capture.grab():
            index = decoded
            decoded += 1
            if index != next_sample:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise OSError(f"Cannot retrieve frame {index} in {path}")
            if uncropped:
                frame = cv2.cvtColor(_resize_short_side(frame, sampling.crop_size), cv2.COLOR_BGR2RGB)
            else:
                frame = _crop_rgb(frame, sampling.crop_size)
            consume(index, frame)
            sample_count += 1
            next_sample = round(sample_count * step)

    if not sample_count:
        raise OSError(f"No readable frames in {path}")
    if decoded != reported.frames:
        print(f"{path.name}: decoded {decoded} frames; container reported {reported.frames}",
              flush=True)
    return VideoInfo(reported.fps, decoded)


def assemble_windows(sampling: Sampling, read_samples, consume) -> VideoInfo:
    """Group sampled frames into clips with the same tail and padding as window_indices."""
    frames = deque(maxlen=sampling.frames)
    indices = deque(maxlen=sampling.frames)
    sample_count = 0

    def add(index, frame):
        nonlocal sample_count
        indices.append(index)
        frames.append(frame)
        sample_count += 1
        if sample_count % sampling.frames == 0:
            consume(np.asarray(indices, dtype=np.int64), np.stack(frames))

    info = read_samples(add)
    if sample_count % sampling.frames:
        pad = sampling.frames - len(indices)
        tail_indices = [*indices, *([indices[-1]] * pad)]
        tail_frames = [*frames, *([frames[-1]] * pad)]
        consume(np.asarray(tail_indices, dtype=np.int64), np.stack(tail_frames))
    return info


def stream_windows(
    path: Path, sampling: Sampling, consume, *, frame_fps: float | None = None,
) -> VideoInfo:
    """Decode sequentially and pass one sampled window at a time to consume."""
    return assemble_windows(
        sampling, lambda add: stream_samples(path, sampling, add, frame_fps=frame_fps), consume,
    )
