"""Kaggle cache of sampled RGB frames before the final crop."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from lasana_skill.config import Sampling, Study
from lasana_skill.data.archives import file_sha256, save_archive
from lasana_skill.data.manifest import read_lasana
from lasana_skill.data.windows import VideoInfo, assemble_windows, center_crop, stream_samples


def cache_video(
    source: Path, sampling: Sampling, root: Path, video_sha: str, *, frame_fps: float | None = None,
) -> Path:
    info_fields = {
        "schema": 1, "video_sha256": video_sha,
        "fps": sampling.fps, "source_stride": sampling.source_stride,
        "short_side": sampling.crop_size,
    }
    if frame_fps is not None:
        info_fields["frame_fps"] = frame_fps
    metadata = json.dumps(info_fields, sort_keys=True)
    key = hashlib.sha256(metadata.encode()).hexdigest()
    path = root / key[:2] / f"{key}.npz"
    if path.exists():
        return path

    indices, frames = [], []

    def collect(index, frame):
        indices.append(index)
        frames.append(frame)

    info = stream_samples(source, sampling, collect, uncropped=True, frame_fps=frame_fps)
    save_archive(path, metadata=metadata, indices=np.asarray(indices, dtype=np.int64),
                 rgb=np.stack(frames), fps=info.fps, source_frames=info.frames)
    return path


def stream_cached_windows(path: Path, sampling: Sampling, consume) -> VideoInfo:
    def read_samples(add):
        with np.load(path, allow_pickle=False) as archive:
            info = VideoInfo(float(archive["fps"]), int(archive["source_frames"]))
            indices = archive["indices"]
            frames = archive["rgb"]
        if (not len(indices) or frames.ndim != 4 or frames.dtype != np.uint8
                or frames.shape[-1] != 3 or min(frames.shape[1:3]) != sampling.crop_size
                or len(indices) != len(frames)):
            raise ValueError(f"Invalid frame cache: {path}")
        for index, frame in zip(indices, frames):
            add(index, center_crop(frame, sampling.crop_size))
        return info

    return assemble_windows(sampling, read_samples, consume)


def prepare_frame_cache(
    study: Study, name: str = "surgmotion", *, limit: int | None = None,
) -> Path:
    """Build frame archives on CPU for the official train and validation recordings."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    sampling = study.teachers[name].sampling
    root = study.cache.parent / "frames"
    records = read_lasana(study.root, study.task, study.camera)[:limit]
    for record in tqdm(records, desc=f"{name} frame cache"):
        cache_video(record.video_path, sampling, root, file_sha256(record.video_path))
    return root
