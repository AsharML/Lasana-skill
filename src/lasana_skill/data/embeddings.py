"""Content-addressed teacher feature archives generated from the source videos."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from lasana_skill.config import Sampling
from lasana_skill.data.archives import media_sha256, save_archive
from lasana_skill.data.frame_cache import cache_video, stream_cached_windows
from lasana_skill.data.manifest import Recording
from lasana_skill.data.windows import stream_windows


@dataclass(frozen=True)
class Features:
    vectors: np.ndarray
    indices: np.ndarray
    source_fps: float
    source_frames: int

    @property
    def duration(self) -> float:
        return self.source_frames / self.source_fps


def _read_features(archive, path: Path, frames: int) -> Features:
    vectors = archive["vectors"]
    indices = archive["indices"]
    if (vectors.ndim != 2 or indices.shape != (len(vectors), frames)
            or len(vectors) == 0 or not np.isfinite(vectors).all()):
        raise ValueError(f"Invalid embedding cache: {path}")
    return Features(vectors, indices, float(archive["fps"]), int(archive["frames"]))


def read_cached_features(
    root: Path, recording_ids: set[str], sampling: Sampling, provenance: dict,
) -> dict[str, Features]:
    """Read a previous run's features without opening the model or the videos."""
    features = {}
    sampling_metadata = asdict(sampling)
    for path in sorted(root.glob("*/*.npz")):
        if len(path.stem) != 64 or path.parent.name != path.stem[:2]:
            continue
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            recording_id = metadata.get("recording_id")
            if (recording_id not in recording_ids or metadata.get("schema") != 1
                    or metadata.get("encoder") != provenance
                    or metadata.get("sampling") != sampling_metadata):
                continue
            if recording_id in features:
                raise ValueError(f"Multiple cached videos match recording {recording_id!r}")
            features[recording_id] = _read_features(archive, path, sampling.frames)
    missing = recording_ids - features.keys()
    if missing:
        raise FileNotFoundError(
            f"No matching embeddings for {len(missing)} recordings in {root}. "
            f"Examples: {sorted(missing)[:5]}"
        )
    return features


def extract(
    record: Recording, sampling: Sampling, encoder, root: Path, *, frames_root: Path | None = None,
    video_sha: str | None = None,
) -> Features:
    video_sha = video_sha or media_sha256(record.video_path)
    meta = {
        "schema": 1, "recording_id": record.recording_id, "video_sha256": video_sha,
        "sampling": asdict(sampling), "encoder": encoder.provenance,
    }
    if record.frame_fps is not None:
        meta["frame_fps"] = record.frame_fps
    metadata = json.dumps(meta, sort_keys=True)
    digest = hashlib.sha256(metadata.encode()).hexdigest()
    path = root / digest[:2] / f"{digest}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["metadata"]) != metadata:
                raise ValueError(f"Invalid embedding cache: {path}")
            return _read_features(archive, path, sampling.frames)

    windows, embeddings = [], []

    def encode_window(indices, frames):
        windows.append(indices)
        embeddings.append(encoder(frames))

    if frames_root is None:
        info = stream_windows(record.video_path, sampling, encode_window, frame_fps=record.frame_fps)
    else:
        cached = cache_video(record.video_path, sampling, frames_root, video_sha,
                             frame_fps=record.frame_fps)
        info = stream_cached_windows(cached, sampling, encode_window)
    indices = np.stack(windows)
    vectors = np.stack(embeddings)
    save_archive(path, metadata=metadata, vectors=vectors, indices=indices,
                 timestamps=indices / info.fps, fps=info.fps, frames=info.frames)
    return Features(vectors, indices, info.fps, info.frames)
