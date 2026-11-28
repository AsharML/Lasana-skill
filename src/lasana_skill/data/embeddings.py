"""Content-addressed teacher feature archives generated from the source videos."""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lasana_skill.config import Sampling
from lasana_skill.data.manifest import Recording
from lasana_skill.data.windows import decode_clips, open_video, window_indices


@dataclass(frozen=True)
class Features:
    vectors: np.ndarray
    indices: np.ndarray
    source_fps: float
    source_frames: int

    @property
    def duration(self) -> float:
        return self.source_frames / self.source_fps


def extract(record: Recording, sampling: Sampling, encoder, root: Path) -> Features:
    with record.video_path.open("rb") as file:
        video_sha = hashlib.file_digest(file, "sha256").hexdigest()
    meta = {
        "schema": 1, "recording_id": record.recording_id, "video_sha256": video_sha,
        "sampling": asdict(sampling), "encoder": encoder.provenance,
    }
    metadata = json.dumps(meta, sort_keys=True)
    digest = hashlib.sha256(metadata.encode()).hexdigest()
    path = root / digest[:2] / f"{digest}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            vectors = archive["vectors"]
            indices = archive["indices"]
            if (str(archive["metadata"]) != metadata or vectors.ndim != 2 or
                    indices.shape != (len(vectors), sampling.frames) or
                    len(vectors) == 0 or not np.isfinite(vectors).all()):
                raise ValueError(f"Invalid embedding cache: {path}")
            return Features(vectors, indices, float(archive["fps"]), int(archive["frames"]))

    with open_video(record.video_path) as (capture, info):
        indices = window_indices(info, sampling)
        vectors = np.stack([
            encoder(decode_clips(capture, record.video_path, window, sampling.crop_size))
            for window in indices
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        np.savez(temporary, metadata=metadata, vectors=vectors, indices=indices,
                 timestamps=indices / info.fps, fps=info.fps, frames=info.frames)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return Features(vectors, indices, info.fps, info.frames)
