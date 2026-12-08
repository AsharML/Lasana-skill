"""An explicit train/validation/test manifest for a mixed surgical video corpus."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lasana_skill.data.archives import media_sha256
from lasana_skill.data.manifest import Recording


@dataclass(frozen=True, kw_only=True)
class CorpusRecording(Recording):
    dataset: str
    specialty: str
    group_id: str


def read_corpus(path: Path) -> list[CorpusRecording]:
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["dataset", "specialty", "recording_id", "group_id", "split", "video_path"]
    if frame.empty or not set(required) <= set(frame):
        raise ValueError(f"Corpus manifest requires {required}")
    frame = frame.apply(lambda column: column.str.strip())
    if frame[required].eq("").any().any():
        raise ValueError("Corpus manifest contains an empty required field")
    if not frame.split.isin({"train", "val", "test"}).all():
        raise ValueError("Corpus split must be train, val, or test")
    if frame.duplicated(["dataset", "recording_id"]).any():
        raise ValueError("Recording IDs must be unique within each dataset")
    if any(frame[column].str.contains(":", regex=False).any() for column in ("dataset", "recording_id")):
        raise ValueError("Dataset names and recording IDs cannot contain ':'")
    if frame.groupby(["dataset", "group_id"]).split.nunique().gt(1).any():
        raise ValueError("A recording group appears in multiple splits within a dataset")
    if "shared_case_id" in frame:
        shared = frame[frame.shared_case_id.ne("")]
        if shared.groupby("shared_case_id").split.nunique().gt(1).any():
            raise ValueError("A shared case appears in multiple splits across datasets")
    if frame.groupby("dataset").specialty.nunique().gt(1).any():
        raise ValueError("Assign exactly one specialty to each dataset")
    if not frame.split.eq("train").any():
        raise ValueError("Corpus manifest needs training recordings")

    records = []
    paths = set()
    for row in frame.itertuples(index=False):
        video = (path.parent / row.video_path).resolve()
        cadence = getattr(row, "frame_fps", "")
        frame_fps = float(cadence) if cadence else None
        if frame_fps is not None:
            if not np.isfinite(frame_fps) or frame_fps <= 0:
                raise ValueError(f"Invalid frame_fps for {row.dataset}/{row.recording_id}")
            if not video.is_dir():
                raise ValueError(f"frame_fps requires a PNG frame directory: {video}")
        elif video.is_dir():
            raise ValueError(f"PNG frame directories require frame_fps: {video}")
        elif not video.is_file():
            raise FileNotFoundError(video)
        if video in paths:
            raise ValueError(f"Repeated video path: {video}")
        paths.add(video)
        value = getattr(row, "score", "")
        score = float(value) if value else None
        if score is not None and not np.isfinite(score):
            raise ValueError(f"Invalid score for {row.dataset}/{row.recording_id}")
        records.append(CorpusRecording(
            recording_id=f"{row.dataset}:{row.recording_id}",
            split=row.split, video_path=video, score=score, frame_fps=frame_fps,
            dataset=row.dataset, specialty=row.specialty, group_id=row.group_id,
        ))
    return records


def check_split_overlap(records: Iterable[CorpusRecording]) -> dict[str, str]:
    """Hash each input once and reject exact video copies across data splits."""
    split_by_hash = {}
    hashes = {}
    for record in records:
        digest = media_sha256(record.video_path)
        if split_by_hash.setdefault(digest, record.split) != record.split:
            raise ValueError(f"Video content overlaps splits: {record.recording_id}")
        hashes[record.recording_id] = digest
    return hashes


def balanced_weights(records: list[CorpusRecording]) -> np.ndarray:
    """Give each specialty equal weight, then each dataset within its specialty."""
    frame = pd.DataFrame(((r.specialty, r.dataset) for r in records), columns=["specialty", "dataset"])
    dataset_size = frame.groupby("dataset").specialty.transform("size").to_numpy()
    datasets_in_specialty = frame.groupby("specialty").dataset.transform("nunique").to_numpy()
    weights = 1.0 / (dataset_size * datasets_in_specialty)
    return weights / weights.sum()
