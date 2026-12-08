"""Resolve official LASANA annotations, splits and video paths."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Recording:
    recording_id: str
    split: str
    video_path: Path
    score: float | None = None
    frame_fps: float | None = field(default=None, kw_only=True)


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=None, engine="python", dtype=str)
    frame.columns = frame.columns.str.strip().str.lower()
    return frame


def _column(frame, *candidates):
    for name in candidates:
        if name in frame:
            return frame[name].str.strip()
    raise ValueError(f"Expected one of {candidates}; available: {list(frame.columns)}")


def read_lasana(root: Path, task: str, camera: str, splits=("train", "val")) -> list[Recording]:
    annotation_dirs = (root / "Annotation" / "Annotation", root / "Annotation", root)
    annotations = next((p for p in annotation_dirs if (p / f"{task}.csv").is_file()), None)
    if annotations is None:
        raise FileNotFoundError(f"Could not find {task}.csv under {root}")
    scores = _read(annotations / f"{task}.csv")
    ids = ("id", "recording_id", "video_id", "video")
    split_cols = ("split", "set", "partition", "subset")
    labels = pd.DataFrame({"recording_id": _column(scores, *ids),
                           "score": _column(scores, "grs", "score", "rating")})
    split_file = annotations / f"{task}_split.csv"
    partition = _read(split_file) if split_file.is_file() else scores
    assignments = pd.DataFrame({"recording_id": _column(partition, *ids),
                                "split": _column(partition, *split_cols)})
    for frame in (labels, assignments):
        if frame.recording_id.fillna("").eq("").any() or frame.recording_id.duplicated().any():
            raise ValueError("Missing or duplicate LASANA recording IDs")
    if set(labels.recording_id) != set(assignments.recording_id):
        raise ValueError("LASANA annotation and split IDs differ")
    merged = labels.merge(assignments, on="recording_id", validate="one_to_one")
    merged["split"] = merged.split.str.lower().replace({"validation": "val", "valid": "val", "dev": "val"})
    if not merged.split.isin({"train", "val", "test"}).all():
        raise ValueError("Unknown LASANA split")
    merged = merged[merged.split.isin(splits)].copy()
    if set(merged.split) != set(splits):
        raise ValueError(f"Expected recordings for each requested split: {splits}")
    merged["score"] = pd.to_numeric(merged.score, errors="coerce")
    if not np.isfinite(merged.score).all():
        raise ValueError("Missing or invalid LASANA GRS in requested splits")

    video_dirs = (
        root / f"{task}_{camera}" / task / camera,
        root / task / camera,
    )
    videos = {}
    for folder in video_dirs:
        if folder.is_dir():
            videos = {p.stem: p for p in folder.iterdir() if p.is_file() and
                      p.suffix.lower() in {".mkv", ".mp4", ".avi", ".mov"}}
            if videos:
                break
    missing = set(merged.recording_id) - videos.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} {task} videos missing. Examples: {sorted(missing)[:5]}")
    return [Recording(row.recording_id, row.split, videos[row.recording_id], float(row.score))
            for row in merged.sort_values("recording_id").itertuples(index=False)]


def read_external(path: Path) -> list[Recording]:
    frame = pd.read_csv(path, dtype=str).fillna("")
    columns = ["recording_id", "video_path", "source", "disjoint_evidence"]
    if not set(columns) <= set(frame) or frame.empty:
        raise ValueError(f"External manifest requires {columns}")
    frame[columns] = frame[columns].apply(lambda column: column.str.strip())
    if frame[columns].eq("").any().any() or frame.recording_id.duplicated().any():
        raise ValueError("Missing external manifest data or duplicate recording IDs")
    if not frame.recording_id.str.contains(":", regex=False).all():
        raise ValueError("Use dataset:recording_id for external recordings")
    records = [Recording(row.recording_id, "external", (path.parent / row.video_path).resolve())
               for row in frame.itertuples(index=False)]
    for record in records:
        if not record.video_path.is_file():
            raise FileNotFoundError(record.video_path)
    return records
