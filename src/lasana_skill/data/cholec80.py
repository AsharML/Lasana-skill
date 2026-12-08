"""Index the ganumatta/cholec80 PNG release and align its annotations."""

from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from lasana_skill.data.windows import numbered_pngs


FRAME_FPS = 1.0
SOURCE_FPS = 25
PHASES = {
    "Preparation", "CalotTriangleDissection", "ClippingCutting", "GallbladderDissection",
    "GallbladderPackaging", "CleaningCoagulation", "GallbladderRetraction",
}
TOOLS = ("Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag")


def _case_name(case: int) -> str:
    if case not in range(1, 81):
        raise ValueError(f"Cholec80 case must be 1–80, got {case}")
    return f"video{case:02d}"


def _annotations(path: Path, names: tuple[str, ...], stride: int) -> pd.DataFrame:
    table = pd.read_csv(path, sep="\t", keep_default_na=False, dtype={"Frame": "int64"})
    if table.empty or not {"Frame", *names} <= set(table):
        raise ValueError(f"Missing Cholec80 annotation columns or rows in {path}")
    if not np.array_equal(table["Frame"], np.arange(len(table)) * stride):
        raise ValueError(f"Invalid Cholec80 annotation cadence in {path}")
    return table.set_index("Frame").loc[:, list(names)]


def read_cholec80_case(root: Path, case: int) -> pd.DataFrame:
    """Return one row per mounted PNG, with the labels at its source frame."""
    root = Path(root)
    name = _case_name(case)
    frames = numbered_pngs(root / "frames" / name)
    phases = _annotations(root / "phase_annotations" / f"{name}-phase.txt", ("Phase",), 1)
    tools = _annotations(root / "tool_annotations" / f"{name}-tool.txt", TOOLS, SOURCE_FPS)
    if not phases["Phase"].isin(PHASES).all() or not tools.isin((0, 1)).to_numpy().all():
        raise ValueError(f"Invalid phase or tool labels for Cholec80 {name}")

    # The uploader maps filename 000001 to source frame 0, then advances 25 source frames.
    source_frames = np.arange(len(frames)) * SOURCE_FPS
    expected = (len(phases) - 1) // SOURCE_FPS + 1
    # A final partial second may be absent from the extracted images.
    if len(frames) not in (expected - 1, expected) or source_frames[-1] not in tools.index:
        raise ValueError(f"Unexpected PNG count or uncovered labels for Cholec80 {name}")
    labels = phases.loc[source_frames].join(tools.loc[source_frames]).reset_index()
    labels = labels.rename(columns={"Frame": "source_frame", "Phase": "phase"})
    labels.insert(0, "time_seconds", source_frames / SOURCE_FPS)
    labels.insert(0, "frame_path", frames)
    return labels


def cholec80_split_table(
    root: Path, destination: Path, *, cases: Iterable[int] = range(1, 81),
) -> Path:
    """Validate mounted cases and write the SurgMotion Cholec80 train/test split."""
    root = Path(root).resolve()
    selected = sorted(cases)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Provide one or more distinct Cholec80 case numbers")
    rows = []
    for case in selected:
        name = _case_name(case)
        labels = read_cholec80_case(root, case)
        rows.append({
            "recording_id": name, "group_id": name, "split": "train" if case <= 40 else "test",
            "video_path": root / "frames" / name, "frame_fps": FRAME_FPS, "frame_count": len(labels),
        })
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".csv", delete=False) as file:
        temporary = Path(file.name)
    try:
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
