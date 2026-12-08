"""Documented SurgMotion-15M sources and preparation of mounted corpus inputs."""

from collections.abc import Mapping
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pandas as pd

from lasana_skill.data.corpus import read_corpus


# Named sources from Table 1. Their public releases can differ from the teacher's subset.
SOURCES = {
    "PitVis": ("neurosurgery", "https://rdr.ucl.ac.uk/articles/dataset/PitVis_Challenge_Endoscopic_Pituitary_Surgery_videos/26531686",
               "Open challenge training/validation videos"),
    "AVOS": ("general_surgery", "https://research.bidmc.org/surgical-informatics/avos",
             "Access request; verify the released video list"),
    "OphNet": ("ophthalmology", "https://github.com/minghu0830/OphNet-benchmark",
               "Untrimmed videos via the publisher's Hugging Face release"),
    "CATARACTS": ("ophthalmology", "https://cataracts.grand-challenge.org/Data/",
                  "Challenge video collection; verify current access"),
    "MultiBypass140": ("gastric_surgery", "https://github.com/CAMMA-public/MultiBypass140",
                       "Official public video archives and split metadata"),
    "CoPESD": ("gastric_surgery", "https://github.com/gkw0010/CoPESD",
               "Released image/annotation data; compatible videos unverified"),
    "Cholec80": ("cholecystectomy", "https://camma.unistra.fr/datasets/",
                 "Official public video download"),
    "M2CAI-2016": ("cholecystectomy", "https://camma.unistra.fr/datasets/",
                   "Request workflow videos; overlap with Cholec80"),
    "EndoFM": ("colonoscopy", "https://github.com/openmedlab/Endo-FM#datasets",
               "Component releases; SurgMotion's exact clip list unverified"),
    "AutoLaparo": ("gynecology", "https://autolaparo.github.io/Home.html",
                   "Request access from the dataset authors"),
    "PSI-AVA": ("urology", "https://github.com/BCV-Uniandes/TAPIR#psi-ava",
                "Sampled frames; authors point to GraSP for original videos"),
    "PmLR50": ("hepatic_surgery", "https://github.com/RascalGdd/PmNet",
               "Request processed frames; compatible videos unverified"),
    "JIGSAWS": ("skill_training", "https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/",
                "Academic access request; stereo videos and skill scores"),
    "AIxSuture": ("skill_training", "https://zenodo.org/records/7940583",
                  "Open videos and OSATS workbook; about 102 GB"),
    "EgoSurgery": ("breast_surgery", "https://github.com/Fujiry0/EgoSurgery",
                   "Request access from the dataset authors"),
}

VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
ARCHIVE_SUFFIXES = {".7z", ".gz", ".rar", ".tar", ".zip"}


def _normalized(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def inspect_mounts(root: Path = Path("/kaggle/input")) -> pd.DataFrame:
    """Inventory mounted inputs without opening videos, archives, or using GPU."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory {root} is missing. Run this in the Kaggle kernel.")
    mounts = [p for p in root.iterdir() if p.is_dir()
              and p.name not in {"datasets", "competitions", "models"}]
    mounts.extend(p for p in (root / "datasets").glob("*/*") if p.is_dir())
    mounts.extend(p for p in (root / "competitions").glob("*") if p.is_dir())
    alias = {"M2CAI-2016": ("m2cai16", "m2cai2016"), "PmLR50": ("pmlr50", "pmnet")}
    matches = {dataset: [] for dataset in SOURCES}
    unmatched = []
    for path in sorted(mounts):
        name = _normalized(path.name)
        found = [dataset for dataset in SOURCES
                 if any(part in name for part in alias.get(dataset, (_normalized(dataset),)))]
        if len(found) == 1:
            matches[found[0]].append(path)
        else:
            unmatched.append(path)

    rows = []
    for dataset, (_, url, access) in SOURCES.items():
        paths = matches[dataset]
        for path in paths or [None]:
            rows.append(_inventory(dataset, path, url, access))
    rows.extend(_inventory("", path, "", "") for path in unmatched)
    return pd.DataFrame(rows)


def _inventory(dataset, path, url, access):
    videos = archives = images = 0
    if path is not None:
        for _, _, names in os.walk(path):
            for name in names:
                filename = Path(name.lower())
                suffix = filename.suffix
                videos += suffix in VIDEO_SUFFIXES
                images += suffix in {".jpg", ".jpeg", ".png"}
                archives += suffix in ARCHIVE_SUFFIXES or bool(
                    re.search(r"\.(?:tar\.gz\.\d+|zip\.part\d+)$", filename.name)
                )
    status = "Not detected"
    if path is not None:
        status = "Video files found" if videos else "No extracted video files"
        if (dataset == "Cholec80" and images and (path / "frames").is_dir()
                and (path / "phase_annotations").is_dir()):
            status = "Cholec80 frame sequences found"
    return {
        "dataset": dataset, "status": status, "mount": str(path) if path else "",
        "videos": videos, "images": images, "archives": archives,
        "access": access, "source": url,
    }


def pitvis_split_table(root: Path, destination: Path) -> Path:
    """Write the suggested split for the 25 videos in the public PitVis release."""
    # Das et al., MedIA 2025, Section 3.2. The challenge test videos are separate.
    validation = {1, 12, 21, 24, 25}
    videos = {}
    for path in Path(root).rglob("*.mp4"):
        match = re.fullmatch(r"video_(\d+)", path.stem)
        if match:
            number = int(match[1])
            if number in videos:
                raise ValueError(f"Multiple PitVis files for video {number}")
            videos[number] = path.resolve()
    if videos.keys() != set(range(1, 26)):
        raise ValueError("Expected the 25 extracted public PitVis videos named video_<number>.mp4")
    table = pd.DataFrame([
        {"recording_id": f"video_{number:02d}", "group_id": f"video_{number:02d}",
         "split": "val" if number in validation else "train", "video_path": str(path)}
        for number, path in sorted(videos.items())
    ])
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    return destination


def assemble_manifest(split_tables: Mapping[str, Path], destination: Path) -> Path:
    """Join reviewed per-source splits and add Table 1 specialties."""
    if not split_tables:
        raise ValueError("Provide at least one dataset split table")
    tables = []
    for dataset, source in split_tables.items():
        specialty, _, _ = SOURCES[dataset]
        source = Path(source)
        table = pd.read_csv(source, dtype=str, keep_default_na=False)
        required = ["recording_id", "group_id", "split", "video_path"]
        if table.empty or not set(required) <= set(table):
            raise ValueError(f"{source} requires {required}")
        columns = required + [c for c in ("score", "shared_case_id", "frame_fps") if c in table]
        table = table[columns].copy()
        if table.video_path.str.strip().eq("").any():
            raise ValueError(f"{source} contains an empty video path")
        table["video_path"] = [(source.parent / value.strip()).resolve() for value in table.video_path]
        table.insert(0, "specialty", specialty)
        table.insert(0, "dataset", dataset)
        tables.append(table)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".csv", delete=False) as file:
        temporary = Path(file.name)
    try:
        pd.concat(tables, ignore_index=True).to_csv(temporary, index=False)
        read_corpus(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
