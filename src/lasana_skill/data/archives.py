"""Content hashing and atomic NumPy cache writes."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lasana_skill.data.windows import numbered_pngs


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def media_sha256(path: Path) -> str:
    if path.is_file():
        return file_sha256(path)
    digest = hashlib.sha256(b"ordered-png-frames-v1\0")
    for frame in numbered_pngs(path):
        digest.update(bytes.fromhex(file_sha256(frame)))
    return digest.hexdigest()


def save_archive(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
