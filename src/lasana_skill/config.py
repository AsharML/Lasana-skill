"""Run configuration shared by the notebook and CLI."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Sampling:
    frames: int
    crop_size: int
    fps: float | None = None
    source_stride: int | None = None

    def __post_init__(self):
        if (self.fps is None) == (self.source_stride is None):
            raise ValueError("Set exactly one of fps and source_stride")
        if self.frames < 2 or self.crop_size < 1:
            raise ValueError("Invalid clip dimensions")
        if self.fps is not None and self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.source_stride is not None and self.source_stride < 1:
            raise ValueError("source_stride must be positive")


@dataclass(frozen=True)
class Teacher:
    model: str
    sampling: Sampling
    checkout: Path | None = None
    checkpoint: Path | None = None


@dataclass(frozen=True)
class Study:
    root: Path
    task: str
    camera: str
    cache: Path
    outputs: Path
    upstream: Path
    ridge_alpha: float
    teachers: dict[str, Teacher]


@dataclass(frozen=True)
class Student:
    teacher: str
    variant: str
    sampling: Sampling
    clips_per_window: int
    seed: int
    distill_epochs: int
    max_windows_per_record: int
    regression_epochs: int
    learning_rate: float


def load_study(path: str | Path) -> Study:
    with Path(path).open("rb") as file:
        config = tomllib.load(file)
    data = config["data"]
    paths = config["paths"]
    teachers = {}
    for name, settings in config["teachers"].items():
        settings = settings.copy()
        model = settings.pop("model")
        checkout = settings.pop("checkout", None)
        checkpoint = settings.pop("checkpoint", None)
        teachers[name] = Teacher(
            model, Sampling(**settings),
            Path(checkout) if checkout else None,
            Path(checkpoint) if checkpoint else None,
        )
    ridge_alpha = float(config.get("probe", {}).get("ridge_alpha", 1.0))
    if not math.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ValueError("probe.ridge_alpha must be finite and positive")
    return Study(
        Path(os.getenv("LASANA_ROOT", data["root"])),
        data["task"], data["camera"],
        Path(paths["cache"]), Path(paths["outputs"]), Path(paths["upstream"]),
        ridge_alpha, teachers,
    )


def load_student(path: str | Path) -> Student:
    with Path(path).open("rb") as file:
        settings = tomllib.load(file)["student"]
    keys = ("frames", "crop_size", "fps", "source_stride")
    sampling = Sampling(**{key: settings.pop(key) for key in keys if key in settings})
    return Student(sampling=sampling, **settings)
