"""Gate 2 package: full 314-video AIxSuture 5 FPS tracking + Pass-2 ring pooling + 4-fold CV."""

from __future__ import annotations

from src.v8_gate0 import seed_everything

DEFAULT_TRACK_FPS = 5.0
WINDOW_S = 16.0
STRIDE_S = 8.0
WINDOW_FRAMES = 16
CROP_SIZE = 224
TUBELET_T = 8
GRID_SIZE = 14
FEATURE_DIM = 1024
DEFAULT_MIN_MASK_COVERAGE = 0.02
DEFAULT_RCLONE_REMOTE = "gdrive:ssa_cache/gate2"
DEFAULT_MAX_RUNTIME_HOURS = 11.0
DEFAULT_CHECKPOINT_INTERVAL_MIN = 60.0

__all__ = [
    "DEFAULT_TRACK_FPS",
    "WINDOW_S",
    "STRIDE_S",
    "WINDOW_FRAMES",
    "CROP_SIZE",
    "TUBELET_T",
    "GRID_SIZE",
    "FEATURE_DIM",
    "DEFAULT_MIN_MASK_COVERAGE",
    "DEFAULT_RCLONE_REMOTE",
    "DEFAULT_MAX_RUNTIME_HOURS",
    "DEFAULT_CHECKPOINT_INTERVAL_MIN",
    "seed_everything",
]
