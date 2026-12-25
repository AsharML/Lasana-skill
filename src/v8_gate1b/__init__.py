"""Gate 1B: Full 103-trial JIGSAWS physical-fidelity (76D dVRK) & 8-fold LOUO package."""

from __future__ import annotations

import random

import numpy as np
import torch

JIGSAWS_TASKS: tuple[str, ...] = ("Suturing", "Knot_Tying", "Needle_Passing")
JIGSAWS_GRS_COLS: tuple[str, ...] = (
    "respect_tissue",
    "suture_needle",
    "time_motion",
    "flow_operation",
    "overall_perf",
    "final_quality",
)
JIGSAWS_ALL_TARGETS: tuple[str, ...] = (*JIGSAWS_GRS_COLS, "grs_total_6", "grs_total_5")

DVRK_FPS = 30.0
TARGET_FPS = 15.0
WINDOW_S = 16.0
STRIDE_S = 8.0
WINDOW_FRAMES = 16
CROP_SIZE = 224
GRID_SIZE = 14
TUBELET_T = 8
FEATURE_DIM = 1024

DEFAULT_MIN_DELTA_RHO = 0.03
DEFAULT_ORACLE_PASS_RHO = 0.30
DEFAULT_ORACLE_FAIL_RHO = 0.15


def seed_everything(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


__all__ = [
    "JIGSAWS_TASKS",
    "JIGSAWS_GRS_COLS",
    "JIGSAWS_ALL_TARGETS",
    "DVRK_FPS",
    "TARGET_FPS",
    "WINDOW_S",
    "STRIDE_S",
    "WINDOW_FRAMES",
    "CROP_SIZE",
    "GRID_SIZE",
    "TUBELET_T",
    "FEATURE_DIM",
    "DEFAULT_MIN_DELTA_RHO",
    "DEFAULT_ORACLE_PASS_RHO",
    "DEFAULT_ORACLE_FAIL_RHO",
    "seed_everything",
]
