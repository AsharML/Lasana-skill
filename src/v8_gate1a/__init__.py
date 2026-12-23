"""Isolated Gate 1A implementation for SPEC_02_DUAL_DOMAIN_GATE1A (v8 plan).

Covers Phase 0b (OD-1 tracker smoke test) and Dual-Domain Gate 1A
(tracking survival, 14x14 peritool-ring coverage, and stationary noise-floor gate).
"""

from __future__ import annotations

from src.v8_gate0 import seed_everything

TARGET_FPS = 15.0
GRID_SIZE = 14
TUBELET_T = 8
WINDOW_S = 16.0
STRIDE_S = 8.0

DEFAULT_SNR_THRESHOLD = 2.0
SURVIVAL_PASS_THRESHOLD = 0.80
TELEPORT_NORM_THRESHOLD = 0.15

MAX_INTERP_GAP_S = 0.5
SAVGOL_WINDOW_S = 0.5
SAVGOL_POLYORDER = 3

BANDPOWER_FMIN_HZ = 3.0
BANDPOWER_FMAX_HZ = 6.0
BANDPOWER_MIN_SEG_S = 2.0

__all__ = [
    "seed_everything",
    "TARGET_FPS",
    "GRID_SIZE",
    "TUBELET_T",
    "WINDOW_S",
    "STRIDE_S",
    "DEFAULT_SNR_THRESHOLD",
    "SURVIVAL_PASS_THRESHOLD",
    "TELEPORT_NORM_THRESHOLD",
    "MAX_INTERP_GAP_S",
    "SAVGOL_WINDOW_S",
    "SAVGOL_POLYORDER",
    "BANDPOWER_FMIN_HZ",
    "BANDPOWER_FMAX_HZ",
    "BANDPOWER_MIN_SEG_S",
]
