"""JIGSAWS metadata, video discovery, and 76D dVRK telemetry loader for Gate 1B.

Official JIGSAWS layout assumptions:
- Tasks: Suturing (39), Knot_Tying (36), Needle_Passing (28) -> 103 capture1 trials.
- `meta_file_<Task>.txt`: whitespace/tab-delimited rows with trial ID, skill level,
  GRS total, and 6 OSATS GRS subscores (`respect_tissue`, `suture_needle`,
  `time_motion`, `flow_operation`, `overall_perf`, `final_quality`).
- 76D kinematics `.txt` (30 Hz):
    PSM1 (left slave):  Cartesian XYZ cols 38:41, linear velocity XYZ cols 50:53
    PSM2 (right slave): Cartesian XYZ cols 57:60, linear velocity XYZ cols 69:72
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Any

import numpy as np

from src.v8_gate1b import DVRK_FPS, JIGSAWS_GRS_COLS, JIGSAWS_TASKS

VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov"}
_SURGEON_RE = re.compile(r"_([A-Za-z])\d+")


@dataclass(frozen=True)
class JigsawsTrial:
    trial_id: str
    task: str
    surgeon_id: str
    video_path: Path
    kinematics_path: Path | None
    grs_subscores: np.ndarray  # [6] float32
    grs_total_6: float
    grs_total_5: float
    skill_level: str = "U"

    @property
    def targets(self) -> np.ndarray:
        """Return 8-element target vector matching ``JIGSAWS_ALL_TARGETS``."""
        return np.array(
            [*self.grs_subscores.tolist(), self.grs_total_6, self.grs_total_5],
            dtype=np.float32,
        )


def _extract_surgeon_id(trial_id: str) -> str:
    m = _SURGEON_RE.search(trial_id)
    if m:
        return m.group(1).upper()
    return "UNK"


def _infer_task_from_path(path: Path) -> str:
    low = str(path).lower()
    for t in JIGSAWS_TASKS:
        if t.lower() in low:
            return t
    return "unknown"


def _canonical_trial_id(stem: str) -> str:
    s = stem
    for suffix in ("_capture1", "_capture2"):
        if s.lower().endswith(suffix):
            return s[: -len(suffix)]
    return s


def parse_jigsaws_meta_file(meta_path: Path, task: str) -> dict[str, dict[str, Any]]:
    """Parse a JIGSAWS ``meta_file_<Task>.txt`` into a dict keyed by ``trial_id``."""
    out: dict[str, dict[str, Any]] = {}
    for raw_line in Path(meta_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        trial_id = parts[0]
        skill = parts[1] if len(parts) >= 9 else "U"
        # Trailing 6 numeric tokens are the 6 OSATS GRS subscores in official JIGSAWS meta files.
        try:
            subscores = [float(tok) for tok in parts[-6:]]
        except ValueError:
            continue
        sub_arr = np.array(subscores, dtype=np.float32)
        total_6 = float(sub_arr.sum())
        total_5 = float(sub_arr[:5].sum())
        out[trial_id] = {
            "trial_id": trial_id,
            "task": task,
            "surgeon_id": _extract_surgeon_id(trial_id),
            "skill_level": skill,
            "grs_subscores": sub_arr,
            "grs_total_6": total_6,
            "grs_total_5": total_5,
        }
    return out


def _index_meta_files(jigsaws_dir: Path) -> dict[str, dict[str, Any]]:
    meta_map: dict[str, dict[str, Any]] = {}
    for mp in sorted(jigsaws_dir.rglob("meta_file*.txt")):
        if not mp.is_file():
            continue
        task = _infer_task_from_path(mp)
        parsed = parse_jigsaws_meta_file(mp, task)
        for tid, rec in parsed.items():
            meta_map[tid] = rec
    return meta_map


def _index_kinematics_files(jigsaws_dir: Path) -> dict[str, Path]:
    kin_map: dict[str, Path] = {}
    for kp in sorted(jigsaws_dir.rglob("*.txt")):
        if not kp.is_file():
            continue
        name_low = kp.name.lower()
        if "meta_file" in name_low or "readme" in name_low:
            continue
        path_low = str(kp).lower()
        if "kinematics" in path_low or "allgestures" in path_low:
            kin_map[kp.stem] = kp
    return kin_map


def discover_jigsaws_trials(
    jigsaws_dir: Path,
    *,
    max_videos: int | None = None,
    seed: int = 42,
) -> list[JigsawsTrial]:
    """Discover all JIGSAWS ``capture1`` trials paired with GRS labels & 76D dVRK paths."""
    root = Path(jigsaws_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"JIGSAWS directory not found: {root}")

    meta_map = _index_meta_files(root)
    kin_map = _index_kinematics_files(root)

    all_vids = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    cap1 = [p for p in all_vids if "capture1" in p.stem.lower()]
    pool = cap1 if cap1 else all_vids

    trials: list[JigsawsTrial] = []
    seen_ids: set[str] = set()
    for vp in pool:
        tid = _canonical_trial_id(vp.stem)
        if tid in seen_ids:
            continue
        meta = meta_map.get(tid)
        if meta is None:
            # Skip unlabeled stray videos if meta files exist; otherwise keep with NaN targets.
            if meta_map:
                continue
            sub_arr = np.full((len(JIGSAWS_GRS_COLS),), np.nan, dtype=np.float32)
            task = _infer_task_from_path(vp)
            surgeon_id = _extract_surgeon_id(tid)
            skill = "U"
            tot6 = float("nan")
            tot5 = float("nan")
        else:
            sub_arr = meta["grs_subscores"]
            task = meta["task"] if meta["task"] != "unknown" else _infer_task_from_path(vp)
            surgeon_id = meta["surgeon_id"]
            skill = meta["skill_level"]
            tot6 = float(meta["grs_total_6"])
            tot5 = float(meta["grs_total_5"])

        seen_ids.add(tid)
        trials.append(
            JigsawsTrial(
                trial_id=tid,
                task=task,
                surgeon_id=surgeon_id,
                video_path=vp,
                kinematics_path=kin_map.get(tid),
                grs_subscores=sub_arr,
                grs_total_6=tot6,
                grs_total_5=tot5,
                skill_level=skill,
            )
        )

    trials.sort(key=lambda t: (t.task, t.surgeon_id, t.trial_id))

    if max_videos is not None:
        if max_videos < 1:
            raise ValueError(f"max_videos must be >= 1, got {max_videos}")
        # Prefer stratified picks across tasks/surgeons for clean smoke tests.
        rng = random.Random(seed)
        by_task: dict[str, list[JigsawsTrial]] = {}
        for tr in trials:
            by_task.setdefault(tr.task, []).append(tr)
        for lst in by_task.values():
            rng.shuffle(lst)
        buckets = [by_task[k] for k in sorted(by_task.keys())]
        picked: list[JigsawsTrial] = []
        idx = 0
        while len(picked) < max_videos:
            added = False
            for b in buckets:
                if idx < len(b) and len(picked) < max_videos:
                    picked.append(b[idx])
                    added = True
            if not added:
                break
            idx += 1
        picked.sort(key=lambda t: (t.task, t.surgeon_id, t.trial_id))
        return picked

    return trials


def load_dvrk_kinematics_76d(kin_path: Path, fps: float = DVRK_FPS) -> dict[str, np.ndarray]:
    """Load official JIGSAWS 76D dVRK slave-arm Cartesian positions & velocities at 30 Hz."""
    kp = Path(kin_path)
    if not kp.is_file():
        raise FileNotFoundError(f"dVRK kinematics file not found: {kp}")
    data = np.loadtxt(str(kp), dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 72:
        raise ValueError(f"Expected >= 72 columns (76D JIGSAWS dVRK) in {kp}, got shape {data.shape}")

    psm1_pos = data[:, 38:41]
    psm1_vel = data[:, 50:53]
    psm2_pos = data[:, 57:60]
    psm2_vel = data[:, 69:72]
    bimanual_dist_3d = np.linalg.norm(psm1_pos - psm2_pos, axis=1)
    timestamps_s = np.arange(data.shape[0], dtype=np.float64) / float(fps)
    return {
        "timestamps_s": timestamps_s,
        "psm1_pos": psm1_pos,
        "psm2_pos": psm2_pos,
        "psm1_vel": psm1_vel,
        "psm2_vel": psm2_vel,
        "bimanual_dist_3d": bimanual_dist_3d,
        "num_cols": np.array([data.shape[1]], dtype=np.int32),
    }


__all__ = [
    "JigsawsTrial",
    "parse_jigsaws_meta_file",
    "discover_jigsaws_trials",
    "load_dvrk_kinematics_76d",
]
