"""Dual-Domain Gate 1A runner: 15 FPS tracking, primitive caching & noise-floor gate (SPEC 02).

Key guarantees:
- Evaluates 15-18 JIGSAWS trials (all 3 tasks) + 15-20 AIxSuture clips @ 15 FPS.
- Auto-shards clips across GPU T4 x2 (`cuda:0`, `cuda:1`) with `--num-gpus 1` fallback.
- Stages compact `.npz` primitives in `--tmp-dir` (/tmp/gate1a_shards) and bundles them +
  in-memory JPEG QC overlays + `noise_floor_report.json` into ONE `.tar` (< 80 MB, < 500 files).
- Zero raw 15 FPS frames cached, zero `.png`/`.jpg` written to disk, zero SurgMotion inference.
- Optional `--rclone-remote` uploads the `.tar` archive to Google Drive via `rclone`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import tarfile
from tempfile import NamedTemporaryFile
import time
from typing import Any

import numpy as np
import torch

from src.v8_gate0.extract_surgmotion_global import _save_npz_atomic, resolve_devices
from src.v8_gate1a import (
    DEFAULT_SNR_THRESHOLD,
    SURVIVAL_PASS_THRESHOLD,
    TARGET_FPS,
    seed_everything,
)
from src.v8_gate1a.kinematics import (
    aggregate_domain_report,
    compute_dual_domain_verdict,
    evaluate_clip_noise_floor,
)
from src.v8_gate1a.prompters import prestage_prompter_weights
from src.v8_gate1a.rclone_utils import upload_tar_to_drive
from src.v8_gate1a.trackers import (
    TRACKER_REGISTRY,
    create_tracker,
    prestage_tracker_weights,
)

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
JIGSAWS_TASKS = ("Suturing", "Knot_Tying", "Needle_Passing")
PROMPTER_CHOICES = ("grounding_dino", "auto_salience")
MAX_TAR_MEMBERS = 500


@dataclass(frozen=True)
class ClipItem:
    domain: str
    clip_id: str
    video_path: str
    task: str = "default"


def discover_jigsaws_clips(
    jigsaws_dir: Path | None,
    n_clips: int = 15,
    seed: int = 42,
) -> list[ClipItem]:
    """Deterministically sample JIGSAWS capture1 trials stratified across all 3 tasks."""
    if jigsaws_dir is None or n_clips <= 0:
        return []
    root = Path(jigsaws_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"JIGSAWS directory not found: {root}")

    all_vids = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    # Prefer capture1 stereo view (skip capture2 duplicates when capture1 exists).
    cap1 = [p for p in all_vids if "capture1" in p.stem.lower()]
    pool = cap1 if cap1 else all_vids
    if not pool:
        return []

    by_task: dict[str, list[Path]] = {t: [] for t in JIGSAWS_TASKS}
    other: list[Path] = []
    for p in pool:
        parts_low = str(p).lower()
        matched = False
        for t in JIGSAWS_TASKS:
            if t.lower() in parts_low:
                by_task[t].append(p)
                matched = True
                break
        if not matched:
            other.append(p)

    rng = random.Random(seed)
    for lst in by_task.values():
        rng.shuffle(lst)
    rng.shuffle(other)

    buckets = [by_task[t] for t in JIGSAWS_TASKS if by_task[t]]
    if other:
        buckets.append(other)

    selected: list[ClipItem] = []
    round_idx = 0
    while len(selected) < n_clips:
        added_any = False
        for b in buckets:
            if round_idx < len(b) and len(selected) < n_clips:
                vp = b[round_idx]
                task_name = next((t for t in JIGSAWS_TASKS if t.lower() in str(vp).lower()), "unknown")
                selected.append(ClipItem(domain="jigsaws", clip_id=vp.stem, video_path=str(vp), task=task_name))
                added_any = True
        if not added_any:
            break
        round_idx += 1

    selected.sort(key=lambda c: (c.task, c.clip_id))
    return selected


def discover_aixsuture_clips(
    aixsuture_dir: Path | None,
    n_clips: int = 15,
    seed: int = 42,
    priority_ids: list[str] | None = None,
) -> list[ClipItem]:
    """Deterministically sample AIxSuture video clips, honoring optional priority IDs."""
    if aixsuture_dir is None or n_clips <= 0:
        return []
    root = Path(aixsuture_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"AIxSuture directory not found: {root}")

    all_vids = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not all_vids:
        return []

    prio_set = {pid.strip() for pid in (priority_ids or []) if pid.strip()}
    prio_vids = [p for p in all_vids if p.stem in prio_set or p.name in prio_set]
    rest_vids = [p for p in all_vids if p not in prio_vids]
    rng = random.Random(seed)
    rng.shuffle(rest_vids)

    chosen = (prio_vids + rest_vids)[:n_clips]
    items = [ClipItem(domain="aixsuture", clip_id=p.stem, video_path=str(p), task="open_suture") for p in chosen]
    items.sort(key=lambda c: c.clip_id)
    return items


def partition_clips(items: list[ClipItem], num_workers: int) -> list[list[ClipItem]]:
    """Round-robin deterministic clip sharding across GPU workers."""
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    return [items[i::num_workers] for i in range(num_workers)]


def save_primitives_npz(shard_path: Path, primitives: dict[str, Any]) -> Path:
    """Persist compact tracker primitives atomically as `.npz` (no raw frames)."""
    centroids = np.asarray(primitives["centroids"], dtype=np.float32)
    occ_flags = np.asarray(primitives["occlusion_flags"], dtype=bool)
    tip_points = np.asarray(primitives.get("tip_points", centroids), dtype=np.float32)
    flood_flags = np.asarray(primitives.get("flood_flags", np.zeros_like(occ_flags, dtype=bool)), dtype=bool)
    _save_npz_atomic(
        shard_path,
        timestamps_s=np.asarray(primitives["timestamps_s"], dtype=np.float32),
        masks_14x14_packed=np.asarray(primitives["masks_14x14_packed"], dtype=np.uint8),
        masks_14x14_shape=np.asarray(primitives["masks_14x14_shape"], dtype=np.int32),
        window_masks_8x14x14_packed=np.asarray(primitives["window_masks_8x14x14_packed"], dtype=np.uint8),
        window_masks_8x14x14_shape=np.asarray(primitives["window_masks_8x14x14_shape"], dtype=np.int32),
        window_bounds=np.asarray(primitives["window_bounds"], dtype=np.float32),
        centroids=centroids,
        tip_points=tip_points,
        boxes=np.asarray(primitives["boxes"], dtype=np.float32),
        areas=np.asarray(primitives["areas"], dtype=np.float32),
        angles=np.asarray(primitives["angles"], dtype=np.float32),
        confidences=np.asarray(primitives["confidences"], dtype=np.float32),
        occlusion_flags=occ_flags,
        flood_flags=flood_flags,
        duration_s=np.float32(primitives["duration_s"]),
        fps_measured=np.float32(primitives["fps_measured"]),
    )
    return shard_path


def bundle_gate1a_tar(
    shard_paths: list[Path],
    out_tar: Path,
    report: dict[str, Any],
    *,
    report_arcname: str = "noise_floor_report.json",
    qc_overlays_mem: dict[str, bytes] | None = None,
) -> Path:
    """Atomically bundle report JSON, `.npz` shards, and in-memory JPEG overlays into one `.tar`."""
    report_bytes = json.dumps(report, indent=2).encode("utf-8")
    overlays = qc_overlays_mem or {}
    total_members = 1 + len(shard_paths) + len(overlays)
    if total_members >= MAX_TAR_MEMBERS:
        raise RuntimeError(f"Archive would contain {total_members} members (cap < {MAX_TAR_MEMBERS}).")

    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_tar.parent, suffix=".tmp.tar", delete=False) as tf:
        tmp_tar = Path(tf.name)
    try:
        with tarfile.open(tmp_tar, "w") as tar:
            info = tarfile.TarInfo(name=report_arcname)
            info.size = len(report_bytes)
            tar.addfile(info, io.BytesIO(report_bytes))

            for sp in sorted(shard_paths):
                arcname = f"primitives/{sp.name}"
                tar.add(sp, arcname=arcname)

            for arc_key, jpg_bytes in sorted(overlays.items()):
                ov_info = tarfile.TarInfo(name=f"qc_overlays/{arc_key}")
                ov_info.size = len(jpg_bytes)
                tar.addfile(ov_info, io.BytesIO(jpg_bytes))

        os.replace(tmp_tar, out_tar)
    finally:
        tmp_tar.unlink(missing_ok=True)
    return out_tar


def _load_prompts_map(prompts_json: Path | None) -> dict[str, dict[str, Any]]:
    if prompts_json is None:
        return {}
    p = Path(prompts_json)
    if not p.is_file():
        raise FileNotFoundError(f"Prompts JSON not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _worker_run_clips(
    device_str: str,
    clips: list[ClipItem],
    tracker_name: str,
    ckpt_path: Path | None,
    weights_dir: Path,
    tmp_dir: Path,
    fps: float,
    max_frames: int | None,
    prompts_map: dict[str, dict[str, Any]],
    snr_threshold: float,
    seed: int,
    prompter_mode: str = "grounding_dino",
    variant_tag: str | None = None,
    shard_prefix: str = "",
) -> tuple[list[dict[str, Any]], list[str], dict[str, bytes]]:
    seed_everything(seed)
    tracker = create_tracker(
        tracker_name,
        device=device_str,
        ckpt_path=ckpt_path,
        weights_dir=weights_dir,
        prompter_mode=prompter_mode,
        seed=seed,
        variant_tag=variant_tag,
    )
    label_name = variant_tag or tracker.name
    compat = tracker.check_compatibility(device_str)
    if not compat.get("compatible", False):
        return (
            [{"tracker": label_name, "device": device_str, "compatibility": compat, "skipped": True}],
            [],
            {},
        )

    results: list[dict[str, Any]] = []
    shard_strs: list[str] = []
    overlays_mem: dict[str, bytes] = {}
    for clip in clips:
        t0 = time.monotonic()
        init_prompt = prompts_map.get(clip.clip_id) or prompts_map.get(f"{clip.domain}:{clip.clip_id}")
        prim = tracker.track_video(
            Path(clip.video_path),
            fps=fps,
            init_prompts=init_prompt,
            max_frames=max_frames,
            domain=clip.domain,
        )
        if prim.get("skipped"):
            results.append({**prim, "domain": clip.domain, "task": clip.task})
            continue
        shard_name = f"{shard_prefix}{clip.domain}_{clip.clip_id}_{label_name}.npz"
        shard_path = tmp_dir / shard_name
        save_primitives_npz(shard_path, prim)
        shard_strs.append(str(shard_path))

        clip_metrics = evaluate_clip_noise_floor(prim, fps=fps, snr_threshold=snr_threshold)
        clip_metrics["domain"] = clip.domain
        clip_metrics["task"] = clip.task
        clip_metrics["tracker"] = label_name
        clip_metrics["device"] = device_str
        clip_metrics["shard"] = f"primitives/{shard_name}"
        clip_metrics["init_prompts_source"] = prim.get("init_prompts_source", "auto")
        results.append(clip_metrics)

        for f_idx, jpg_bytes in prim.get("qc_overlays_jpeg", []):
            key = f"{shard_prefix}{clip.domain}_{clip.clip_id}_{label_name}_f{f_idx:05d}.jpg"
            overlays_mem[key] = jpg_bytes

        elapsed = time.monotonic() - t0
        r0_cov = clip_metrics["ring_coverage_14x14_tubelets"]["r0"]["mean_active_patch_fraction"]
        print(
            f"[{device_str}] {clip.domain}/{clip.clip_id} ({label_name}) | "
            f"frames={clip_metrics['num_frames']} | fps={clip_metrics['fps_measured']:.2f} | "
            f"surv={clip_metrics['survival_pct']:.1f}% | r0={r0_cov:.3f} | {elapsed:.1f}s",
            flush=True,
        )
    return results, shard_strs, overlays_mem


def _match_requested_clip(video_path: Path, requested_ids_lower: set[str]) -> bool:
    stem = video_path.stem.lower()
    name = video_path.name.lower()
    if stem in requested_ids_lower or name in requested_ids_lower:
        return True
    if stem.endswith("_capture1") and stem[: -len("_capture1")] in requested_ids_lower:
        return True
    return False


def _select_clips(
    jigsaws_dir: Path | None,
    aixsuture_dir: Path | None,
    n_jigsaws: int,
    n_aixsuture: int,
    max_videos: int | None,
    seed: int,
    priority_ids: list[str] | None = None,
    clip_ids: list[str] | None = None,
) -> list[ClipItem]:
    req_set = {cid.strip().lower() for cid in (clip_ids or []) if cid and cid.strip()}
    if req_set:
        matched: list[ClipItem] = []
        if jigsaws_dir is not None:
            j_root = Path(jigsaws_dir)
            if not j_root.is_dir():
                raise FileNotFoundError(f"JIGSAWS directory not found: {j_root}")
            all_j = sorted(p for p in j_root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
            cap1 = [p for p in all_j if "capture1" in p.stem.lower()]
            j_pool = cap1 if cap1 else all_j
            for vp in j_pool:
                if _match_requested_clip(vp, req_set):
                    task_name = next((t for t in JIGSAWS_TASKS if t.lower() in str(vp).lower()), "unknown")
                    matched.append(ClipItem(domain="jigsaws", clip_id=vp.stem, video_path=str(vp), task=task_name))
        if aixsuture_dir is not None:
            a_root = Path(aixsuture_dir)
            if not a_root.is_dir():
                raise FileNotFoundError(f"AIxSuture directory not found: {a_root}")
            all_a = sorted(p for p in a_root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
            for vp in all_a:
                if _match_requested_clip(vp, req_set):
                    matched.append(ClipItem(domain="aixsuture", clip_id=vp.stem, video_path=str(vp), task="open_suture"))
        if max_videos is not None:
            if max_videos < 1:
                raise ValueError("--max-videos must be >= 1")
            matched = matched[:max_videos]
        return matched

    if max_videos is not None:
        if max_videos < 1:
            raise ValueError("--max-videos must be >= 1")
        if jigsaws_dir is not None and aixsuture_dir is not None:
            j_n = max(1, max_videos // 2)
            a_n = max(1, max_videos - j_n)
            n_jigsaws = min(n_jigsaws, j_n)
            n_aixsuture = min(n_aixsuture, a_n)
        elif jigsaws_dir is not None:
            n_jigsaws = min(n_jigsaws, max_videos)
            n_aixsuture = 0
        else:
            n_jigsaws = 0
            n_aixsuture = min(n_aixsuture, max_videos)
    j_clips = discover_jigsaws_clips(jigsaws_dir, n_clips=n_jigsaws, seed=seed)
    a_clips = discover_aixsuture_clips(aixsuture_dir, n_clips=n_aixsuture, seed=seed, priority_ids=priority_ids)
    return j_clips + a_clips


def _queue_worker_loop(
    device_str: str,
    task_queue: Any,
    result_queue: Any,
    stop_event: Any,
    tracker_name: str,
    ckpt_path: Path | None,
    weights_dir: Path,
    tmp_dir: Path,
    fps: float,
    max_frames: int | None,
    prompts_map: dict[str, dict[str, Any]],
    snr_threshold: float,
    seed: int,
    prompter_mode: str = "grounding_dino",
    variant_tag: str | None = None,
    shard_prefix: str = "",
) -> None:
    """Persistent GPU/CPU worker consuming clips from ``task_queue`` until empty or stopped."""
    seed_everything(seed)
    tracker = create_tracker(
        tracker_name,
        device=device_str,
        ckpt_path=ckpt_path,
        weights_dir=weights_dir,
        prompter_mode=prompter_mode,
        seed=seed,
        variant_tag=variant_tag,
    )
    label_name = variant_tag or tracker.name
    compat = tracker.check_compatibility(device_str)
    if not compat.get("compatible", False):
        result_queue.put(
            ("incompatible", {"tracker": label_name, "device": device_str, "compatibility": compat, "skipped": True})
        )
        return

    while not stop_event.is_set():
        try:
            clip = task_queue.get(timeout=1.0)
        except queue.Empty:
            if task_queue.empty():
                break
            continue
        if clip is None:
            break
        if stop_event.is_set():
            break

        t0 = time.monotonic()
        try:
            init_prompt = prompts_map.get(clip.clip_id) or prompts_map.get(f"{clip.domain}:{clip.clip_id}")
            prim = tracker.track_video(
                Path(clip.video_path),
                fps=fps,
                init_prompts=init_prompt,
                max_frames=max_frames,
                domain=clip.domain,
            )
            if prim.get("skipped"):
                result_queue.put(("clip", {**prim, "domain": clip.domain, "task": clip.task}, None, {}))
                continue
            shard_name = f"{shard_prefix}{clip.domain}_{clip.clip_id}_{label_name}.npz"
            shard_path = tmp_dir / shard_name
            save_primitives_npz(shard_path, prim)

            clip_metrics = evaluate_clip_noise_floor(prim, fps=fps, snr_threshold=snr_threshold)
            clip_metrics["domain"] = clip.domain
            clip_metrics["task"] = clip.task
            clip_metrics["tracker"] = label_name
            clip_metrics["device"] = device_str
            clip_metrics["shard"] = f"primitives/{shard_name}"
            clip_metrics["init_prompts_source"] = prim.get("init_prompts_source", "auto")

            ov_mem: dict[str, bytes] = {}
            for f_idx, jpg_bytes in prim.get("qc_overlays_jpeg", []):
                key = f"{shard_prefix}{clip.domain}_{clip.clip_id}_{label_name}_f{f_idx:05d}.jpg"
                ov_mem[key] = jpg_bytes

            elapsed = time.monotonic() - t0
            r0_cov = clip_metrics["ring_coverage_14x14_tubelets"]["r0"]["mean_active_patch_fraction"]
            print(
                f"[{device_str}] {clip.domain}/{clip.clip_id} ({label_name}) | "
                f"frames={clip_metrics['num_frames']} | fps={clip_metrics['fps_measured']:.2f} | "
                f"surv={clip_metrics['survival_pct']:.1f}% | r0={r0_cov:.3f} | {elapsed:.1f}s",
                flush=True,
            )
            result_queue.put(("clip", clip_metrics, str(shard_path), ov_mem))
        except Exception as exc:
            err_rec = {
                "domain": clip.domain,
                "task": clip.task,
                "video_id": clip.clip_id,
                "tracker": label_name,
                "device": device_str,
                "skipped": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"[{device_str}] ERROR on {clip.domain}/{clip.clip_id}: {err_rec['error']}", flush=True)
            result_queue.put(("clip", err_rec, None, {}))
        finally:
            gc.collect()
            if device_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    result_queue.put(("done", device_str))


def _assemble_gate1a_report(
    *,
    clip_rows: list[dict[str, Any]],
    eff_tracker: str,
    eff_prompter: str,
    devices: list[str],
    fps: float,
    elapsed_total: float,
    num_clips_requested: int,
    snr_threshold: float,
    survival_threshold: float,
    max_runtime_hours: float,
    checkpoint_interval_min: float,
    checkpoints_flushed: int,
    stopped_due_to_time_limit: bool,
    is_intermediate: bool = False,
) -> dict[str, Any]:
    valid_j = [r for r in clip_rows if not r.get("skipped") and r.get("domain") == "jigsaws"]
    valid_a = [r for r in clip_rows if not r.get("skipped") and r.get("domain") == "aixsuture"]
    skipped = [r for r in clip_rows if r.get("skipped")]

    j_rep = aggregate_domain_report(
        "jigsaws",
        valid_j,
        snr_threshold=snr_threshold,
        survival_threshold=survival_threshold,
        target_fps=fps,
    ) if valid_j else None
    a_rep = aggregate_domain_report(
        "aixsuture",
        valid_a,
        snr_threshold=snr_threshold,
        survival_threshold=survival_threshold,
        target_fps=fps,
    ) if valid_a else None
    verdict = compute_dual_domain_verdict(j_rep, a_rep)

    return {
        "stage": "gate1a_qc",
        "tracker": eff_tracker,
        "prompter": eff_prompter,
        "devices_used": devices,
        "target_fps": float(fps),
        "elapsed_total_s": round(elapsed_total, 2),
        "num_clips_requested": num_clips_requested,
        "num_clips_completed": len(valid_j) + len(valid_a),
        "is_intermediate_checkpoint": bool(is_intermediate),
        "stopped_due_to_time_limit": bool(stopped_due_to_time_limit),
        "max_runtime_hours": float(max_runtime_hours),
        "checkpoint_interval_min": float(checkpoint_interval_min),
        "checkpoints_flushed": int(checkpoints_flushed),
        "skipped": skipped,
        "jigsaws": j_rep,
        "aixsuture": a_rep,
        "verdict": verdict,
        "od1_locked": False,
        "raw_frames_cached": False,
        "png_files_written": 0,
    }


def _build_and_flush_checkpoint(
    *,
    clip_rows: list[dict[str, Any]],
    shard_strs: list[str],
    overlays_mem: dict[str, bytes],
    out_tar: Path,
    out_json: Path,
    rclone_remote: str | None,
    dry_run: bool,
    is_intermediate: bool,
    delete_local_after_verify: bool,
    report_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], float]:
    """Atomically write report JSON + `.tar` archive and upload to Google Drive via rclone."""
    report = _assemble_gate1a_report(
        clip_rows=clip_rows,
        is_intermediate=is_intermediate,
        **report_kwargs,
    )
    shard_paths = [Path(s) for s in shard_strs]
    bundle_gate1a_tar(shard_paths, out_tar, report, qc_overlays_mem=overlays_mem)
    tar_mb = out_tar.stat().st_size / (1024 * 1024)
    report["archive"] = {
        "path": str(out_tar),
        "size_mb": round(tar_mb, 3),
        "num_npz_shards": len(shard_paths),
        "num_qc_overlays_mem": len(overlays_mem),
    }

    try:
        rclone_res = upload_tar_to_drive(
            out_tar,
            rclone_remote,
            delete_local_after_verify=False if is_intermediate else delete_local_after_verify,
            dry_run=dry_run,
        )
    except Exception as exc:
        if is_intermediate:
            print(f"[checkpoint] WARNING: rclone upload failed (will retry next interval): {exc}", flush=True)
            rclone_res = {"uploaded": False, "error": f"{type(exc).__name__}: {exc}"}
        else:
            raise
    report["rclone"] = rclone_res
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tag = "CHECKPOINT" if is_intermediate else "FINAL"
    print(
        f"[{tag}] completed={report['num_clips_completed']}/{report['num_clips_requested']} | "
        f"archive={out_tar} ({tar_mb:.2f} MB) | rclone_uploaded={rclone_res.get('uploaded', False)}",
        flush=True,
    )
    return report, tar_mb


def run_gate1a_qc(
    *,
    jigsaws_dir: Path | None,
    aixsuture_dir: Path | None,
    tracker_name: str = "sam2_tiny_512",
    prompter: str = "grounding_dino",
    ckpt_path: Path | None = None,
    prompts_json: Path | None = None,
    clip_ids: list[str] | None = None,
    n_jigsaws: int = 15,
    n_aixsuture: int = 15,
    max_videos: int | None = None,
    max_frames: int | None = None,
    fps: float = TARGET_FPS,
    num_gpus: int | None = None,
    tmp_dir: Path = Path("/tmp/gate1a_shards"),
    weights_dir: Path = Path("/tmp/gate1a_weights"),
    out_tar: Path = Path("/kaggle/working/gate1a_dual_qc.tar"),
    out_json: Path = Path("/kaggle/working/noise_floor_report.json"),
    rclone_remote: str | None = None,
    delete_tmp_after_upload: bool = False,
    max_runtime_hours: float = 11.0,
    checkpoint_interval_min: float = 60.0,
    snr_threshold: float = DEFAULT_SNR_THRESHOLD,
    survival_threshold: float = SURVIVAL_PASS_THRESHOLD,
    mock_tracker: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Dual-Domain Gate 1A tracking QC with hourly checkpoints & runtime cap."""
    eff_tracker = "mock" if mock_tracker else tracker_name
    eff_prompter = "auto_salience" if mock_tracker else prompter
    tmp_dir = Path(tmp_dir)
    out_tar = Path(out_tar)
    out_json = Path(out_json)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    clips = _select_clips(
        jigsaws_dir,
        aixsuture_dir,
        n_jigsaws,
        n_aixsuture,
        max_videos,
        seed,
        clip_ids=clip_ids,
    )
    if dry_run and not clips:
        report = {
            "stage": "gate1a_qc",
            "tracker": eff_tracker,
            "prompter": eff_prompter,
            "dry_run": True,
            "od1_locked": False,
            "max_runtime_hours": float(max_runtime_hours),
            "checkpoint_interval_min": float(checkpoint_interval_min),
            "checkpoints_flushed": 0,
            "stopped_due_to_time_limit": False,
            "message": "Dry run requested with no dataset directories mounted.",
            "rclone": upload_tar_to_drive(out_tar, rclone_remote, dry_run=True),
        }
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    if not clips:
        raise RuntimeError("No clips discovered. Provide --jigsaws-dir and/or --aixsuture-dir (and valid --clip-ids).")

    prompts_map = _load_prompts_map(prompts_json)
    devices = ["cpu"] if eff_tracker == "mock" and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    n_workers = min(len(devices), len(clips))
    devices = devices[:n_workers]

    staged_ckpt = prestage_tracker_weights(eff_tracker, weights_dir, ckpt_path)
    prestage_prompter_weights(eff_prompter, weights_dir)
    print(
        f"Gate 1A QC: {len(clips)} clips | tracker={eff_tracker} | prompter={eff_prompter} | "
        f"workers={devices} | fps={fps} | max_h={max_runtime_hours} | ckpt_min={checkpoint_interval_min}",
        flush=True,
    )

    t_start = time.monotonic()
    deadline_s = float(max_runtime_hours) * 3600.0 if max_runtime_hours > 0 else float("inf")
    ckpt_interval_s = float(checkpoint_interval_min) * 60.0 if checkpoint_interval_min > 0 else float("inf")
    last_ckpt_t = t_start
    checkpoints_flushed = 0
    completed_since_ckpt = 0
    stopped_due_to_time_limit = False

    clip_rows: list[dict[str, Any]] = []
    shard_strs: list[str] = []
    overlays_mem: dict[str, bytes] = {}

    def _maybe_flush(now_t: float) -> None:
        nonlocal last_ckpt_t, checkpoints_flushed, completed_since_ckpt
        if completed_since_ckpt <= 0 or (now_t - last_ckpt_t) < ckpt_interval_s:
            return
        checkpoints_flushed += 1
        _build_and_flush_checkpoint(
            clip_rows=clip_rows,
            shard_strs=shard_strs,
            overlays_mem=overlays_mem,
            out_tar=out_tar,
            out_json=out_json,
            rclone_remote=rclone_remote,
            dry_run=dry_run,
            is_intermediate=True,
            delete_local_after_verify=False,
            report_kwargs={
                "eff_tracker": eff_tracker,
                "eff_prompter": eff_prompter,
                "devices": devices,
                "fps": fps,
                "elapsed_total": now_t - t_start,
                "num_clips_requested": len(clips),
                "snr_threshold": snr_threshold,
                "survival_threshold": survival_threshold,
                "max_runtime_hours": max_runtime_hours,
                "checkpoint_interval_min": checkpoint_interval_min,
                "checkpoints_flushed": checkpoints_flushed,
                "stopped_due_to_time_limit": stopped_due_to_time_limit,
            },
        )
        last_ckpt_t = now_t
        completed_since_ckpt = 0

    if n_workers == 1:
        device_str = devices[0]
        seed_everything(seed)
        tracker = create_tracker(
            eff_tracker,
            device=device_str,
            ckpt_path=staged_ckpt,
            weights_dir=weights_dir,
            prompter_mode=eff_prompter,
            seed=seed,
        )
        compat = tracker.check_compatibility(device_str)
        if not compat.get("compatible", False):
            clip_rows.append({"tracker": tracker.name, "device": device_str, "compatibility": compat, "skipped": True})
        else:
            for clip in clips:
                now_t = time.monotonic()
                if (now_t - t_start) >= deadline_s:
                    stopped_due_to_time_limit = True
                    print(
                        f"[time_limit] Reached max_runtime_hours={max_runtime_hours}; stopping cleanly.",
                        flush=True,
                    )
                    break
                t0 = time.monotonic()
                init_prompt = prompts_map.get(clip.clip_id) or prompts_map.get(f"{clip.domain}:{clip.clip_id}")
                prim = tracker.track_video(
                    Path(clip.video_path),
                    fps=fps,
                    init_prompts=init_prompt,
                    max_frames=max_frames,
                    domain=clip.domain,
                )
                if prim.get("skipped"):
                    clip_rows.append({**prim, "domain": clip.domain, "task": clip.task})
                    continue
                shard_name = f"{clip.domain}_{clip.clip_id}_{tracker.name}.npz"
                shard_path = tmp_dir / shard_name
                save_primitives_npz(shard_path, prim)
                shard_strs.append(str(shard_path))

                clip_metrics = evaluate_clip_noise_floor(prim, fps=fps, snr_threshold=snr_threshold)
                clip_metrics["domain"] = clip.domain
                clip_metrics["task"] = clip.task
                clip_metrics["tracker"] = tracker.name
                clip_metrics["device"] = device_str
                clip_metrics["shard"] = f"primitives/{shard_name}"
                clip_metrics["init_prompts_source"] = prim.get("init_prompts_source", "auto")
                clip_rows.append(clip_metrics)
                for f_idx, jpg_bytes in prim.get("qc_overlays_jpeg", []):
                    key = f"{clip.domain}_{clip.clip_id}_{tracker.name}_f{f_idx:05d}.jpg"
                    overlays_mem[key] = jpg_bytes
                completed_since_ckpt += 1
                elapsed = time.monotonic() - t0
                r0_cov = clip_metrics["ring_coverage_14x14_tubelets"]["r0"]["mean_active_patch_fraction"]
                print(
                    f"[{device_str}] {clip.domain}/{clip.clip_id} ({tracker.name}) | "
                    f"frames={clip_metrics['num_frames']} | fps={clip_metrics['fps_measured']:.2f} | "
                    f"surv={clip_metrics['survival_pct']:.1f}% | r0={r0_cov:.3f} | {elapsed:.1f}s",
                    flush=True,
                )
                _maybe_flush(time.monotonic())
    else:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        stop_event = ctx.Event()
        for clip in clips:
            task_q.put(clip)
        for _ in range(n_workers):
            task_q.put(None)

        procs = [
            ctx.Process(
                target=_queue_worker_loop,
                args=(
                    dev,
                    task_q,
                    result_q,
                    stop_event,
                    eff_tracker,
                    staged_ckpt,
                    weights_dir,
                    tmp_dir,
                    fps,
                    max_frames,
                    prompts_map,
                    snr_threshold,
                    seed + i,
                    eff_prompter,
                ),
            )
            for i, dev in enumerate(devices)
        ]
        for p in procs:
            p.start()

        workers_done = 0
        try:
            while workers_done < n_workers:
                now_t = time.monotonic()
                if not stopped_due_to_time_limit and (now_t - t_start) >= deadline_s:
                    stopped_due_to_time_limit = True
                    stop_event.set()
                    print(
                        f"[time_limit] Reached max_runtime_hours={max_runtime_hours}; "
                        f"signaling workers to stop after current clip.",
                        flush=True,
                    )
                try:
                    msg = result_q.get(timeout=5.0)
                except queue.Empty:
                    _maybe_flush(time.monotonic())
                    if all(not p.is_alive() for p in procs):
                        break
                    continue

                kind = msg[0]
                if kind == "incompatible":
                    clip_rows.append(msg[1])
                    workers_done += 1
                elif kind == "done":
                    workers_done += 1
                elif kind == "clip":
                    _, c_row, c_shard, c_ovs = msg
                    clip_rows.append(c_row)
                    if c_shard is not None:
                        shard_strs.append(c_shard)
                        completed_since_ckpt += 1
                    if c_ovs:
                        overlays_mem.update(c_ovs)
                _maybe_flush(time.monotonic())
        finally:
            stop_event.set()
            for p in procs:
                p.join(timeout=30.0)

    elapsed_total = time.monotonic() - t_start
    report, tar_mb = _build_and_flush_checkpoint(
        clip_rows=clip_rows,
        shard_strs=shard_strs,
        overlays_mem=overlays_mem,
        out_tar=out_tar,
        out_json=out_json,
        rclone_remote=rclone_remote,
        dry_run=dry_run,
        is_intermediate=False,
        delete_local_after_verify=delete_tmp_after_upload,
        report_kwargs={
            "eff_tracker": eff_tracker,
            "eff_prompter": eff_prompter,
            "devices": devices,
            "fps": fps,
            "elapsed_total": elapsed_total,
            "num_clips_requested": len(clips),
            "snr_threshold": snr_threshold,
            "survival_threshold": survival_threshold,
            "max_runtime_hours": max_runtime_hours,
            "checkpoint_interval_min": checkpoint_interval_min,
            "checkpoints_flushed": checkpoints_flushed,
            "stopped_due_to_time_limit": stopped_due_to_time_limit,
        },
    )
    print(
        f"Gate 1A verdict={report['verdict']['gate1a_verdict']} | "
        f"archive={out_tar} ({tar_mb:.2f} MB) | report={out_json} | "
        f"stopped_due_to_time_limit={stopped_due_to_time_limit}",
        flush=True,
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual-Domain Gate 1A tracking QC & noise-floor gate.")
    parser.add_argument("--jigsaws-dir", type=Path, default=None)
    parser.add_argument("--aixsuture-dir", type=Path, default=None)
    parser.add_argument("--tracker", choices=sorted(TRACKER_REGISTRY), default="sam2_tiny_512")
    parser.add_argument("--prompter", choices=PROMPTER_CHOICES, default="grounding_dino")
    parser.add_argument("--ckpt-path", type=Path, default=None)
    parser.add_argument("--prompts-json", type=Path, default=None)
    parser.add_argument("--clip-ids", nargs="*", default=None)
    parser.add_argument("--n-jigsaws", type=int, default=15)
    parser.add_argument("--n-aixsuture", type=int, default=15)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=TARGET_FPS)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/gate1a_shards"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/tmp/gate1a_weights"))
    parser.add_argument("--out-tar", type=Path, default=Path("/kaggle/working/gate1a_dual_qc.tar"))
    parser.add_argument("--out-json", type=Path, default=Path("/kaggle/working/noise_floor_report.json"))
    parser.add_argument("--rclone-remote", default=None, help="Optional e.g. gdrive:ssa_cache/gate1a")
    parser.add_argument("--delete-tmp-after-upload", action="store_true")
    parser.add_argument("--max-runtime-hours", type=float, default=11.0)
    parser.add_argument("--checkpoint-interval-min", type=float, default=60.0)
    parser.add_argument("--mock-tracker", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_gate1a_qc(
        jigsaws_dir=args.jigsaws_dir,
        aixsuture_dir=args.aixsuture_dir,
        tracker_name=args.tracker,
        prompter=args.prompter,
        ckpt_path=args.ckpt_path,
        prompts_json=args.prompts_json,
        clip_ids=args.clip_ids,
        n_jigsaws=args.n_jigsaws,
        n_aixsuture=args.n_aixsuture,
        max_videos=args.max_videos,
        max_frames=args.max_frames,
        fps=args.fps,
        num_gpus=args.num_gpus,
        tmp_dir=args.tmp_dir,
        weights_dir=args.weights_dir,
        out_tar=args.out_tar,
        out_json=args.out_json,
        rclone_remote=args.rclone_remote,
        delete_tmp_after_upload=args.delete_tmp_after_upload,
        max_runtime_hours=args.max_runtime_hours,
        checkpoint_interval_min=args.checkpoint_interval_min,
        mock_tracker=args.mock_tracker,
        dry_run=args.dry_run,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
