"""Phase 0b head-to-head OD-1 tracker smoke test (SPEC 02 Section 1 & 2.1).

Compares candidate OD-1 trackers (default: `sam2_vanilla` vs. `sam2_tiny_512`) under
IDENTICAL GroundingDINO + metal/blue-point prompts across 2 GPUs (`cuda:0`, `cuda:1` when
available). Gracefully catches/reports unsupported CUDA extensions (e.g. `mamba_ssm` on
`sm_75`) without crashing the comparison. Never locks OD-1 silently.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import torch

from src.v8_gate0.extract_surgmotion_global import resolve_devices
from src.v8_gate1a import DEFAULT_SNR_THRESHOLD, SURVIVAL_PASS_THRESHOLD, TARGET_FPS, seed_everything
from src.v8_gate1a.kinematics import (
    aggregate_domain_report,
    compute_dual_domain_verdict,
)
from src.v8_gate1a.prompters import (
    GroundingDINOToolPrompter,
    build_video_init_prompts,
    prestage_prompter_weights,
)
from src.v8_gate1a.rclone_utils import upload_tar_to_drive
from src.v8_gate1a.run_gate1a_qc import (
    PROMPTER_CHOICES,
    _load_prompts_map,
    _select_clips,
    _worker_run_clips,
    bundle_gate1a_tar,
    partition_clips,
)
from src.v8_gate1a.trackers import (
    SAM2_DEFAULT_CHUNK_FRAMES,
    create_tracker,
    iter_video_chunks_15fps,
    prestage_tracker_weights,
)


def _domain_shift_delta(j_rep: dict[str, Any] | None, a_rep: dict[str, Any] | None) -> dict[str, float | None]:
    if not j_rep or not a_rep:
        return {"survival_pct_delta_a_minus_j": None, "fps_delta_a_minus_j": None, "sm_vel_snr_delta_a_minus_j": None}
    j_snr = (j_rep.get("snr_smoothed_median") or {}).get("velocity")
    a_snr = (a_rep.get("snr_smoothed_median") or {}).get("velocity")
    return {
        "survival_pct_delta_a_minus_j": round(float(a_rep["survival_pct"]) - float(j_rep["survival_pct"]), 2),
        "fps_delta_a_minus_j": round(float(a_rep["mean_t4_fps"]) - float(j_rep["mean_t4_fps"]), 3),
        "sm_vel_snr_delta_a_minus_j": round(float(a_snr) - float(j_snr), 4) if (j_snr is not None and a_snr is not None) else None,
    }


def run_smoke_od1(
    *,
    jigsaws_dir: Path | None,
    aixsuture_dir: Path | None,
    trackers: list[str] | None = None,
    prompter: str = "grounding_dino",
    ckpt_map: dict[str, Path] | None = None,
    prompts_json: Path | None = None,
    clip_ids: list[str] | None = None,
    n_jigsaws: int = 5,
    n_aixsuture: int = 5,
    max_videos: int | None = None,
    max_frames: int | None = None,
    fps: float = TARGET_FPS,
    num_gpus: int | None = None,
    tmp_dir: Path = Path("/tmp/gate1a_smoke_shards"),
    weights_dir: Path = Path("/tmp/gate1a_weights"),
    out_tar: Path = Path("/kaggle/working/gate1a_dual_qc.tar"),
    out_json: Path = Path("/kaggle/working/noise_floor_report.json"),
    rclone_remote: str | None = None,
    delete_tmp_after_upload: bool = False,
    max_runtime_hours: float = 11.0,
    checkpoint_interval_min: float = 60.0,
    mock_tracker: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 0b head-to-head OD-1 tracker comparison under identical prompts."""
    seed_everything(seed)
    tmp_dir = Path(tmp_dir)
    out_tar = Path(out_tar)
    out_json = Path(out_json)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    tracker_list = list(trackers or ["sam2_vanilla", "sam2_tiny_512"])
    eff_prompter = "auto_salience" if mock_tracker else prompter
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
            "stage": "smoke_od1",
            "trackers_requested": tracker_list,
            "prompter": eff_prompter,
            "dry_run": True,
            "od1_locked": False,
            "rclone": upload_tar_to_drive(out_tar, rclone_remote, dry_run=True),
        }
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    if not clips:
        raise RuntimeError("No clips discovered for Phase 0b smoke test.")

    devices = ["cpu"] if mock_tracker and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    primary_device = devices[0]
    n_workers = min(len(devices), len(clips))
    worker_devices = devices[:n_workers]
    shards = partition_clips(clips, n_workers)

    prestage_prompter_weights(eff_prompter, weights_dir)
    dino_prompter = (
        GroundingDINOToolPrompter(device=primary_device, weights_dir=weights_dir)
        if eff_prompter == "grounding_dino"
        else None
    )

    user_prompts_map = _load_prompts_map(prompts_json)
    # Build IDENTICAL initial prompts once per clip before invoking any candidate tracker.
    onset_cap = min(int(max_frames), SAM2_DEFAULT_CHUNK_FRAMES) if max_frames is not None else SAM2_DEFAULT_CHUNK_FRAMES
    shared_prompts: dict[str, dict[str, Any]] = {}
    for clip in clips:
        key = f"{clip.domain}:{clip.clip_id}"
        override = user_prompts_map.get(clip.clip_id) or user_prompts_map.get(key)
        for _, c_ts, c_frames, _ in iter_video_chunks_15fps(
            Path(clip.video_path),
            target_fps=fps,
            max_frames=max(1, onset_cap),
            chunk_size=max(1, onset_cap),
        ):
            shared_prompts[key] = build_video_init_prompts(
                c_frames,
                c_ts,
                prompter_mode=eff_prompter,
                domain=clip.domain,
                user_prompts=override,
                dino_prompter=dino_prompter,
            )
            break
    if dino_prompter is not None:
        del dino_prompter
        if primary_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    ckpt_map = ckpt_map or {}
    t_start = time.monotonic()
    deadline_s = float(max_runtime_hours) * 3600.0 if max_runtime_hours > 0 else float("inf")
    stopped_due_to_time_limit = False
    checkpoints_flushed = 0
    comparisons: dict[str, Any] = {}
    shard_paths: list[Path] = []
    overlays_mem: dict[str, bytes] = {}
    first_valid_verdict: dict[str, Any] | None = None
    first_valid_j: dict[str, Any] | None = None
    first_valid_a: dict[str, Any] | None = None

    for t_name in tracker_list:
        if (time.monotonic() - t_start) >= deadline_s:
            stopped_due_to_time_limit = True
            print(f"[smoke_od1] Reached max_runtime_hours={max_runtime_hours}; stopping before {t_name}.", flush=True)
            break
        eff_name = "mock" if mock_tracker else t_name
        variant_tag = t_name if mock_tracker else None
        try:
            staged_ckpt = prestage_tracker_weights(eff_name, weights_dir, ckpt_map.get(t_name))
            probe = create_tracker(
                eff_name,
                device=primary_device,
                ckpt_path=staged_ckpt,
                weights_dir=weights_dir,
                prompter_mode=eff_prompter,
                seed=seed,
                variant_tag=variant_tag,
            )
            compat = probe.check_compatibility(primary_device)
            del probe
        except Exception as exc:
            compat = {
                "tracker": t_name,
                "device": primary_device,
                "compatible": False,
                "status": "init_error",
                "reason": f"{type(exc).__name__}: {exc}",
            }
            comparisons[t_name] = {"tracker": t_name, "compatibility": compat, "skipped": True}
            print(f"[smoke_od1] Skipping {t_name}: {compat['status']} ({compat['reason']})", flush=True)
            continue

        if not compat.get("compatible", False):
            comparisons[t_name] = {"tracker": t_name, "compatibility": compat, "skipped": True}
            print(f"[smoke_od1] Skipping {t_name}: {compat['status']} ({compat.get('reason', '')})", flush=True)
            continue

        print(
            f"[smoke_od1] Running {t_name} across {len(clips)} clips on workers={worker_devices} "
            f"(prompter={eff_prompter})",
            flush=True,
        )
        if n_workers == 1:
            raw_rows, t_shards, t_overlays = _worker_run_clips(
                worker_devices[0],
                shards[0],
                eff_name,
                staged_ckpt,
                weights_dir,
                tmp_dir,
                fps,
                max_frames,
                shared_prompts,
                DEFAULT_SNR_THRESHOLD,
                seed,
                eff_prompter,
                variant_tag,
                "smoke_",
            )
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                args = [
                    (
                        dev,
                        shard,
                        eff_name,
                        staged_ckpt,
                        weights_dir,
                        tmp_dir,
                        fps,
                        max_frames,
                        shared_prompts,
                        DEFAULT_SNR_THRESHOLD,
                        seed + i,
                        eff_prompter,
                        variant_tag,
                        "smoke_",
                    )
                    for i, (dev, shard) in enumerate(zip(worker_devices, shards))
                ]
                nested = pool.starmap(_worker_run_clips, args)
            raw_rows = [r for part in nested for r in part[0]]
            t_shards = [s for part in nested for s in part[1]]
            t_overlays = {}
            for part in nested:
                t_overlays.update(part[2])

        clip_rows = [r for r in raw_rows if not r.get("skipped")]
        shard_paths.extend(Path(s) for s in t_shards)
        overlays_mem.update(t_overlays)

        j_rows = [r for r in clip_rows if r["domain"] == "jigsaws"]
        a_rows = [r for r in clip_rows if r["domain"] == "aixsuture"]
        j_rep = aggregate_domain_report(
            "jigsaws",
            j_rows,
            snr_threshold=DEFAULT_SNR_THRESHOLD,
            survival_threshold=SURVIVAL_PASS_THRESHOLD,
            target_fps=fps,
        ) if j_rows else None
        a_rep = aggregate_domain_report(
            "aixsuture",
            a_rows,
            snr_threshold=DEFAULT_SNR_THRESHOLD,
            survival_threshold=SURVIVAL_PASS_THRESHOLD,
            target_fps=fps,
        ) if a_rows else None
        verdict = compute_dual_domain_verdict(j_rep, a_rep)
        comparisons[t_name] = {
            "tracker": t_name,
            "compatibility": compat,
            "skipped": False,
            "jigsaws": j_rep,
            "aixsuture": a_rep,
            "domain_shift_delta": _domain_shift_delta(j_rep, a_rep),
            "verdict": verdict,
        }
        if first_valid_verdict is None:
            first_valid_verdict = verdict
            first_valid_j = j_rep
            first_valid_a = a_rep

        if shard_paths and checkpoint_interval_min > 0:
            checkpoints_flushed += 1
            ckpt_rep: dict[str, Any] = {
                "stage": "smoke_od1",
                "trackers_requested": tracker_list,
                "prompter": eff_prompter,
                "device_used": primary_device,
                "devices_used": worker_devices,
                "target_fps": float(fps),
                "elapsed_total_s": round(time.monotonic() - t_start, 2),
                "num_clips": len(clips),
                "is_intermediate_checkpoint": True,
                "checkpoints_flushed": checkpoints_flushed,
                "stopped_due_to_time_limit": stopped_due_to_time_limit,
                "comparisons": comparisons,
                "jigsaws": first_valid_j,
                "aixsuture": first_valid_a,
                "verdict": first_valid_verdict,
                "od1_locked": False,
            }
            bundle_gate1a_tar(shard_paths, out_tar, ckpt_rep, qc_overlays_mem=overlays_mem)
            try:
                upload_tar_to_drive(out_tar, rclone_remote, delete_local_after_verify=False, dry_run=dry_run)
            except Exception as exc:
                print(f"[smoke_od1] WARNING: checkpoint rclone upload failed: {exc}", flush=True)

    elapsed_total = time.monotonic() - t_start
    report: dict[str, Any] = {
        "stage": "smoke_od1",
        "trackers_requested": tracker_list,
        "prompter": eff_prompter,
        "device_used": primary_device,
        "devices_used": worker_devices,
        "target_fps": float(fps),
        "elapsed_total_s": round(elapsed_total, 2),
        "num_clips": len(clips),
        "is_intermediate_checkpoint": False,
        "stopped_due_to_time_limit": stopped_due_to_time_limit,
        "max_runtime_hours": float(max_runtime_hours),
        "checkpoint_interval_min": float(checkpoint_interval_min),
        "checkpoints_flushed": checkpoints_flushed,
        "identical_frame0_prompts": shared_prompts,
        "comparisons": comparisons,
        # Top-level summary fields match noise_floor_report.json contract for downstream inspection.
        "jigsaws": first_valid_j,
        "aixsuture": first_valid_a,
        "verdict": first_valid_verdict or {
            "gate1a_verdict": "FAIL",
            "note": "No compatible OD-1 tracker completed the smoke test.",
            "od1_locked": False,
        },
        "od1_locked": False,
        "raw_frames_cached": False,
        "png_files_written": 0,
    }

    if shard_paths:
        bundle_gate1a_tar(shard_paths, out_tar, report, qc_overlays_mem=overlays_mem)
        tar_mb = out_tar.stat().st_size / (1024 * 1024)
        report["archive"] = {
            "path": str(out_tar),
            "size_mb": round(tar_mb, 3),
            "num_npz_shards": len(shard_paths),
            "num_qc_overlays_mem": len(overlays_mem),
        }
        report["rclone"] = upload_tar_to_drive(
            out_tar,
            rclone_remote,
            delete_local_after_verify=delete_tmp_after_upload,
            dry_run=dry_run,
        )
    else:
        report["archive"] = None
        report["rclone"] = {"uploaded": False, "skipped": True, "reason": "no_shards_produced"}

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[smoke_od1] Saved report={out_json} (elapsed={elapsed_total:.1f}s)", flush=True)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0b OD-1 head-to-head tracker smoke test.")
    parser.add_argument("--jigsaws-dir", type=Path, default=None)
    parser.add_argument("--aixsuture-dir", type=Path, default=None)
    parser.add_argument("--trackers", nargs="+", default=["sam2_vanilla", "sam2_tiny_512"])
    parser.add_argument("--prompter", choices=PROMPTER_CHOICES, default="grounding_dino")
    parser.add_argument("--sam2-ckpt", type=Path, default=None)
    parser.add_argument("--sam2-tiny-ckpt", type=Path, default=None)
    parser.add_argument("--surgsam2-ckpt", type=Path, default=None)
    parser.add_argument("--prompts-json", type=Path, default=None)
    parser.add_argument("--clip-ids", nargs="*", default=None)
    parser.add_argument("--n-jigsaws", type=int, default=5)
    parser.add_argument("--n-aixsuture", type=int, default=5)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=TARGET_FPS)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/gate1a_smoke_shards"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/tmp/gate1a_weights"))
    parser.add_argument("--out-tar", type=Path, default=Path("/kaggle/working/gate1a_dual_qc.tar"))
    parser.add_argument("--out-json", type=Path, default=Path("/kaggle/working/noise_floor_report.json"))
    parser.add_argument("--rclone-remote", default=None)
    parser.add_argument("--delete-tmp-after-upload", action="store_true")
    parser.add_argument("--max-runtime-hours", type=float, default=11.0)
    parser.add_argument("--checkpoint-interval-min", type=float, default=60.0)
    parser.add_argument("--mock-tracker", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpt_map: dict[str, Path] = {}
    if args.sam2_ckpt is not None:
        ckpt_map["sam2_vanilla"] = args.sam2_ckpt
    if args.sam2_tiny_ckpt is not None:
        ckpt_map["sam2_tiny_512"] = args.sam2_tiny_ckpt
    if args.surgsam2_ckpt is not None:
        ckpt_map["surgsam2"] = args.surgsam2_ckpt
    run_smoke_od1(
        jigsaws_dir=args.jigsaws_dir,
        aixsuture_dir=args.aixsuture_dir,
        trackers=args.trackers,
        prompter=args.prompter,
        ckpt_map=ckpt_map,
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
