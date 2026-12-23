"""Phase 0b head-to-head OD-1 tracker smoke test (SPEC 02 Section 1 & 2.1).

Compares candidate OD-1 trackers (default: `sam2_vanilla` vs. `surgsam2`) under
IDENTICAL Frame-0 prompts on 5 JIGSAWS + 5 AIxSuture clips (or 1+1 with `--max-videos 2`).
Gracefully catches/reports unsupported CUDA extensions (e.g. `mamba_ssm` on `sm_75`)
without crashing the comparison. Never locks OD-1 silently.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from src.v8_gate0.extract_surgmotion_global import resolve_devices
from src.v8_gate1a import DEFAULT_SNR_THRESHOLD, SURVIVAL_PASS_THRESHOLD, TARGET_FPS, seed_everything
from src.v8_gate1a.kinematics import (
    aggregate_domain_report,
    compute_dual_domain_verdict,
    evaluate_clip_noise_floor,
)
from src.v8_gate1a.rclone_utils import upload_tar_to_drive
from src.v8_gate1a.run_gate1a_qc import (
    _load_prompts_map,
    _select_clips,
    bundle_gate1a_tar,
    save_primitives_npz,
)
from src.v8_gate1a.trackers import (
    create_tracker,
    generate_shared_frame0_prompts,
    load_first_frame_rgb,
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
    ckpt_map: dict[str, Path] | None = None,
    prompts_json: Path | None = None,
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
    mock_tracker: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 0b head-to-head OD-1 tracker comparison under identical Frame-0 prompts."""
    seed_everything(seed)
    tmp_dir = Path(tmp_dir)
    out_tar = Path(out_tar)
    out_json = Path(out_json)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    tracker_list = list(trackers or ["sam2_vanilla", "surgsam2"])
    clips = _select_clips(jigsaws_dir, aixsuture_dir, n_jigsaws, n_aixsuture, max_videos, seed)
    if dry_run and not clips:
        report = {
            "stage": "smoke_od1",
            "trackers_requested": tracker_list,
            "dry_run": True,
            "od1_locked": False,
            "rclone": upload_tar_to_drive(out_tar, rclone_remote, dry_run=True),
        }
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    if not clips:
        raise RuntimeError("No clips discovered for Phase 0b smoke test.")

    user_prompts_map = _load_prompts_map(prompts_json)
    # Build IDENTICAL Frame-0 prompts once per clip before invoking any candidate tracker.
    shared_prompts: dict[str, dict[str, Any]] = {}
    for clip in clips:
        key = f"{clip.domain}:{clip.clip_id}"
        override = user_prompts_map.get(clip.clip_id) or user_prompts_map.get(key)
        frame0 = load_first_frame_rgb(Path(clip.video_path))
        shared_prompts[key] = generate_shared_frame0_prompts(frame0, override)

    devices = ["cpu"] if mock_tracker and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    device = devices[0]
    ckpt_map = ckpt_map or {}

    t_start = time.monotonic()
    comparisons: dict[str, Any] = {}
    shard_paths: list[Path] = []
    overlays_mem: dict[str, bytes] = {}
    first_valid_verdict: dict[str, Any] | None = None
    first_valid_j: dict[str, Any] | None = None
    first_valid_a: dict[str, Any] | None = None

    for t_name in tracker_list:
        eff_name = "mock" if mock_tracker else t_name
        variant_tag = t_name if mock_tracker else None
        try:
            staged_ckpt = prestage_tracker_weights(eff_name, weights_dir, ckpt_map.get(t_name))
            tracker = create_tracker(
                eff_name,
                device=device,
                ckpt_path=staged_ckpt,
                weights_dir=weights_dir,
                seed=seed,
                variant_tag=variant_tag,
            )
            compat = tracker.check_compatibility(device)
        except Exception as exc:
            compat = {
                "tracker": t_name,
                "device": device,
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

        clip_rows: list[dict[str, Any]] = []
        for clip in clips:
            key = f"{clip.domain}:{clip.clip_id}"
            prim = tracker.track_video(
                Path(clip.video_path),
                fps=fps,
                init_prompts=shared_prompts[key],
                max_frames=max_frames,
            )
            if prim.get("skipped"):
                continue
            shard_name = f"smoke_{clip.domain}_{clip.clip_id}_{t_name}.npz"
            shard_path = tmp_dir / shard_name
            save_primitives_npz(shard_path, prim)
            shard_paths.append(shard_path)

            metrics = evaluate_clip_noise_floor(prim, fps=fps, snr_threshold=DEFAULT_SNR_THRESHOLD)
            metrics["domain"] = clip.domain
            metrics["task"] = clip.task
            metrics["tracker"] = t_name
            metrics["device"] = device
            metrics["shard"] = f"primitives/{shard_name}"
            metrics["init_prompts_source"] = shared_prompts[key]["source"]
            clip_rows.append(metrics)

            for f_idx, jpg_bytes in prim.get("qc_overlays_jpeg", []):
                ov_key = f"smoke_{clip.domain}_{clip.clip_id}_{t_name}_f{f_idx:05d}.jpg"
                overlays_mem[ov_key] = jpg_bytes

            print(
                f"[smoke_od1:{t_name}] {clip.domain}/{clip.clip_id} | frames={metrics['num_frames']} | "
                f"fps={metrics['fps_measured']:.2f} | surv={metrics['survival_pct']:.1f}%",
                flush=True,
            )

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

    elapsed_total = time.monotonic() - t_start
    report: dict[str, Any] = {
        "stage": "smoke_od1",
        "trackers_requested": tracker_list,
        "device_used": device,
        "target_fps": float(fps),
        "elapsed_total_s": round(elapsed_total, 2),
        "num_clips": len(clips),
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
    parser.add_argument("--trackers", nargs="+", default=["sam2_vanilla", "surgsam2"])
    parser.add_argument("--sam2-ckpt", type=Path, default=None)
    parser.add_argument("--surgsam2-ckpt", type=Path, default=None)
    parser.add_argument("--prompts-json", type=Path, default=None)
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
    parser.add_argument("--mock-tracker", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpt_map: dict[str, Path] = {}
    if args.sam2_ckpt is not None:
        ckpt_map["sam2_vanilla"] = args.sam2_ckpt
    if args.surgsam2_ckpt is not None:
        ckpt_map["surgsam2"] = args.surgsam2_ckpt
    run_smoke_od1(
        jigsaws_dir=args.jigsaws_dir,
        aixsuture_dir=args.aixsuture_dir,
        trackers=args.trackers,
        ckpt_map=ckpt_map,
        prompts_json=args.prompts_json,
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
        mock_tracker=args.mock_tracker,
        dry_run=args.dry_run,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
