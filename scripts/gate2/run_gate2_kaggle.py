"""Thin Kaggle T4 CLI orchestrator for Gate 2 (full 314-video AIxSuture pipeline).

Stages:
- `track`: 5 FPS OD-1 tracking (`sam2_tiny_512` + `GroundingDINO-tiny`) -> `aixsuture_314_primitives_5fps.tar`
- `pass2`: Frozen `SurgMotion-vitl` on-the-fly pooling (`z_glob/r0/r1/r2`, 2% mask fallback) -> `aixsuture_314_pass2_embeddings.tar`
- `eval`: Participant-disjoint 4-fold nested CV -> `gate2_aixsuture_results.json`
- `pass2_eval`: Run `pass2` + `eval` (resuming primitives from `/kaggle/input` or Google Drive)
- `all`: Run `track` -> `pass2` -> `eval` under a shared 11 h timeout with hourly Drive commits.

FATAL credential lock:
- Preflight aborts immediately at t=0s if `RCLONE_CONF` is off/missing (or `HF_TOKEN` when Pass-2 runs).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from src.v8_gate0.audit_aixsuture import run_audit
from src.v8_gate1a.rclone_utils import upload_tar_to_drive
from src.v8_gate2 import (
    DEFAULT_CHECKPOINT_INTERVAL_MIN,
    DEFAULT_MAX_RUNTIME_HOURS,
    DEFAULT_MIN_MASK_COVERAGE,
    DEFAULT_RCLONE_REMOTE,
    DEFAULT_TRACK_FPS,
)
from src.v8_gate2.aixsuture_pass2 import (
    discover_aixsuture_excel,
    hydrate_stage_shards,
    load_aixsuture_videos,
    preflight_rclone_and_hf,
    primitives_tar_name,
    run_aixsuture_pass2_pooling,
    run_aixsuture_tracking,
)
from src.v8_gate2.train_gate2_aixsuture import run_gate2_aixsuture_eval


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thin Gate 2 Kaggle runner (AIxSuture 314 videos).")
    parser.add_argument("--stage", choices=("track", "pass2", "eval", "pass2_eval", "all"), default="all")
    parser.add_argument("--aixsuture-dir", type=Path, required=True)
    parser.add_argument("--excel-path", type=str, default="auto")
    parser.add_argument("--fps", type=float, default=DEFAULT_TRACK_FPS)
    parser.add_argument("--min-mask-coverage", type=float, default=DEFAULT_MIN_MASK_COVERAGE)
    parser.add_argument("--tracker", default="sam2_tiny_512")
    parser.add_argument("--prompter", default="grounding_dino")
    parser.add_argument("--tracker-ckpt", type=Path, default=None)
    parser.add_argument("--surgmotion-ckpt", type=Path, default=None)
    parser.add_argument("--prim-tar", type=str, default="auto")
    parser.add_argument("--pass2-tar", type=str, default="auto")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/gate2"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/tmp/gate2_weights"))
    parser.add_argument("--upstream-dir", type=Path, default=Path("/tmp/gate2_upstream"))
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--rclone-remote", default=DEFAULT_RCLONE_REMOTE)
    parser.add_argument("--max-runtime-hours", type=float, default=DEFAULT_MAX_RUNTIME_HOURS)
    parser.add_argument("--checkpoint-interval-min", type=float, default=DEFAULT_CHECKPOINT_INTERVAL_MIN)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    work_dir = Path(args.work_dir)
    tmp_dir = Path(args.tmp_dir)
    prim_dir = tmp_dir / "primitives"
    pass2_dir = tmp_dir / "pass2"
    work_dir.mkdir(parents=True, exist_ok=True)
    prim_dir.mkdir(parents=True, exist_ok=True)
    pass2_dir.mkdir(parents=True, exist_ok=True)

    rclone_remote = args.rclone_remote.strip() if args.rclone_remote else None
    need_hf = args.stage in ("pass2", "pass2_eval", "all")

    # 1. Shared 11-hour graceful deadline
    deadline_monotonic = (
        time.monotonic() + float(args.max_runtime_hours) * 3600.0
        if args.max_runtime_hours > 0
        else float("inf")
    )

    # 2. FATAL preflight (aborts immediately at t=0s if RCLONE_CONF or HF_TOKEN is off)
    preflight_rclone_and_hf(
        rclone_remote,
        require_hf=need_hf,
        mock=args.mock,
        dry_run=args.dry_run,
    )

    # 3. Phase 0 metadata audit + manifest CSV
    excel_path = discover_aixsuture_excel(args.aixsuture_dir, args.excel_path)
    audit_json = work_dir / "phase0_aixsuture_audit.json"
    manifest_csv = work_dir / "aixsuture_manifest.csv"
    run_audit(excel_path, args.aixsuture_dir, audit_json, manifest_csv)

    videos = load_aixsuture_videos(manifest_csv, max_videos=args.max_videos, seed=args.seed)
    print(f"[gate2] Discovered {len(videos)} AIxSuture videos (stage={args.stage}, fps={args.fps})", flush=True)
    if not videos:
        raise RuntimeError(f"No matched AIxSuture videos found in {args.aixsuture_dir}")

    prim_tar_filename = primitives_tar_name(args.fps)
    pass2_tar_filename = "aixsuture_314_pass2_embeddings.tar"

    # 4. Hydrate existing shards from /kaggle/working, /kaggle/input, or Google Drive
    if args.stage in ("track", "pass2", "pass2_eval", "all"):
        hydrate_stage_shards(
            prim_tar_filename,
            prim_dir,
            work_dir,
            stage_tag="gate2_track",
            explicit_source=args.prim_tar,
            rclone_remote=rclone_remote,
            dry_run=args.dry_run,
        )
    if args.stage in ("pass2", "eval", "pass2_eval", "all"):
        hydrate_stage_shards(
            pass2_tar_filename,
            pass2_dir,
            work_dir,
            stage_tag="gate2_pass2",
            explicit_source=args.pass2_tar,
            rclone_remote=rclone_remote,
            dry_run=args.dry_run,
        )

    # 5. Stage A: 5 FPS OD-1 tracking
    if args.stage in ("track", "all"):
        tr_res = run_aixsuture_tracking(
            videos,
            tracker_name=args.tracker,
            prompter_mode=args.prompter,
            ckpt_path=args.tracker_ckpt,
            weights_dir=args.weights_dir,
            tmp_dir=prim_dir,
            out_tar=work_dir / prim_tar_filename,
            fps=args.fps,
            max_frames=args.max_frames,
            num_gpus=args.num_gpus,
            rclone_remote=rclone_remote,
            deadline_monotonic=deadline_monotonic,
            checkpoint_interval_min=args.checkpoint_interval_min,
            fatal_rclone=True,
            mock=args.mock,
            dry_run=args.dry_run,
            seed=args.seed,
        )
        if tr_res.get("stopped_due_to_time_limit"):
            print(
                f"[gate2] Time limit reached during tracking ({tr_res['num_videos_completed']}/{len(videos)}). "
                "Shards uploaded to Drive; re-run to auto-resume.",
                flush=True,
            )
            return

    # 6. Stage B: Pass-2 SurgMotion-vitl pooling (z_glob/r0/r1/r2)
    if args.stage in ("pass2", "pass2_eval", "all"):
        if not any(prim_dir.glob("*.npz")):
            raise RuntimeError(
                f"No primitive .npz shards found in {prim_dir} for stage='{args.stage}'. "
                f"Attach {prim_tar_filename} or ensure it exists on {rclone_remote}."
            )
        p2_res = run_aixsuture_pass2_pooling(
            videos,
            prim_dir=prim_dir,
            out_dir=pass2_dir,
            out_tar=work_dir / pass2_tar_filename,
            upstream_dir=args.upstream_dir,
            surgmotion_ckpt=args.surgmotion_ckpt,
            min_coverage=args.min_mask_coverage,
            num_gpus=args.num_gpus,
            rclone_remote=rclone_remote,
            deadline_monotonic=deadline_monotonic,
            checkpoint_interval_min=args.checkpoint_interval_min,
            fatal_rclone=True,
            mock=args.mock,
            dry_run=args.dry_run,
            seed=args.seed,
        )
        if p2_res.get("stopped_due_to_time_limit"):
            print(
                f"[gate2] Time limit reached during pass2 ({p2_res['num_videos_completed']}/{len(videos)}). "
                "Shards uploaded to Drive; re-run to auto-resume.",
                flush=True,
            )
            return

    # 7. Stage C: Participant-disjoint 4-fold nested CV evaluation
    if args.stage in ("eval", "pass2_eval", "all"):
        out_json = work_dir / "gate2_aixsuture_results.json"
        dev = "cpu" if args.mock or args.num_gpus == 0 else "cuda"
        run_gate2_aixsuture_eval(
            manifest_csv,
            audit_json,
            pass2_dir,
            out_json,
            n_bootstrap=args.n_bootstrap,
            device_str=dev,
            seed=args.seed,
        )
        if rclone_remote and not args.dry_run and not args.mock:
            upload_tar_to_drive(out_json, rclone_remote, delete_local_after_verify=False, dry_run=False)
            upload_tar_to_drive(audit_json, rclone_remote, delete_local_after_verify=False, dry_run=False)


if __name__ == "__main__":
    main()
