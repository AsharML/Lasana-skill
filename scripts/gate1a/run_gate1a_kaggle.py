"""Thin Kaggle T4 CLI orchestrator for Phase 0b (OD-1) & Dual-Domain Gate 1A (SPEC 02).

Zero hardcoded local paths, zero embedded tokens/URLs. Calls modular logic in
`src/v8_gate1a/` while respecting Kaggle T4 storage caps (`/tmp/` scratch,
single `.tar` archive < 80 MB in `/kaggle/working/`, optional `rclone` Drive offload).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.v8_gate1a import TARGET_FPS
from src.v8_gate1a.rclone_utils import ensure_rclone_installed
from src.v8_gate1a.run_gate1a_qc import PROMPTER_CHOICES, run_gate1a_qc
from src.v8_gate1a.run_smoke_od1 import run_smoke_od1
from src.v8_gate1a.trackers import TRACKER_REGISTRY


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thin Gate 1A Kaggle runner (Phase 0b + Dual-Domain QC).")
    parser.add_argument("--stage", choices=("smoke_od1", "gate1a_qc", "both"), default="gate1a_qc")
    parser.add_argument("--jigsaws-dir", type=Path, default=None)
    parser.add_argument("--aixsuture-dir", type=Path, default=None)
    parser.add_argument("--tracker", choices=sorted(TRACKER_REGISTRY), default="sam2_tiny_512")
    parser.add_argument("--trackers", nargs="+", default=["sam2_vanilla", "sam2_tiny_512"])
    parser.add_argument("--prompter", choices=PROMPTER_CHOICES, default="grounding_dino")
    parser.add_argument("--ckpt-path", type=Path, default=None)
    parser.add_argument("--sam2-ckpt", type=Path, default=None)
    parser.add_argument("--sam2-tiny-ckpt", type=Path, default=None)
    parser.add_argument("--surgsam2-ckpt", type=Path, default=None)
    parser.add_argument("--prompts-json", type=Path, default=None)
    parser.add_argument("--clip-ids", nargs="*", default=None)
    parser.add_argument("--n-jigsaws", type=int, default=15)
    parser.add_argument("--n-aixsuture", type=int, default=15)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=TARGET_FPS)
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Default auto-detects GPU T4 x2 (2 GPUs); pass 1 for single GPU or 0 for CPU.",
    )
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/gate1a_shards"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/tmp/gate1a_weights"))
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument(
        "--rclone-remote",
        default="gdrive:ssa_cache/gate1a",
        help="Default gdrive:ssa_cache/gate1a; pass empty string to disable Drive upload.",
    )
    parser.add_argument("--delete-tmp-after-upload", action="store_true")
    parser.add_argument("--max-runtime-hours", type=float, default=11.0)
    parser.add_argument("--checkpoint-interval-min", type=float, default=60.0)
    parser.add_argument("--mock-tracker", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rclone_remote = args.rclone_remote.strip() if args.rclone_remote else None
    if rclone_remote and rclone_remote.lower() == "none":
        rclone_remote = None

    if rclone_remote and not args.dry_run:
        rclone_bin = ensure_rclone_installed(dry_run=False)
        print(f"[rclone] Ready: {rclone_bin}", flush=True)

    if args.stage in ("smoke_od1", "both"):
        ckpt_map: dict[str, Path] = {}
        if args.sam2_ckpt is not None:
            ckpt_map["sam2_vanilla"] = args.sam2_ckpt
        if args.sam2_tiny_ckpt is not None:
            ckpt_map["sam2_tiny_512"] = args.sam2_tiny_ckpt
        if args.surgsam2_ckpt is not None:
            ckpt_map["surgsam2"] = args.surgsam2_ckpt
        n_j_smoke = min(args.n_jigsaws, 5)
        n_a_smoke = min(args.n_aixsuture, 5)
        out_json = work_dir / ("smoke_od1_report.json" if args.stage == "both" else "noise_floor_report.json")
        out_tar = work_dir / ("smoke_od1_qc.tar" if args.stage == "both" else "gate1a_dual_qc.tar")
        run_smoke_od1(
            jigsaws_dir=args.jigsaws_dir,
            aixsuture_dir=args.aixsuture_dir,
            trackers=args.trackers,
            prompter=args.prompter,
            ckpt_map=ckpt_map,
            prompts_json=args.prompts_json,
            clip_ids=args.clip_ids,
            n_jigsaws=n_j_smoke,
            n_aixsuture=n_a_smoke,
            max_videos=args.max_videos,
            max_frames=args.max_frames,
            fps=args.fps,
            num_gpus=args.num_gpus,
            tmp_dir=args.tmp_dir / "smoke_od1",
            weights_dir=args.weights_dir,
            out_tar=out_tar,
            out_json=out_json,
            rclone_remote=rclone_remote,
            delete_tmp_after_upload=args.delete_tmp_after_upload,
            max_runtime_hours=args.max_runtime_hours,
            checkpoint_interval_min=args.checkpoint_interval_min,
            mock_tracker=args.mock_tracker,
            dry_run=args.dry_run,
            seed=args.seed,
        )

    if args.stage in ("gate1a_qc", "both"):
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
            tmp_dir=args.tmp_dir / "qc",
            weights_dir=args.weights_dir,
            out_tar=work_dir / "gate1a_dual_qc.tar",
            out_json=work_dir / "noise_floor_report.json",
            rclone_remote=rclone_remote,
            delete_tmp_after_upload=args.delete_tmp_after_upload,
            max_runtime_hours=args.max_runtime_hours,
            checkpoint_interval_min=args.checkpoint_interval_min,
            mock_tracker=args.mock_tracker,
            dry_run=args.dry_run,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
