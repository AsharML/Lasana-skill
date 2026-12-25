"""Thin Kaggle T4 CLI orchestrator for Gate 1B (full 103-trial JIGSAWS).

Stages:
- `track`: Run OD-1 (`sam2_tiny_512` + `GroundingDINO-tiny`) @ 15 FPS -> `jigsaws_103_primitives.tar`
- `pass2`: Run frozen `SurgMotion-vitl` on-the-fly ring pooling (`r0/r1/r2`) -> `jigsaws_103_pass2_embeddings.tar`
- `oracle_louo`: 76D dVRK 3D oracle + 8-fold surgeon-disjoint LOUO -> `gate1b_oracle_and_louo.json`
- `pass2_louo`: Resume from `jigsaws_103_primitives.tar` and run `pass2` + `oracle_louo` (~25-30 min)
- `all`: Run all three stages sequentially (default; ~2.0-2.5 h on Kaggle GPU T4 x2).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.v8_gate1a.rclone_utils import ensure_rclone_installed
from src.v8_gate1b import DEFAULT_MIN_DELTA_RHO, TARGET_FPS
from src.v8_gate1b.extract_jigsaws_pass2 import (
    discover_primitives_source,
    run_jigsaws_pass2_pooling,
    run_jigsaws_tracking,
    unpack_primitives_source,
)
from src.v8_gate1b.jigsaws_io import discover_jigsaws_trials
from src.v8_gate1b.train_gate1b_louo import run_gate1b_oracle_and_louo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thin Gate 1B Kaggle runner (JIGSAWS 103 trials).")
    parser.add_argument("--stage", choices=("track", "pass2", "oracle_louo", "pass2_louo", "all"), default="all")
    parser.add_argument("--jigsaws-dir", type=Path, required=True)
    parser.add_argument("--prim-tar", type=str, default=None, help="Path to primitives .tar/dir or 'auto'.")
    parser.add_argument("--tracker", default="sam2_tiny_512")
    parser.add_argument("--prompter", default="grounding_dino")
    parser.add_argument("--tracker-ckpt", type=Path, default=None)
    parser.add_argument("--surgmotion-ckpt", type=Path, default=None)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=TARGET_FPS)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/gate1b"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/tmp/gate1b_weights"))
    parser.add_argument("--upstream-dir", type=Path, default=Path("/tmp/gate1b_upstream"))
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--rclone-remote", default="gdrive:ssa_cache/gate1b")
    parser.add_argument("--max-runtime-hours", type=float, default=11.0)
    parser.add_argument("--checkpoint-interval-min", type=float, default=60.0)
    parser.add_argument("--min-delta-rho", type=float, default=DEFAULT_MIN_DELTA_RHO)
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
    if rclone_remote and rclone_remote.lower() == "none":
        rclone_remote = None
    if rclone_remote and not args.dry_run and not args.mock:
        try:
            ensure_rclone_installed(dry_run=False)
        except Exception as exc:
            print(
                f"[gate1b] WARNING: rclone unavailable, continuing with local /kaggle/working tars only: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            rclone_remote = None

    need_existing_prims = args.stage in ("pass2", "oracle_louo", "pass2_louo")
    if args.prim_tar or (need_existing_prims and not any(prim_dir.glob("*.npz"))):
        if args.prim_tar is None or args.prim_tar.strip().lower() == "auto":
            src_path = discover_primitives_source(work_dir)
        else:
            src_path = Path(args.prim_tar)
        if src_path is not None:
            hydrated = unpack_primitives_source(src_path, prim_dir)
            print(f"[gate1b] Hydrated {hydrated} primitive shard(s) into {prim_dir} from {src_path}", flush=True)

    if need_existing_prims and not any(prim_dir.glob("*.npz")):
        raise RuntimeError(
            f"No primitive .npz shards found in {prim_dir} for stage='{args.stage}'. "
            "Attach jigsaws_103_primitives.tar via Add Input or pass --prim-tar."
        )

    trials = discover_jigsaws_trials(args.jigsaws_dir, max_videos=args.max_videos, seed=args.seed)
    print(f"[gate1b] Discovered {len(trials)} JIGSAWS trials (stage={args.stage})", flush=True)
    if not trials:
        raise RuntimeError(f"No JIGSAWS trials found in {args.jigsaws_dir}")

    if args.stage in ("track", "all"):
        run_jigsaws_tracking(
            trials,
            tracker_name=args.tracker,
            prompter_mode=args.prompter,
            ckpt_path=args.tracker_ckpt,
            weights_dir=args.weights_dir,
            tmp_dir=prim_dir,
            out_tar=work_dir / "jigsaws_103_primitives.tar",
            fps=args.fps,
            max_frames=args.max_frames,
            num_gpus=args.num_gpus,
            rclone_remote=rclone_remote,
            max_runtime_hours=args.max_runtime_hours,
            checkpoint_interval_min=args.checkpoint_interval_min,
            mock=args.mock,
            dry_run=args.dry_run,
            seed=args.seed,
        )

    if args.stage in ("pass2", "pass2_louo", "all"):
        run_jigsaws_pass2_pooling(
            trials,
            prim_dir=prim_dir,
            out_dir=pass2_dir,
            out_tar=work_dir / "jigsaws_103_pass2_embeddings.tar",
            upstream_dir=args.upstream_dir,
            surgmotion_ckpt=args.surgmotion_ckpt,
            num_gpus=args.num_gpus,
            rclone_remote=rclone_remote,
            max_runtime_hours=args.max_runtime_hours,
            checkpoint_interval_min=args.checkpoint_interval_min,
            mock=args.mock,
            dry_run=args.dry_run,
            seed=args.seed,
        )

    if args.stage in ("oracle_louo", "pass2_louo", "all"):
        dev = "cpu" if args.mock or args.num_gpus == 0 else "cuda"
        run_gate1b_oracle_and_louo(
            trials,
            prim_dir=prim_dir,
            pass2_dir=pass2_dir,
            out_json=work_dir / "gate1b_oracle_and_louo.json",
            fps=args.fps,
            min_delta_rho=args.min_delta_rho,
            n_bootstrap=args.n_bootstrap,
            device_str=dev,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
