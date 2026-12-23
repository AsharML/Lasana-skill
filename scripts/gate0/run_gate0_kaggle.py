"""Thin Kaggle T4 CLI orchestrator for Phase 0 audit & Gate 0 (SPEC 01).

Zero hardcoded local paths, zero embedded tokens/URLs. Calls modular logic in
`src/v8_gate0/` while respecting Kaggle T4 storage caps (`/tmp/` scratch,
single `.tar` archive per dataset in `/kaggle/working/`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.v8_gate0.audit_aixsuture import run_audit
from src.v8_gate0.extract_surgmotion_global import run_extraction
from src.v8_gate0.train_gate0_mil import (
    _build_real_bags,
    evaluate_gate0,
    make_synthetic_dryrun_bags,
)


def _write_lasana_manifest(lasana_root: Path, task: str, camera: str, out_csv: Path) -> Path:
    import pandas as pd
    from lasana_skill.data.manifest import read_lasana

    recs = read_lasana(lasana_root, task, camera, splits=("train", "val", "test"))
    rows = [
        {
            "recording_id": r.recording_id,
            "split": r.split,
            "video_path": str(r.video_path),
            "score": r.score,
        }
        for r in recs
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Thin Gate 0 Kaggle runner (Phase 0 + Pass-1 + Compact MIL).")
    parser.add_argument("--dataset", choices=("aixsuture", "lasana"), required=True)
    parser.add_argument("--stage", choices=("audit", "extract", "train", "audit_train", "all"), default="all")
    parser.add_argument("--features-tar", type=Path, default=None, help="Optional existing *_surgmotion_global.tar path.")
    parser.add_argument("--excel-path", type=Path, default=None, help="AIxSuture OSATS.xlsx path.")
    parser.add_argument("--archive-dir", type=Path, default=None, help="AIxSuture mounted video directory.")
    parser.add_argument("--lasana-root", type=Path, default=None, help="LASANA dataset root directory.")
    parser.add_argument("--task", default="BalloonResection")
    parser.add_argument("--camera", default="left")
    parser.add_argument("--manifest-csv", type=Path, default=None)
    parser.add_argument("--ckpt-path", type=Path, default=None, help="Optional local SurgMotion-vitl.pt path.")
    parser.add_argument("--upstream-dir", type=Path, default=Path("/tmp/surgmotion_upstream"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/surgmotion_shards"))
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Default auto-detects up to 2 CUDA GPUs (GPU T4 x2 sharding); pass 1 for single GPU or 0 for CPU.",
    )
    parser.add_argument("--proj-dim", type=int, default=24)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--mock-backbone", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import json

    args = parse_args(argv)
    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    audit_json = work_dir / f"phase0_{args.dataset}_audit.json"
    manifest_csv = args.manifest_csv or (work_dir / f"{args.dataset}_manifest.csv")
    out_tar = args.features_tar or (work_dir / f"{args.dataset}_surgmotion_global.tar")
    results_json = work_dir / f"gate0_{args.dataset}_results.json"

    if args.stage in ("audit", "audit_train", "all"):
        if args.dataset == "aixsuture":
            if args.excel_path is None:
                raise ValueError("--excel-path is required for AIxSuture audit stage")
            run_audit(args.excel_path, args.archive_dir, audit_json, out_manifest=manifest_csv)
            print(f"[audit] Saved {audit_json} and {manifest_csv}", flush=True)
        elif args.lasana_root is not None and args.manifest_csv is None:
            _write_lasana_manifest(args.lasana_root, args.task, args.camera, manifest_csv)
            print(f"[audit] Wrote LASANA official split manifest: {manifest_csv}", flush=True)

    if args.stage in ("extract", "all"):
        if args.dry_run:
            print("[extract] Skipped in --dry-run mode", flush=True)
        else:
            run_extraction(
                dataset=args.dataset,
                video_dir=args.archive_dir,
                manifest_csv=manifest_csv if manifest_csv.is_file() else None,
                lasana_root=args.lasana_root,
                task=args.task,
                camera=args.camera,
                ckpt_path=args.ckpt_path,
                upstream_dir=args.upstream_dir,
                tmp_dir=args.tmp_dir / args.dataset,
                out_tar=out_tar,
                num_gpus=args.num_gpus,
                max_videos=args.max_videos,
                mock_backbone=args.mock_backbone,
                seed=args.seed,
            )

    if args.stage in ("train", "audit_train", "all"):
        if args.dry_run:
            bags, target_cols = make_synthetic_dryrun_bags(seed=args.seed)
        else:
            bags, target_cols = _build_real_bags(args.dataset, out_tar, manifest_csv)
        results = evaluate_gate0(
            bags,
            target_cols,
            dataset=args.dataset,
            proj_dim=args.proj_dim,
            audit_json=audit_json if audit_json.is_file() else None,
            dry_run=args.dry_run,
        )
        results_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[train] Saved {results_json}", flush=True)
        print(f"  Macro summary: {json.dumps(results['macro_summary'])}", flush=True)


if __name__ == "__main__":
    main()
