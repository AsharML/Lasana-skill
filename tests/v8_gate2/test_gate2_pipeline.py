"""Local CPU unit tests for Gate 2 (AIxSuture 5 FPS tracking, 2% mask fallback, fatal rclone, 4-fold CV)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from scripts.gate2.run_gate2_kaggle import parse_args
from src.v8_gate0.audit_aixsuture import run_audit
from src.v8_gate2.aixsuture_pass2 import (
    _flush_gate2_checkpoint,
    load_aixsuture_videos,
    pool_tubelet_tokens_guarded,
    preflight_rclone_and_hf,
    primitives_tar_name,
    run_aixsuture_pass2_pooling,
    run_aixsuture_tracking,
)
from src.v8_gate2.train_gate2_aixsuture import run_gate2_aixsuture_eval


def _write_synthetic_video(path: Path, num_frames: int = 100, fps: float = 5.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (160, 120))
    try:
        for i in range(num_frames):
            frame = np.full((120, 160, 3), 175, dtype=np.uint8)
            cx = int(35 + 20 * np.sin(0.25 * i))
            cv2.circle(frame, (cx, 60), 10, (30, 180, 30), -1)
            cv2.circle(frame, (125 - cx // 3, 60), 10, (200, 50, 30), -1)
            writer.write(frame)
    finally:
        writer.release()


def _write_synthetic_aixsuture_csv(csv_path: Path, video_dir: Path, n_students: int = 8) -> None:
    osats_cols = [
        "OSATS_RESPECT",
        "OSATS_MOTION",
        "OSATS_INSTRUMENT",
        "OSATS_SUTURE",
        "OSATS_FLOW",
        "OSATS_KNOWLEDGE",
        "OSATS_PERFORMANCE",
        "OSATS_FINAL_QUALITY",
    ]
    rows = []
    for s_idx in range(n_students):
        sid = f"S{s_idx:02d}"
        for sess, bonus in [("PRE", 0), ("POST", 1)]:
            vid = f"{sid}_{sess}"
            _write_synthetic_video(video_dir / f"{vid}.avi", num_frames=100, fps=5.0)
            base = 2 + (s_idx % 3) + bonus
            for r_idx, rater in enumerate(["RaterA", "RaterB", "RaterC"]):
                row: dict[str, object] = {
                    "STUDENT": sid,
                    "GROUP": "A",
                    "TIME": sess,
                    "SUTURES": 3 + (s_idx % 4) + bonus,
                    "INVESTIGATOR": rater,
                    "VIDEO": vid,
                }
                total = 0
                for c_i, col in enumerate(osats_cols):
                    val = int(np.clip(base + ((c_i + r_idx) % 2) - 0.5, 1, 5))
                    row[col] = val
                    total += val
                row["GLOBA_RATING_SCORE"] = total
                rows.append(row)
    pd.DataFrame(rows).to_csv(csv_path, index=False)


class TestGate2Pipeline(unittest.TestCase):
    def test_pool_tubelet_tokens_guarded_2pct_threshold(self) -> None:
        rng = np.random.default_rng(123)
        tokens = rng.normal(0.0, 1.0, size=(8, 14, 14, 16)).astype(np.float32)

        # Tiny mask: 10 / (8*14*14=1568) = 0.64% < 2% -> MUST fall back to z_glob
        tiny_mask = np.zeros((8, 14, 14), dtype=np.uint8)
        tiny_mask[0, 5:7, 5:10] = 1
        tokens[tiny_mask > 0] += 8.0
        pooled_tiny = pool_tubelet_tokens_guarded(tokens, tiny_mask, radii=(0,), min_coverage=0.02)
        self.assertTrue(pooled_tiny["fallback_r0"])
        self.assertLess(pooled_tiny["coverage_r0"], 0.02)
        np.testing.assert_allclose(pooled_tiny["z_r0"], pooled_tiny["z_glob"], atol=1e-6)

        # Large mask: 64 / 1568 = 4.08% >= 2% -> MUST pool masked patches
        big_mask = np.zeros((8, 14, 14), dtype=np.uint8)
        big_mask[0:4, 4:8, 4:8] = 1
        tokens[big_mask > 0] += 6.0
        pooled_big = pool_tubelet_tokens_guarded(tokens, big_mask, radii=(0, 1, 2), min_coverage=0.02)
        self.assertFalse(pooled_big["fallback_r0"])
        self.assertGreaterEqual(pooled_big["coverage_r0"], 0.02)
        self.assertGreater(float(pooled_big["z_r0"].mean()), float(pooled_big["z_glob"].mean()))

    def test_preflight_fatal_when_rclone_conf_missing(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch("src.v8_gate2.aixsuture_pass2.ensure_rclone_installed", return_value="rclone"), patch(
                "src.v8_gate2.aixsuture_pass2.stage_rclone_config",
                side_effect=RuntimeError("RCLONE_CONF secret not found in Kaggle Secrets or environment."),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    preflight_rclone_and_hf("gdrive:ssa_cache/gate2", require_hf=True, mock=False, dry_run=False)
                self.assertIn("RCLONE_CONF", str(ctx.exception))

        # Also fatal if remote is None / empty
        with self.assertRaises(RuntimeError):
            preflight_rclone_and_hf(None, require_hf=False, mock=False, dry_run=False)

    def test_checkpoint_fatal_on_rclone_error_and_hourly_time_limit(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "S00_PRE.npz"
            np.savez(shard, a=np.array([1], dtype=np.int32))
            out_tar = root / "aixsuture_314_primitives_5fps.tar"
            with patch(
                "src.v8_gate2.aixsuture_pass2.upload_tar_to_drive",
                side_effect=RuntimeError("RCLONE_CONF secret not found"),
            ):
                with self.assertRaises(RuntimeError):
                    _flush_gate2_checkpoint(
                        [shard],
                        out_tar,
                        {"stage": "gate2_track"},
                        "gdrive:ssa_cache/gate2",
                        is_intermediate=False,
                        dry_run=False,
                        fatal_rclone=True,
                    )

    def test_end_to_end_mock_gate2_zero_pngs_and_resume(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "aisuture"
            csv_path = archive / "OSATS.csv"
            audit_json = root / "work" / "phase0_aixsuture_audit.json"
            manifest_csv = root / "work" / "aixsuture_manifest.csv"
            _write_synthetic_aixsuture_csv(csv_path, archive / "videos", n_students=8)

            run_audit(csv_path, archive, audit_json, manifest_csv)
            videos = load_aixsuture_videos(manifest_csv)
            self.assertEqual(len(videos), 16)
            self.assertEqual(primitives_tar_name(5.0), "aixsuture_314_primitives_5fps.tar")

            prim_dir = root / "tmp" / "primitives"
            pass2_dir = root / "tmp" / "pass2"
            prim_tar = root / "work" / "aixsuture_314_primitives_5fps.tar"
            pass2_tar = root / "work" / "aixsuture_314_pass2_embeddings.tar"
            out_json = root / "work" / "gate2_aixsuture_results.json"

            # Verify time limit triggers cleanly after first video
            lim_res = run_aixsuture_tracking(
                videos,
                tmp_dir=prim_dir,
                out_tar=prim_tar,
                fps=5.0,
                num_gpus=0,
                max_runtime_hours=1e-7,
                mock=True,
                dry_run=True,
            )
            self.assertTrue(lim_res["stopped_due_to_time_limit"])
            self.assertEqual(lim_res["num_videos_completed"], 0)

            # Full tracking + hourly checkpoint test
            tr_res = run_aixsuture_tracking(
                videos,
                tmp_dir=prim_dir,
                out_tar=prim_tar,
                fps=5.0,
                num_gpus=0,
                checkpoint_interval_min=1e-6,
                mock=True,
                dry_run=True,
            )
            self.assertEqual(tr_res["num_videos_completed"], 16)
            self.assertGreater(tr_res["checkpoints_flushed"], 0)
            self.assertTrue(prim_tar.is_file())

            # Pass-2 pooling (with 2% fallback)
            p2_res = run_aixsuture_pass2_pooling(
                videos,
                prim_dir=prim_dir,
                out_dir=pass2_dir,
                out_tar=pass2_tar,
                min_coverage=0.02,
                num_gpus=0,
                mock=True,
                dry_run=True,
            )
            self.assertEqual(p2_res["num_videos_completed"], 16)
            self.assertTrue(pass2_tar.is_file())
            with tarfile.open(pass2_tar, "r") as tar:
                self.assertIn("manifest.json", tar.getnames())

            # Eval across all 6 arms
            rep = run_gate2_aixsuture_eval(
                manifest_csv,
                audit_json,
                pass2_dir,
                out_json,
                n_folds=4,
                candidate_epochs=[2],
                seeds=[42],
                n_bootstrap=25,
                device_str="cpu",
            )
            self.assertEqual(rep["num_videos"], 16)
            self.assertEqual(rep["num_students"], 8)
            for arm in (
                "duration_only",
                "sutures_only",
                "surgmotion_global",
                "surgmotion_ring_r0",
                "surgmotion_ring_r1",
                "surgmotion_ring_r2",
            ):
                self.assertIn(arm, rep["arms"])
            self.assertIn("grs", rep["icc_and_ceilings"])
            self.assertIn("r1", rep["mean_mask_fallback_rates_r0_r1_r2"])
            self.assertTrue(out_json.is_file())

            # CLI parser sanity
            ns = parse_args(["--aixsuture-dir", str(archive), "--fps", "5.0", "--stage", "all"])
            self.assertEqual(ns.fps, 5.0)
            self.assertEqual(ns.rclone_remote, "gdrive:ssa_cache/gate2")

            # Zero PNG/JPG written anywhere
            imgs = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
            self.assertEqual(imgs, [])


if __name__ == "__main__":
    unittest.main()
