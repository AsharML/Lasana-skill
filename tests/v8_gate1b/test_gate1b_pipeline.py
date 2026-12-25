"""Local CPU unit tests for Gate 1B (JIGSAWS IO, Pass-2 pooling, dVRK oracle, 8-fold LOUO)."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.gate1b.run_gate1b_kaggle import parse_args
from src.v8_gate1b import JIGSAWS_ALL_TARGETS
from src.v8_gate1b.dvrk_oracle import (
    CONCEPT_NAMES,
    aggregate_dvrk_oracle,
    evaluate_trial_dvrk_oracle,
    extract_trial_physical_concepts,
)
from src.v8_gate1b.extract_jigsaws_pass2 import (
    _flush_stage_checkpoint,
    discover_primitives_source,
    pool_tubelet_tokens,
    run_jigsaws_pass2_pooling,
    run_jigsaws_tracking,
    unpack_primitives_source,
)
from src.v8_gate1b.jigsaws_io import (
    discover_jigsaws_trials,
    load_dvrk_kinematics_76d,
    parse_jigsaws_meta_file,
)
from src.v8_gate1b.train_gate1b_louo import (
    decide_gate1b_branch,
    run_gate1b_oracle_and_louo,
)


def _write_synthetic_video(path: Path, num_frames: int = 120, fps: float = 15.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (160, 120))
    try:
        for i in range(num_frames):
            frame = np.full((120, 160, 3), 170, dtype=np.uint8)
            cx = int(30 + 25 * np.sin(0.15 * i))
            cv2.circle(frame, (cx, 60), 10, (30, 180, 30), -1)
            cv2.circle(frame, (130 - cx // 3, 60), 10, (200, 50, 30), -1)
            writer.write(frame)
    finally:
        writer.release()


def _write_synthetic_dvrk_76d(path: Path, num_rows: int = 240, fps: float = 30.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mat = np.zeros((num_rows, 76), dtype=np.float64)
    t = np.arange(num_rows, dtype=np.float64) / fps
    # PSM1 pos (38:41) & vel (50:53)
    mat[:, 38] = 0.05 * np.sin(2.0 * np.pi * 0.35 * t)
    mat[:, 39] = 0.03 * np.cos(2.0 * np.pi * 0.25 * t)
    mat[:, 50] = 0.05 * 2.0 * np.pi * 0.35 * np.cos(2.0 * np.pi * 0.35 * t)
    # PSM2 pos (57:60) & vel (69:72)
    mat[:, 57] = 0.10 + 0.04 * np.cos(2.0 * np.pi * 0.28 * t)
    mat[:, 69] = -0.04 * 2.0 * np.pi * 0.28 * np.sin(2.0 * np.pi * 0.28 * t)
    np.savetxt(str(path), mat, fmt="%.6f")


class TestGate1BPipeline(unittest.TestCase):
    def test_meta_file_and_dvrk_76d_parser(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta_p = root / "Suturing" / "meta_file_Suturing.txt"
            meta_p.parent.mkdir(parents=True, exist_ok=True)
            meta_p.write_text(
                "Suturing_B001\tN\t10\t2\t1\t2\t2\t1\t2\n"
                "Suturing_D001\tE\t27\t5\t4\t5\t4\t5\t4\n",
                encoding="utf-8",
            )
            parsed = parse_jigsaws_meta_file(meta_p, "Suturing")
            self.assertEqual(parsed["Suturing_B001"]["surgeon_id"], "B")
            self.assertAlmostEqual(parsed["Suturing_B001"]["grs_total_6"], 10.0)
            self.assertAlmostEqual(parsed["Suturing_B001"]["grs_total_5"], 8.0)
            self.assertAlmostEqual(parsed["Suturing_D001"]["grs_total_6"], 27.0)
            self.assertAlmostEqual(parsed["Suturing_D001"]["grs_total_5"], 23.0)

            kin_p = root / "Suturing" / "kinematics" / "AllGestures" / "Suturing_B001.txt"
            _write_synthetic_dvrk_76d(kin_p, num_rows=90, fps=30.0)
            dvrk = load_dvrk_kinematics_76d(kin_p)
            self.assertEqual(dvrk["psm1_pos"].shape, (90, 3))
            self.assertEqual(dvrk["psm2_vel"].shape, (90, 3))
            self.assertEqual(dvrk["bimanual_dist_3d"].shape, (90,))

    def test_pool_tubelet_tokens_and_empty_fallback(self) -> None:
        rng = np.random.default_rng(7)
        tokens = rng.normal(0.0, 1.0, size=(8, 14, 14, 16)).astype(np.float32)
        mask = np.zeros((8, 14, 14), dtype=np.uint8)
        mask[2:5, 5:8, 5:8] = 1
        # Boost masked patches strongly so r0 > r1 > r2 > glob mean separation holds.
        tokens[mask > 0] += 5.0

        pooled = pool_tubelet_tokens(tokens, mask, radii=(0, 1, 2))
        self.assertEqual(pooled["z_glob"].shape, (16,))
        self.assertFalse(pooled["empty_r0"])
        self.assertFalse(pooled["empty_r1"])
        self.assertFalse(pooled["empty_r2"])
        self.assertGreater(float(pooled["z_r0"].mean()), float(pooled["z_r1"].mean()))
        self.assertGreater(float(pooled["z_r1"].mean()), float(pooled["z_glob"].mean()))

        # Empty mask MUST fall back cleanly to z_glob without NaNs.
        empty_mask = np.zeros((8, 14, 14), dtype=np.uint8)
        pooled_emp = pool_tubelet_tokens(tokens, empty_mask, radii=(0, 1, 2))
        self.assertTrue(pooled_emp["empty_r0"])
        self.assertTrue(pooled_emp["empty_r1"])
        self.assertTrue(pooled_emp["empty_r2"])
        np.testing.assert_allclose(pooled_emp["z_r0"], pooled_emp["z_glob"], atol=1e-6)
        np.testing.assert_allclose(pooled_emp["z_r2"], pooled_emp["z_glob"], atol=1e-6)

    def test_dvrk_oracle_and_physical_concepts(self) -> None:
        fps = 15.0
        dvrk_fps = 30.0
        dur_s = 12.0
        n_v = int(dur_s * fps)
        n_d = int(dur_s * dvrk_fps)
        tv = np.arange(n_v, dtype=np.float64) / fps
        td = np.arange(n_d, dtype=np.float64) / dvrk_fps

        # Construct perfectly correlated 3D dVRK speed & 2D tip speed (plus jitter on centroid).
        amp_v = np.sin(2.0 * np.pi * 0.25 * tv)
        amp_d = np.sin(2.0 * np.pi * 0.25 * td)
        # Position integral of varying speed envelope -> smooth changing speed magnitude
        pos_v = np.cumsum(np.abs(amp_v)) / fps * 0.08
        pos_d = np.cumsum(np.abs(amp_d)) / dvrk_fps * 0.08

        rng = np.random.default_rng(11)
        tips = np.zeros((n_v, 2, 2), dtype=np.float32)
        tips[:, 0, 0] = 0.25 + pos_v
        tips[:, 0, 1] = 0.50
        tips[:, 1, 0] = 0.75 - pos_v
        tips[:, 1, 1] = 0.50

        centroids = tips + rng.normal(0.0, 0.015, size=tips.shape).astype(np.float32)
        prim = {
            "video_id": "Suturing_B001",
            "timestamps_s": tv.astype(np.float32),
            "duration_s": dur_s,
            "centroids": centroids,
            "tip_points": tips,
            "angles": np.linspace(-0.3, 0.3, n_v)[:, None].astype(np.float32),
            "areas": np.full((n_v, 2), 0.05, dtype=np.float32),
        }
        dvrk = {
            "timestamps_s": td,
            "psm1_pos": np.stack([pos_d, np.zeros(n_d), np.zeros(n_d)], axis=1),
            "psm2_pos": np.stack([0.3 - pos_d, np.zeros(n_d), np.zeros(n_d)], axis=1),
            "psm1_vel": np.stack([np.gradient(pos_d, 1.0 / dvrk_fps), np.zeros(n_d), np.zeros(n_d)], axis=1),
            "psm2_vel": np.stack([-np.gradient(pos_d, 1.0 / dvrk_fps), np.zeros(n_d), np.zeros(n_d)], axis=1),
            "bimanual_dist_3d": np.abs(0.3 - 2.0 * pos_d),
        }
        row = evaluate_trial_dvrk_oracle(prim, dvrk, fps=fps, dvrk_fps=dvrk_fps)
        self.assertTrue(row["valid"])
        self.assertGreater(row["metrics"]["tip_smooth_speed"], 0.7)
        self.assertGreater(row["metrics"]["tip_smooth_speed"], row["metrics"]["centroid_raw_speed"])
        agg = aggregate_dvrk_oracle([row, row, row])
        self.assertEqual(agg["preferred_point_source"], "tip_points")

        vec, names = extract_trial_physical_concepts(prim, point_source="tip_points", fps=fps)
        self.assertEqual(names, list(CONCEPT_NAMES))
        self.assertEqual(vec.shape, (len(CONCEPT_NAMES),))
        self.assertTrue(np.all(np.isfinite(vec)))

    def test_branch_decision_logic(self) -> None:
        oracle_pass = {"primary_speed_median_rho": 0.55, "primary_speed_wilcoxon_p": 0.0001}
        oracle_fail = {"primary_speed_median_rho": 0.10, "primary_speed_wilcoxon_p": 0.40}
        arms_5a = {
            "seq_physics_first_r1": {"mean_6subscore_delta_vs_global": 0.06, "grs_total_6_delta_ci_vs_global": [0.02, 0.11]},
            "surgmotion_ring_r1": {"mean_6subscore_delta_vs_global": 0.04},
        }
        self.assertEqual(decide_gate1b_branch(oracle_pass, arms_5a)["branch"], "BRANCH_5A_FULL_PATH_A")
        arms_5b = {
            "seq_physics_first_r1": {"mean_6subscore_delta_vs_global": -0.01, "grs_total_6_delta_ci_vs_global": [-0.04, 0.02]},
            "surgmotion_ring_r1": {"mean_6subscore_delta_vs_global": 0.05},
        }
        self.assertEqual(decide_gate1b_branch(oracle_pass, arms_5b)["branch"], "BRANCH_5B_RING_MIL_ONLY")
        self.assertEqual(decide_gate1b_branch(oracle_fail, arms_5a)["branch"], "BRANCH_5C_PATH_B_PIVOT")

    def test_end_to_end_mock_gate1b_zero_pngs(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            j_dir = root / "jigsaw"
            meta_p = j_dir / "Suturing" / "meta_file_Suturing.txt"
            meta_p.parent.mkdir(parents=True, exist_ok=True)
            lines = []
            for idx, (sid, score) in enumerate([("B", 2), ("C", 3), ("D", 4), ("E", 5)]):
                tid = f"Suturing_{sid}00{idx + 1}"
                _write_synthetic_video(j_dir / "Suturing" / "video" / f"{tid}_capture1.avi", num_frames=120, fps=15.0)
                _write_synthetic_dvrk_76d(j_dir / "Suturing" / "kinematics" / "AllGestures" / f"{tid}.txt", num_rows=240)
                tot = score * 6
                lines.append(f"{tid}\tN\t{tot}\t{score}\t{score}\t{score}\t{score}\t{score}\t{score}")
            meta_p.write_text("\n".join(lines), encoding="utf-8")

            trials = discover_jigsaws_trials(j_dir)
            self.assertEqual(len(trials), 4)
            self.assertEqual(len({t.surgeon_id for t in trials}), 4)

            prim_dir = root / "prim"
            pass2_dir = root / "pass2"
            prim_tar = root / "jigsaws_103_primitives.tar"
            pass2_tar = root / "jigsaws_103_pass2_embeddings.tar"
            rep_json = root / "gate1b_oracle_and_louo.json"

            tr_res = run_jigsaws_tracking(
                trials, tmp_dir=prim_dir, out_tar=prim_tar, num_gpus=0, mock=True
            )
            self.assertEqual(tr_res["num_trials_completed"], 4)
            self.assertTrue(prim_tar.is_file())

            p2_res = run_jigsaws_pass2_pooling(
                trials, prim_dir=prim_dir, out_dir=pass2_dir, out_tar=pass2_tar, num_gpus=0, mock=True
            )
            self.assertEqual(p2_res["num_trials_completed"], 4)
            self.assertTrue(pass2_tar.is_file())
            with tarfile.open(pass2_tar, "r") as tar:
                self.assertIn("manifest.json", tar.getnames())

            rep = run_gate1b_oracle_and_louo(
                trials,
                prim_dir=prim_dir,
                pass2_dir=pass2_dir,
                out_json=rep_json,
                candidate_epochs=[2],
                seeds=[42],
                n_bootstrap=25,
                device_str="cpu",
            )
            self.assertEqual(rep["num_trials"], 4)
            self.assertEqual(rep["num_surgeons_louo_folds"], 4)
            self.assertIn(rep["verdict"]["branch"], ("BRANCH_5A_FULL_PATH_A", "BRANCH_5B_RING_MIL_ONLY", "BRANCH_5C_PATH_B_PIVOT"))
            self.assertIn("seq_physics_first_r1", rep["arms"])
            self.assertIn("seq_visual_first_r1", rep["arms"])
            self.assertEqual(len(rep["arms"]["surgmotion_global"]["per_target"]), len(JIGSAWS_ALL_TARGETS))
            self.assertTrue(rep_json.is_file())

            # Zero PNG/JPG files written anywhere on disk.
            imgs = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
            self.assertEqual(imgs, [])

    def test_unpack_and_discover_primitives_sources(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Tar archive with shards/<trial_id>.npz layout
            src_dir = root / "src_shards"
            src_dir.mkdir()
            s1 = src_dir / "Suturing_B001.npz"
            s2 = src_dir / "Suturing_C001.npz"
            np.savez(s1, a=np.array([1], dtype=np.int32))
            np.savez(s2, a=np.array([2], dtype=np.int32))

            input_root = root / "kaggle_input"
            tar_path = input_root / "prev_run" / "jigsaws_103_primitives.tar"
            tar_path.parent.mkdir(parents=True)
            with tarfile.open(tar_path, "w") as tar:
                tar.add(s1, arcname="shards/Suturing_B001.npz")
                tar.add(s2, arcname="shards/Suturing_C001.npz")

            found_tar = discover_primitives_source(root / "empty_work", search_roots=(input_root,))
            self.assertEqual(found_tar, tar_path)

            dest_tar = root / "dest_tar"
            self.assertEqual(unpack_primitives_source(tar_path, dest_tar), 2)
            self.assertTrue((dest_tar / "Suturing_B001.npz").is_file())
            self.assertTrue((dest_tar / "Suturing_C001.npz").is_file())

            # 2) Extracted directory with manifest.json + shards/*.npz
            extracted_root = root / "kaggle_input_extracted"
            ext_ds = extracted_root / "jigsaws_prim_ds"
            (ext_ds / "shards").mkdir(parents=True)
            (ext_ds / "manifest.json").write_text("{}", encoding="utf-8")
            np.savez(ext_ds / "shards" / "Knot_Tying_D001.npz", a=np.array([3], dtype=np.int32))

            found_dir = discover_primitives_source(root / "empty_work", search_roots=(extracted_root,))
            self.assertEqual(found_dir, ext_ds)

            dest_ext = root / "dest_ext"
            self.assertEqual(unpack_primitives_source(ext_ds, dest_ext), 1)
            self.assertTrue((dest_ext / "Knot_Tying_D001.npz").is_file())

            # 3) Flat directory containing *.npz directly
            flat_dir = root / "flat_prims"
            flat_dir.mkdir()
            np.savez(flat_dir / "Needle_Passing_E001.npz", a=np.array([4], dtype=np.int32))
            dest_flat = root / "dest_flat"
            self.assertEqual(unpack_primitives_source(flat_dir, dest_flat), 1)
            self.assertTrue((dest_flat / "Needle_Passing_E001.npz").is_file())

    def test_flush_stage_checkpoint_nonfatal_on_missing_rclone_conf(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "Suturing_B001.npz"
            np.savez(shard, a=np.array([1], dtype=np.int32))
            out_tar = root / "jigsaws_103_primitives.tar"

            with patch(
                "src.v8_gate1b.extract_jigsaws_pass2.upload_tar_to_drive",
                side_effect=RuntimeError("RCLONE_CONF secret not found in Kaggle Secrets or environment."),
            ):
                rc = _flush_stage_checkpoint(
                    [shard],
                    out_tar,
                    {"stage": "gate1b_track", "num_trials_completed": 1},
                    "gdrive:ssa_cache/gate1b",
                    is_intermediate=False,
                    dry_run=False,
                )
            self.assertFalse(rc["uploaded"])
            self.assertIn("RCLONE_CONF", rc["error"])
            self.assertTrue(out_tar.is_file())

    def test_parse_args_pass2_louo_and_prim_tar(self) -> None:
        ns = parse_args(["--stage", "pass2_louo", "--jigsaws-dir", "x", "--prim-tar", "auto"])
        self.assertEqual(ns.stage, "pass2_louo")
        self.assertEqual(ns.prim_tar, "auto")


if __name__ == "__main__":
    unittest.main()
