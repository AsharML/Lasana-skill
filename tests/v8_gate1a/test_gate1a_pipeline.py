"""Local CPU unit tests for Phase 0b & Dual-Domain Gate 1A (SPEC 02)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.v8_gate0.extract_surgmotion_global import compute_window_bounds, resolve_devices
from src.v8_gate1a.kinematics import (
    compute_active_stationary_snr,
    compute_kinematic_derivatives,
    compute_welch_bandpower,
    interpolate_short_gaps,
)
from src.v8_gate1a.rclone_utils import RCLONE_UPLOAD_FLAGS, upload_tar_to_drive
from src.v8_gate1a.run_gate1a_qc import partition_clips, run_gate1a_qc
from src.v8_gate1a.run_smoke_od1 import run_smoke_od1
from src.v8_gate1a.trackers import (
    ReSurgSAM2Hook,
    build_window_tubelet_masks,
    dilate_14x14_masks,
    pack_binary_masks,
    unpack_binary_masks,
)


def _write_synthetic_video(path: Path, *, num_frames: int = 120, fps: float = 15.0, size: tuple[int, int] = (160, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open synthetic video writer for {path}")
    w, h = size
    try:
        for i in range(num_frames):
            frame = np.full((h, w, 3), 180, dtype=np.uint8)
            x1 = int(20 + 18 * np.sin(0.12 * i))
            x2 = int(w - 35 + 14 * np.cos(0.10 * i))
            cv2.circle(frame, (x1, h // 2), 10, (40, 160, 40), -1)
            cv2.circle(frame, (x2, h // 2), 10, (40, 90, 220), -1)
            writer.write(frame)
    finally:
        writer.release()


class TestGate1APipeline(unittest.TestCase):
    def test_short_vs_long_occlusion_gap_interpolation(self) -> None:
        fps = 15.0
        n = 60
        centroids = np.zeros((n, 1, 2), dtype=np.float32)
        t = np.arange(n, dtype=np.float32)
        centroids[:, 0, 0] = 0.2 + 0.01 * t
        centroids[:, 0, 1] = 0.5 + 0.005 * t

        # Short gap: 5 frames (0.33 s <= 0.5 s) -> MUST interpolate cleanly.
        centroids[10:15, 0, :] = np.nan
        # Long gap: 12 frames (0.80 s > 0.5 s) -> MUST stay NaN-masked.
        centroids[30:42, 0, :] = np.nan

        interp, valid_mask = interpolate_short_gaps(centroids, fps=fps, max_gap_s=0.5)
        self.assertTrue(np.all(np.isfinite(interp[10:15, 0, :])))
        self.assertTrue(np.all(valid_mask[10:15, 0]))
        np.testing.assert_allclose(interp[12, 0, 0], 0.2 + 0.01 * 12, atol=1e-4)

        self.assertTrue(np.all(np.isnan(interp[30:42, 0, :])))
        self.assertFalse(np.any(valid_mask[30:42, 0]))

        kin = compute_kinematic_derivatives(centroids, fps=fps)
        self.assertTrue(np.all(np.isnan(kin["smooth_vel"][30:42, 0])))
        self.assertTrue(np.all(np.isnan(kin["smooth_jerk"][30:42, 0])))
        self.assertTrue(np.all(np.isfinite(kin["smooth_vel"][10:15, 0])))

    def test_savgol_improves_snr_and_welch_bandpower(self) -> None:
        fps = 15.0
        n = 300  # 20 seconds
        t = np.arange(n, dtype=np.float64) / fps
        # Alternating stationary (0..8s) and smooth active motion (8..20s).
        x = np.full((n,), 0.30, dtype=np.float64)
        y = np.full((n,), 0.50, dtype=np.float64)
        active = t >= 8.0
        x[active] = 0.30 + 0.16 * np.sin(2.0 * np.pi * 0.45 * (t[active] - 8.0))
        y[active] = 0.50 + 0.12 * np.cos(2.0 * np.pi * 0.35 * (t[active] - 8.0))

        # Add high-frequency 1-2 px edge jitter (~0.004 normalized width).
        rng = np.random.default_rng(123)
        noisy = np.stack([x + rng.normal(0.0, 0.004, size=n), y + rng.normal(0.0, 0.004, size=n)], axis=1)
        centroids = noisy[:, None, :].astype(np.float32)

        kin = compute_kinematic_derivatives(centroids, fps=fps)
        raw_jerk_snr = compute_active_stationary_snr(kin["raw_jerk"][:, 0], kin["smooth_vel"][:, 0])
        sm_jerk_snr = compute_active_stationary_snr(kin["smooth_jerk"][:, 0], kin["smooth_vel"][:, 0])
        sm_vel_snr = compute_active_stationary_snr(kin["smooth_vel"][:, 0], kin["smooth_vel"][:, 0])

        self.assertGreater(sm_vel_snr, 2.0)
        self.assertGreater(sm_jerk_snr, raw_jerk_snr)

        # Welch 3-6 Hz bandpower test on a 20 s segment containing a 4 Hz oscillation.
        sig_4hz = np.sin(2.0 * np.pi * 4.0 * t)
        bp_scalar, bp_track = compute_welch_bandpower(sig_4hz, np.ones(n, dtype=bool), fps=fps, fmin=3.0, fmax=6.0, min_seg_s=2.0)
        self.assertTrue(np.isfinite(bp_scalar))
        self.assertGreater(bp_scalar, 0.1)
        self.assertTrue(np.any(np.isfinite(bp_track)))

    def test_bitpack_tubelet_alignment_and_dilation(self) -> None:
        fps = 15.0
        duration_s = 24.0
        n_frames = int(duration_s * fps)
        ts = (np.arange(n_frames, dtype=np.float32) / fps)
        masks = np.zeros((n_frames, 2, 14, 14), dtype=np.uint8)
        # Put a single active patch in frame 0..199, keep remaining frames empty to test fallback flag.
        masks[:200, 0, 6:8, 6:8] = 1
        masks[20:100, 1, 2:4, 9:11] = 1

        packed = pack_binary_masks(masks)
        self.assertEqual(packed.shape, (n_frames, 2, 25))
        unpacked = unpack_binary_masks(packed, grid_size=14)
        np.testing.assert_array_equal(unpacked, masks)

        expected_bounds = compute_window_bounds(duration_s, window_s=16.0, stride_s=8.0)
        tubelets, bounds = build_window_tubelet_masks(masks, ts, duration_s=duration_s, window_s=16.0, stride_s=8.0, tubelet_t=8)
        np.testing.assert_allclose(bounds, expected_bounds, atol=1e-5)
        self.assertEqual(tubelets.shape, (expected_bounds.shape[0], 8, 14, 14))

        # Check monotonic dilation across r_dil in {0, 1, 2} & empty fallback flag.
        d0, fb0 = dilate_14x14_masks(tubelets, r_dil=0)
        d1, fb1 = dilate_14x14_masks(tubelets, r_dil=1)
        d2, fb2 = dilate_14x14_masks(tubelets, r_dil=2)
        self.assertGreater(int(d1.sum()), int(d0.sum()))
        self.assertGreater(int(d2.sum()), int(d1.sum()))
        # Tail tubelets with no mask remain empty and set empty_fallback_flags == True.
        self.assertTrue(bool(fb0[-1, -1]))
        self.assertTrue(bool(fb1[-1, -1]))
        self.assertTrue(bool(fb2[-1, -1]))
        self.assertFalse(bool(fb0[0, 0]))

    def test_multigpu_sharding_fallback_and_sm75_hook(self) -> None:
        self.assertEqual(resolve_devices(None, cuda_count=2), ["cuda:0", "cuda:1"])
        self.assertEqual(resolve_devices(1, cuda_count=2), ["cuda:0"])
        self.assertEqual(resolve_devices(None, cuda_count=0), ["cpu"])
        from src.v8_gate1a.run_gate1a_qc import ClipItem

        clips = [ClipItem("jigsaws", f"c{i}", f"/tmp/c{i}.avi") for i in range(5)]
        sharded = partition_clips(clips, 2)
        self.assertEqual(len(sharded), 2)
        self.assertEqual(len(sharded[0]) + len(sharded[1]), 5)

        hook = ReSurgSAM2Hook(device="cpu")
        compat = hook.check_compatibility("cpu")
        self.assertFalse(compat["compatible"])
        self.assertEqual(compat["status"], "unsupported_on_sm75")
        skipped = hook.track_video(Path("dummy.mp4"))
        self.assertTrue(skipped["skipped"])

    def test_rclone_noop_and_mocked_upload_cleanup(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar_file = root / "gate1a_dual_qc.tar"
            tar_file.write_bytes(b"mock-tar-payload-12345")
            cfg_file = root / "rclone.conf"

            # No-op when remote omitted or dry-run.
            res_none = upload_tar_to_drive(tar_file, None, config_path=cfg_file)
            self.assertTrue(res_none["skipped"])
            res_dry = upload_tar_to_drive(tar_file, "gdrive:ssa_cache/gate1a", config_path=cfg_file, dry_run=True)
            self.assertTrue(res_dry["skipped"])
            self.assertFalse(cfg_file.exists())

            fake_conf = "[gdrive]\ntype = drive\ntoken = {\"access_token\":\"DUMMY_SECRET_DO_NOT_LOG\"}\n"
            calls: list[list[str]] = []

            def _fake_run_ok(cmd: list[str], check: bool = False, capture_output: bool = False, text: bool = False):
                calls.append(list(cmd))
                proc = MagicMock()
                if "lsjson" in cmd:
                    proc.stdout = json.dumps([{"Name": tar_file.name, "Size": tar_file.stat().st_size}])
                else:
                    proc.stdout = ""
                return proc

            with patch.dict(os.environ, {"RCLONE_CONF": fake_conf}, clear=False), \
                 patch("src.v8_gate1a.rclone_utils.subprocess.run", side_effect=_fake_run_ok):
                res_up = upload_tar_to_drive(
                    tar_file,
                    "gdrive:ssa_cache/gate1a",
                    config_path=cfg_file,
                    delete_local_after_verify=True,
                    rclone_bin="rclone",
                )
            self.assertTrue(res_up["uploaded"])
            self.assertTrue(res_up["verified"])
            self.assertTrue(res_up["local_deleted"])
            self.assertFalse(tar_file.exists())
            self.assertTrue(cfg_file.exists())
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(cfg_file.stat().st_mode), 0o600)

            copy_cmd = calls[0]
            self.assertEqual(copy_cmd[:4], ["rclone", "--config", str(cfg_file), "copy"])
            for flag in RCLONE_UPLOAD_FLAGS:
                self.assertIn(flag, copy_cmd)

            # Verification mismatch MUST preserve local file and raise RuntimeError.
            tar_file.write_bytes(b"mock-tar-payload-keep-me")

            def _fake_run_bad_size(cmd: list[str], check: bool = False, capture_output: bool = False, text: bool = False):
                proc = MagicMock()
                proc.stdout = json.dumps([{"Name": tar_file.name, "Size": 1}]) if "lsjson" in cmd else ""
                return proc

            with patch.dict(os.environ, {"RCLONE_CONF": fake_conf}, clear=False), \
                 patch("src.v8_gate1a.rclone_utils.subprocess.run", side_effect=_fake_run_bad_size):
                with self.assertRaises(RuntimeError):
                    upload_tar_to_drive(
                        tar_file,
                        "gdrive:ssa_cache/gate1a",
                        config_path=cfg_file,
                        delete_local_after_verify=True,
                        rclone_bin="rclone",
                    )
            self.assertTrue(tar_file.exists())

            # Flattened single-line Kaggle Secret INI must be normalized into valid multi-line INI.
            flat_conf = '[gdrive] type = drive scope = drive token = {"access_token":"TOK","expiry":"2026-01-01T00:00:00Z"} team_drive ='
            from src.v8_gate1a.rclone_utils import _normalize_rclone_ini

            norm = _normalize_rclone_ini(flat_conf)
            norm_lines = [ln for ln in norm.splitlines() if ln.strip()]
            self.assertEqual(norm_lines[0], "[gdrive]")
            self.assertIn("type = drive", norm_lines)
            self.assertIn("team_drive =", norm_lines)
            self.assertEqual(len(norm_lines), 5)

    def test_end_to_end_smoke_and_gate1a_qc_zero_pngs_and_single_tar(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            j_dir = root / "jigsaws"
            a_dir = root / "aixsuture"
            _write_synthetic_video(j_dir / "Suturing" / "video" / "Suturing_B001_capture1.avi", num_frames=120, fps=15.0)
            _write_synthetic_video(j_dir / "Knot_Tying" / "video" / "Knot_Tying_B001_capture1.avi", num_frames=120, fps=15.0)
            _write_synthetic_video(a_dir / "Package_01" / "A01.mp4", num_frames=120, fps=15.0)
            _write_synthetic_video(a_dir / "Package_01" / "A02.mp4", num_frames=120, fps=15.0)

            work_dir = root / "work"
            tmp_shards = root / "shards"

            # Phase 0b smoke test (1 JIGSAWS + 1 AIxSuture, plus an sm_75-incompatible hook).
            smoke_tar = work_dir / "smoke_od1.tar"
            smoke_json = work_dir / "smoke_od1_report.json"
            smoke_rep = run_smoke_od1(
                jigsaws_dir=j_dir,
                aixsuture_dir=a_dir,
                trackers=["sam2_vanilla", "surgsam2", "resurgsam2"],
                max_videos=2,
                max_frames=60,
                num_gpus=0,
                tmp_dir=tmp_shards / "smoke",
                out_tar=smoke_tar,
                out_json=smoke_json,
                mock_tracker=True,
            )
            self.assertIn("comparisons", smoke_rep)
            self.assertIn("sam2_vanilla", smoke_rep["comparisons"])
            self.assertIn("surgsam2", smoke_rep["comparisons"])
            self.assertTrue(smoke_tar.is_file())
            self.assertTrue(smoke_json.is_file())

            # Full mock Gate 1A QC run.
            qc_tar = work_dir / "gate1a_dual_qc.tar"
            qc_json = work_dir / "noise_floor_report.json"
            qc_rep = run_gate1a_qc(
                jigsaws_dir=j_dir,
                aixsuture_dir=a_dir,
                n_jigsaws=2,
                n_aixsuture=2,
                num_gpus=0,
                tmp_dir=tmp_shards / "qc",
                out_tar=qc_tar,
                out_json=qc_json,
                mock_tracker=True,
            )
            self.assertIsNotNone(qc_rep["jigsaws"])
            self.assertIsNotNone(qc_rep["aixsuture"])
            self.assertIn(qc_rep["verdict"]["gate1a_verdict"], ("PASS", "PARTIAL", "FAIL"))
            self.assertFalse(qc_rep["od1_locked"])
            self.assertEqual(qc_rep["png_files_written"], 0)
            self.assertLess(qc_tar.stat().st_size, 80 * 1024 * 1024)

            # Verify ZERO .png / .jpg files written anywhere on disk.
            disk_imgs = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
            self.assertEqual(disk_imgs, [])

            # Verify single-.tar structure, member cap (< 500), and in-memory QC overlays.
            with tarfile.open(qc_tar, "r") as tar:
                names = tar.getnames()
            self.assertLess(len(names), 500)
            self.assertIn("noise_floor_report.json", names)
            self.assertTrue(any(n.startswith("primitives/") and n.endswith(".npz") for n in names))
            self.assertTrue(any(n.startswith("qc_overlays/") and n.endswith(".jpg") for n in names))


if __name__ == "__main__":
    unittest.main()
