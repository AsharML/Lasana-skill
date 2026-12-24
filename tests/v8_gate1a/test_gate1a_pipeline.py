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
    aggregate_domain_report,
    compute_active_stationary_snr,
    compute_kinematic_derivatives,
    compute_welch_bandpower,
    interpolate_short_gaps,
)
from src.v8_gate1a.prompters import (
    _box_containment,
    _box_nonblue_motion_score,
    filter_and_select_tool_boxes,
    refine_box_with_metal_and_blue_points,
)
from src.v8_gate1a.rclone_utils import RCLONE_UPLOAD_FLAGS, upload_tar_to_drive
from src.v8_gate1a.run_gate1a_qc import partition_clips, run_gate1a_qc
from src.v8_gate1a.run_smoke_od1 import run_smoke_od1
from src.v8_gate1a.trackers import (
    TRACKER_REGISTRY,
    ReSurgSAM2Hook,
    build_window_tubelet_masks,
    dilate_14x14_masks,
    extract_mask_geometry,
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

            # Verify --clip-ids exact/stem selection and tip_points + flood_flags persistence.
            sub_tar = work_dir / "sub_qc.tar"
            sub_json = work_dir / "sub_report.json"
            sub_rep = run_gate1a_qc(
                jigsaws_dir=j_dir,
                aixsuture_dir=a_dir,
                clip_ids=["A02", "Knot_Tying_B001"],
                num_gpus=0,
                tmp_dir=tmp_shards / "sub_qc",
                out_tar=sub_tar,
                out_json=sub_json,
                mock_tracker=True,
            )
            self.assertEqual(sub_rep["num_clips_completed"], 2)
            self.assertIn("snr_smoothed_tip_median", sub_rep["aixsuture"])
            self.assertIn("flood_rejected_rate", sub_rep["aixsuture"])
            npz_files = list((tmp_shards / "sub_qc").glob("*.npz"))
            self.assertEqual(len(npz_files), 2)
            with np.load(npz_files[0]) as npz_data:
                self.assertIn("tip_points", npz_data.files)
                self.assertIn("flood_flags", npz_data.files)
                self.assertEqual(npz_data["tip_points"].shape, npz_data["centroids"].shape)

    def test_prompter_box_sanity_and_metal_blue_points(self) -> None:
        h, w = 240, 320
        # Blue surgical drape / nitrile glove background in RGB -> OpenCV HSV H~107, S~218, V=210.
        frame_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        frame_rgb[:, :] = (30, 110, 210)

        # Flat white suture label card in top-right (should be rejected as uniform paper/card).
        frame_rgb[15:80, 210:305] = (242, 242, 242)

        # Two elongated metallic instruments (low saturation, high gradient edges).
        cv2.line(frame_rgb, (45, 75), (125, 145), (185, 188, 192), 7)
        cv2.line(frame_rgb, (45, 75), (125, 145), (90, 92, 95), 2)
        cv2.line(frame_rgb, (255, 165), (175, 125), (190, 192, 195), 7)
        cv2.line(frame_rgb, (255, 165), (175, 125), (85, 88, 92), 2)

        candidate_boxes = [
            [0.04, 0.08, 0.96, 0.92],  # 77% giant drape box -> REJECT (> 0.30)
            [0.10, 0.10, 0.11, 0.12],  # tiny speckle -> REJECT (< 0.0015)
            [210 / 319, 15 / 239, 305 / 319, 80 / 239],  # flat white card -> REJECT
            [168 / 319, 118 / 239, 262 / 319, 174 / 239],  # valid right tool
            [38 / 319, 68 / 239, 132 / 319, 152 / 239],  # valid left tool
            [40 / 319, 70 / 239, 130 / 319, 150 / 239],  # NMS duplicate of left tool
        ]
        candidate_scores = [0.97, 0.91, 0.89, 0.76, 0.81, 0.65]

        kept_boxes, kept_scores = filter_and_select_tool_boxes(
            candidate_boxes,
            candidate_scores,
            frame_rgb=frame_rgb,
            max_entities=2,
        )
        self.assertEqual(len(kept_boxes), 2)
        self.assertEqual(len(kept_scores), 2)
        # Canonicalized left-to-right (entity 0 = left tool, entity 1 = right tool).
        self.assertLess(kept_boxes[0][0], kept_boxes[1][0])
        for b in kept_boxes:
            area = (b[2] - b[0]) * (b[3] - b[1])
            self.assertLessEqual(area, 0.30)
            self.assertGreaterEqual(area, 0.0015)

        pts_norm, pt_labels = refine_box_with_metal_and_blue_points(frame_rgb, kept_boxes[0])
        self.assertEqual(pt_labels[0], 1)
        self.assertIn(0, pt_labels)
        hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
        pos_x = int(round(pts_norm[0][0] * (w - 1)))
        pos_y = int(round(pts_norm[0][1] * (h - 1)))
        # Positive point must sit on the achromatic metal tool (low saturation), never on blue drape.
        self.assertLess(int(hsv[pos_y, pos_x, 1]), 70)
        for pt, lbl in zip(pts_norm[1:], pt_labels[1:]):
            self.assertEqual(lbl, 0)
            nx = int(round(pt[0] * (w - 1)))
            ny = int(round(pt[1] * (h - 1)))
            self.assertTrue(85 <= int(hsv[ny, nx, 0]) <= 135)
            self.assertGreaterEqual(int(hsv[ny, nx, 1]), 55)

        # Verify MIS top-bar rejection, nested tip-inside-arm containment NMS, and L/R balance.
        mis_candidates = [
            [0.12, 0.00, 0.97, 0.29],  # wide top gantry bar -> REJECT
            [0.05, 0.55, 0.52, 0.85],  # left arm shaft -> KEEP
            [0.36, 0.62, 0.50, 0.78],  # nested left tip inside shaft (containment > 0.65) -> REJECT
            [0.10, 0.60, 0.35, 0.75],  # second left box -> MUST NOT crowd out right arm
            [0.62, 0.50, 0.96, 0.82],  # right arm shaft -> KEEP
        ]
        mis_scores = [0.95, 0.82, 0.79, 0.75, 0.40]
        mis_kept, _ = filter_and_select_tool_boxes(mis_candidates, mis_scores, domain="jigsaws", max_entities=2)
        self.assertEqual(len(mis_kept), 2)
        self.assertLess(0.5 * (mis_kept[0][0] + mis_kept[0][2]), 0.50)
        self.assertGreaterEqual(0.5 * (mis_kept[1][0] + mis_kept[1][2]), 0.50)
        self.assertGreater(_box_containment(mis_candidates[1], mis_candidates[2]), 0.65)

        # Verify non-blue motion scoring prioritizes active moving tool over stationary spare tool.
        frames_seq = np.zeros((40, h, w, 3), dtype=np.uint8)
        frames_seq[:, :] = (30, 110, 210)  # blue drape
        # Stationary spare silver tool on left in every frame.
        cv2.line(frames_seq[0], (30, 60), (65, 160), (190, 192, 195), 7)
        for fi in range(1, 40):
            frames_seq[fi] = frames_seq[0].copy()
        # Active moving gold/silver needle holder over center white card.
        cv2.rectangle(frames_seq[0], (100, 70), (220, 170), (235, 235, 235), -1)
        for fi in range(1, 40):
            cv2.rectangle(frames_seq[fi], (100, 70), (220, 170), (235, 235, 235), -1)
        cv2.line(frames_seq[0], (120, 100), (200, 110), (95, 95, 95), 6)
        cv2.line(frames_seq[30], (125, 145), (210, 155), (95, 95, 95), 6)
        spare_box = [25 / 319, 55 / 239, 70 / 319, 165 / 239]
        active_box = [115 / 319, 95 / 239, 215 / 319, 160 / 239]
        spare_mot = _box_nonblue_motion_score(frames_seq, 0, spare_box, ref_offset=30)
        active_mot = _box_nonblue_motion_score(frames_seq, 0, active_box, ref_offset=30)
        self.assertLess(spare_mot, 1.0)
        self.assertGreater(active_mot, 10.0)

    def test_flood_gate_and_pca_distal_tip_partial_occlusion(self) -> None:
        self.assertIn("sam2_tiny_512", TRACKER_REGISTRY)
        gh, gw = 144, 256

        # 1. Flooded background mask (>20% area) MUST be rejected with NaN geometry.
        flooded_mask = np.zeros((gh, gw), dtype=np.uint8)
        flooded_mask[15:130, 20:230] = 1  # ~65% area
        cent_f, tip_f, box_f, area_f, ang_f, occ_f, is_flood = extract_mask_geometry(flooded_mask)
        self.assertTrue(is_flood)
        self.assertTrue(occ_f)
        self.assertGreater(area_f, 0.20)
        self.assertTrue(np.all(np.isnan(cent_f)))
        self.assertTrue(np.all(np.isnan(tip_f)))
        self.assertTrue(np.all(np.isnan(box_f)))
        self.assertTrue(np.isnan(ang_f))

        # Also verify aggregate_domain_report rejects flooded r0 (>0.35) in admit_peritool_ring.
        fake_flooded_clip = {
            "fps_measured": 9.5,
            "duration_s": 60.0,
            "survival_rate": 0.95,
            "flood_rejected_rate": 0.0,
            "id_swap": {"teleport_rate": 0.0, "lr_swap_rate": 0.0, "id_swap_or_jump_rate": 0.0},
            "ring_coverage_14x14_tubelets": {
                "r0": {"mean_active_patch_fraction": 0.85, "empty_global_fallback_rate": 0.0},
                "r1": {"mean_active_patch_fraction": 0.92, "empty_global_fallback_rate": 0.0},
                "r2": {"mean_active_patch_fraction": 0.97, "empty_global_fallback_rate": 0.0},
            },
            "snr_raw": {"velocity": 3.0, "jerk": 1.2, "bandpower_3_6hz": 1.1},
            "snr_smoothed": {"velocity": 4.0, "jerk": 1.5, "bandpower_3_6hz": 1.3},
            "snr_smoothed_tip": {"velocity": 4.1, "jerk": 1.6, "bandpower_3_6hz": 1.4},
        }
        dom_rep = aggregate_domain_report("aixsuture", [fake_flooded_clip])
        self.assertFalse(dom_rep["admissibility"]["admit_peritool_ring"])
        self.assertEqual(dom_rep["status"], "FAIL")

        # 2. Partial hand occlusion on proximal tool shaft: PCA distal tip stays anchored while centroid jumps.
        full_shaft = np.zeros((gh, gw), dtype=np.uint8)
        cv2.line(full_shaft, (20, 18), (120, 70), 1, 5)
        cent_full, tip_full, _, _, _, occ_full, flood_full = extract_mask_geometry(full_shaft)
        self.assertFalse(occ_full)
        self.assertFalse(flood_full)

        # Simulate a blue-gloved hand covering the outer 45% of the tool handle (x < 65); tip at (120, 70) is motionless.
        occluded_shaft = full_shaft.copy()
        occluded_shaft[:, :65] = 0
        cent_occ, tip_occ, _, _, _, occ_part, flood_part = extract_mask_geometry(occluded_shaft)
        self.assertFalse(occ_part)
        self.assertFalse(flood_part)

        centroid_shift = float(np.linalg.norm(cent_occ - cent_full))
        tip_shift = float(np.linalg.norm(tip_occ - tip_full))
        self.assertGreater(centroid_shift, 0.08)
        self.assertLess(tip_shift, 0.01)
        self.assertLess(tip_shift, 0.15 * centroid_shift)

    def test_periodic_checkpoint_and_runtime_limit(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            j_dir = root / "jigsaws"
            a_dir = root / "aixsuture"
            _write_synthetic_video(j_dir / "Suturing" / "video" / "Suturing_B001_capture1.avi", num_frames=60, fps=15.0)
            _write_synthetic_video(j_dir / "Knot_Tying" / "video" / "Knot_Tying_B001_capture1.avi", num_frames=60, fps=15.0)
            _write_synthetic_video(a_dir / "Package_01" / "A01.mp4", num_frames=60, fps=15.0)
            _write_synthetic_video(a_dir / "Package_01" / "A02.mp4", num_frames=60, fps=15.0)

            work_dir = root / "work"
            tmp_shards = root / "shards"
            out_tar = work_dir / "gate1a_dual_qc.tar"
            out_json = work_dir / "noise_floor_report.json"

            # 1. Tiny checkpoint_interval_min triggers intermediate flushes + rclone uploads without deleting local tar.
            upload_calls: list[dict[str, object]] = []

            def _fake_upload(tar_path: Path, remote: str | None, delete_local_after_verify: bool = False, dry_run: bool = False):
                upload_calls.append({
                    "exists": tar_path.is_file(),
                    "remote": remote,
                    "delete": delete_local_after_verify,
                    "dry_run": dry_run,
                })
                return {"uploaded": True, "verified": True, "local_deleted": False}

            with patch("src.v8_gate1a.run_gate1a_qc.upload_tar_to_drive", side_effect=_fake_upload):
                rep = run_gate1a_qc(
                    jigsaws_dir=j_dir,
                    aixsuture_dir=a_dir,
                    n_jigsaws=2,
                    n_aixsuture=2,
                    num_gpus=0,
                    tmp_dir=tmp_shards / "ckpt",
                    out_tar=out_tar,
                    out_json=out_json,
                    rclone_remote="gdrive:ssa_cache/gate1a",
                    checkpoint_interval_min=1e-6,
                    max_runtime_hours=11.0,
                    mock_tracker=True,
                )
            self.assertEqual(rep["num_clips_completed"], 4)
            self.assertFalse(rep["stopped_due_to_time_limit"])
            self.assertGreaterEqual(rep["checkpoints_flushed"], 1)
            self.assertGreaterEqual(len(upload_calls), 2)
            self.assertTrue(all(c["exists"] and c["delete"] is False for c in upload_calls))
            self.assertTrue(out_tar.is_file())

            # 2. Exceeded max_runtime_hours stops gracefully before completing all clips & still writes tar/report.
            fake_clock = iter([0.0, 0.0, 0.1, 0.2, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])

            def _tick() -> float:
                try:
                    return next(fake_clock)
                except StopIteration:
                    return 99.0

            with patch("src.v8_gate1a.run_gate1a_qc.time.monotonic", side_effect=_tick):
                rep_lim = run_gate1a_qc(
                    jigsaws_dir=j_dir,
                    aixsuture_dir=a_dir,
                    n_jigsaws=2,
                    n_aixsuture=2,
                    num_gpus=0,
                    tmp_dir=tmp_shards / "lim",
                    out_tar=work_dir / "lim.tar",
                    out_json=work_dir / "lim.json",
                    max_runtime_hours=1.0 / 3600.0,  # 1 second limit
                    checkpoint_interval_min=60.0,
                    mock_tracker=True,
                )
            self.assertTrue(rep_lim["stopped_due_to_time_limit"])
            self.assertLess(rep_lim["num_clips_completed"], 4)
            self.assertGreaterEqual(rep_lim["num_clips_completed"], 1)
            self.assertTrue((work_dir / "lim.tar").is_file())
            self.assertTrue((work_dir / "lim.json").is_file())


if __name__ == "__main__":
    unittest.main()
