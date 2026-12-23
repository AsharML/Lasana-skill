"""Local CPU unit tests verifying all Gate 0 invariants (SPEC 01 & AGENTS.md)."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
import zipfile

import cv2
import numpy as np
import torch

from src.v8_gate0.audit_aixsuture import compute_icc3_and_icc2, run_audit
from src.v8_gate0.extract_surgmotion_global import (
    CROP_SIZE,
    FEATURE_DIM,
    WINDOW_FRAMES,
    VideoItem,
    clips_to_ncthw,
    compute_window_bounds,
    decode_video_windows,
    partition_videos_for_workers,
    resolve_devices,
    run_extraction,
)
from src.v8_gate0.models.compact_mil import (
    CompactSoftmaxMIL,
    attention_entropy,
    count_trainable_params,
)
from src.v8_gate0.train_gate0_mil import (
    assert_disjoint_folds,
    evaluate_gate0,
    make_participant_folds,
    make_synthetic_dryrun_bags,
)


def _write_synthetic_video(path: Path, num_frames: int = 40, fps: float = 2.0, width: int = 320, height: int = 240) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path}")
    rng = np.random.default_rng(7)
    for i in range(num_frames):
        frame = np.full((height, width, 3), (i * 5) % 255, dtype=np.uint8)
        frame[:, :, 1] = rng.integers(0, 255, size=(height, width), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _write_mock_xlsx(path: Path, headers: list[str], rows: list[list[str | int | float]]) -> None:
    """Create a minimal valid .xlsx workbook using only stdlib zipfile + XML."""

    def _cell_xml(col_idx: int, row_idx: int, val: str | int | float) -> str:
        col_letter = chr(ord("A") + col_idx)
        ref = f"{col_letter}{row_idx}"
        if isinstance(val, (int, float)):
            return f'<c r="{ref}"><v>{val}</v></c>'
        esc = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return f'<c r="{ref}" t="inlineStr"><is><t>{esc}</t></is></c>'

    all_rows = [headers, *rows]
    sheet_rows = []
    for r_idx, row in enumerate(all_rows, start=1):
        cells = "".join(_cell_xml(c_idx, r_idx, v) for c_idx, v in enumerate(row))
        sheet_rows.append(f'<row r="{r_idx}">{cells}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Ratings" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '</Types>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


class TestGate0Pipeline(unittest.TestCase):
    def test_participant_disjoint_folds(self) -> None:
        bags, _ = make_synthetic_dryrun_bags(n_students=12, seed=42)
        fold_map = make_participant_folds([b.participant_id for b in bags], n_folds=4, seed=42)
        assert_disjoint_folds(bags, fold_map)
        for fold in range(4):
            tr = {b.participant_id for b in bags if fold_map[b.participant_id] != fold}
            te = {b.participant_id for b in bags if fold_map[b.participant_id] == fold}
            self.assertEqual(tr & te, set())
            self.assertEqual(len(te), 3)

    def test_window_bounds_and_clip_shapes(self) -> None:
        # Short clip (< 16 s) is never dropped
        short = compute_window_bounds(10.0)
        self.assertEqual(short.shape, (1, 2))
        np.testing.assert_allclose(short, [[0.0, 10.0]])

        # Exact 16 s clip
        exact = compute_window_bounds(16.0)
        self.assertEqual(exact.shape, (1, 2))

        # 20 s clip -> [0, 16] and tail [4, 20]
        tail = compute_window_bounds(20.0)
        self.assertEqual(tail.shape, (2, 2))
        np.testing.assert_allclose(tail, [[0.0, 16.0], [4.0, 20.0]])

        # Real decode returns exact [16, 3, 224, 224] NCTHW shape and zero PNG writes
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vid = tmp_path / "sample.avi"
            _write_synthetic_video(vid, num_frames=40, fps=2.0)  # 20 s
            clips, bounds, dur = decode_video_windows(vid)
            self.assertAlmostEqual(dur, 20.0, delta=0.5)
            self.assertEqual(len(clips), len(bounds))
            ncthw = clips_to_ncthw(clips)
            self.assertEqual(ncthw.shape, (len(bounds), WINDOW_FRAMES, 3, CROP_SIZE, CROP_SIZE))
            self.assertEqual(list(tmp_path.rglob("*.png")), [])
            self.assertEqual(list(tmp_path.rglob("*.jpg")), [])

    def test_compact_mil_params_and_softmax_invariants(self) -> None:
        model = CompactSoftmaxMIL(in_dim=1024, proj_dim=24, num_rubrics=9, dropout=0.3)
        n_params = count_trainable_params(model)
        self.assertGreaterEqual(n_params, 10_000)
        self.assertLessEqual(n_params, 30_000)

        with self.assertRaises(ValueError):
            CompactSoftmaxMIL(in_dim=1024, proj_dim=65, num_rubrics=9)

        x = torch.randn(4, 7, 1024)
        mask = torch.tensor([
            [True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True],
            [True, False, False, False, False, False, False],
            [True, True, True, True, True, False, False],
        ])
        model.eval()
        with torch.inference_mode():
            preds, attn = model(x, mask)
        self.assertEqual(preds.shape, (4, 9))
        self.assertEqual(attn.shape, (4, 9, 7))
        sums = attn.sum(dim=-1)
        self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))
        # Padded positions must receive exactly zero weight
        self.assertTrue((attn.masked_select(~mask[:, None, :]) == 0.0).all())
        ent = attention_entropy(attn, mask)
        self.assertEqual(ent.shape, (9,))
        self.assertTrue(torch.isfinite(ent).all())

    def test_device_sharding_and_single_tar_packaging(self) -> None:
        self.assertEqual(resolve_devices(None, cuda_count=2), ["cuda:0", "cuda:1"])
        self.assertEqual(resolve_devices(None, cuda_count=1), ["cuda:0"])
        self.assertEqual(resolve_devices(None, cuda_count=0), ["cpu"])
        self.assertEqual(resolve_devices(1, cuda_count=2), ["cuda:0"])
        self.assertEqual(resolve_devices(0, cuda_count=2), ["cpu"])

        items = [VideoItem(f"v{i}", f"/tmp/v{i}.mp4") for i in range(5)]
        sharded = partition_videos_for_workers(items, 2)
        self.assertEqual([x.video_id for x in sharded[0]], ["v0", "v2", "v4"])
        self.assertEqual([x.video_id for x in sharded[1]], ["v1", "v3"])

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            vdir = root / "videos"
            vdir.mkdir()
            _write_synthetic_video(vdir / "A01.avi", num_frames=40, fps=2.0)
            _write_synthetic_video(vdir / "A02.avi", num_frames=24, fps=2.0)

            tmp_shards = root / "tmp_shards"
            out_tar = root / "working" / "aixsuture_surgmotion_global.tar"
            tar_path = run_extraction(
                dataset="aixsuture",
                video_dir=vdir,
                manifest_csv=None,
                lasana_root=None,
                task="BalloonResection",
                camera="left",
                ckpt_path=None,
                upstream_dir=root / "upstream",
                tmp_dir=tmp_shards,
                out_tar=out_tar,
                num_gpus=1,
                max_videos=2,
                mock_backbone=True,
                seed=42,
            )
            self.assertTrue(tar_path.is_file())
            # Zero PNG/JPG writes anywhere in root
            self.assertEqual(list(root.rglob("*.png")), [])
            self.assertEqual(list(root.rglob("*.jpg")), [])

            with tarfile.open(tar_path, "r") as tar:
                names = set(tar.getnames())
                self.assertIn("index.json", names)
                self.assertIn("A01.npz", names)
                self.assertIn("A02.npz", names)
                import io

                raw = tar.extractfile("A01.npz").read()
                with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                    self.assertEqual(d["features"].dtype, np.float16)
                    self.assertEqual(d["features"].shape[1], FEATURE_DIM)
                    self.assertEqual(d["window_bounds"].dtype, np.float32)

    def test_phase0_audit_aixsuture(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "archive" / "Package 01"
            pkg.mkdir(parents=True)
            headers = [
                "STUDENT", "GROUP", "TIME", "SUTURES", "INVESTIGATOR", "VIDEO",
                "OSATS_RESPECT", "OSATS_MOTION", "OSATS_INSTRUMENT", "OSATS_SUTURE",
                "OSATS_FLOW", "OSATS_KNOWLEDGE", "OSATS_PERFORMANCE", "OSATS_FINAL_QUALITY",
                "GLOBA_RATING_SCORE",
            ]
            rows = []
            for s in range(1, 5):
                for sess, boost in (("pre", 0), ("post", 1)):
                    vid = f"S{s:02d}_{sess}"
                    (pkg / f"{vid}.mp4").write_bytes(b"mock")
                    for rater, offset in (("A", -0.5), ("B", 0.5), ("C", 0.0)):
                        base = 2.0 + 0.5 * s + boost + offset
                        scores = [max(1.0, min(5.0, base))] * 8
                        grs_val = sum(scores)
                        rows.append([f"S{s:02d}", 1, sess, 2 * s + boost, rater, vid, *scores, grs_val])
            xlsx = root / "OSATS.xlsx"
            _write_mock_xlsx(xlsx, headers, rows)
            out_json = root / "phase0_aixsuture_audit.json"
            out_csv = root / "aixsuture_manifest.csv"

            report = run_audit(xlsx, root / "archive", out_json, out_manifest=out_csv)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_csv.is_file())
            self.assertEqual(len(report["criterion_columns"]), 8)
            self.assertNotIn("SUTURES", report["criterion_columns"])
            self.assertNotIn("GLOBA_RATING_SCORE", report["criterion_columns"])
            self.assertEqual(report["check_1_student_pairing"]["total_videos_in_excel"], 8)
            self.assertEqual(report["check_1_student_pairing"]["unique_student_ids"], 4)
            self.assertEqual(report["check_1_student_pairing"]["students_with_2_videos_paired"], 4)
            self.assertEqual(report["check_1_student_pairing"]["videos_matched_in_archive"], 8)
            self.assertTrue(report["check_2_rater_completeness_and_icc"]["all_videos_have_3_raters"])
            self.assertEqual(report["check_2_rater_completeness_and_icc"]["raters_found"], ["A", "B", "C"])
            self.assertIsNotNone(report["check_2_rater_completeness_and_icc"]["icc_and_ceilings"]["grs"]["icc3k_consistency"])
            self.assertLess(report["check_2_rater_completeness_and_icc"]["first_minus_second_rater_grs_offset"], 0.0)
            self.assertTrue(report["check_3_suture_count"]["suture_count_column_present"])
            self.assertEqual(report["check_3_suture_count"]["suture_count_column_name"], "SUTURES")
            self.assertIsNotNone(report["check_3_suture_count"]["spearman_rho_with_grs"])
            self.assertEqual(report["check_4_archive_type"]["release_type"], "zenodo_v1_raw_videos_only")

            icc = compute_icc3_and_icc2(np.array([[1, 2, 1.5], [2, 3, 2.5], [3, 4, 3.5], [4, 5, 4.5]]))
            self.assertGreater(icc["icc3k_consistency"], 0.99)
            self.assertLess(icc["icc2k_agreement"], icc["icc3k_consistency"])

    def test_train_gate0_dryrun_results(self) -> None:
        bags, target_cols = make_synthetic_dryrun_bags(n_students=12, seed=42)
        results = evaluate_gate0(
            bags,
            target_cols,
            dataset="aixsuture",
            proj_dim=24,
            seeds=(42, 139, 2026),
            candidate_epochs=(5, 10),
            bootstrap_resamples=100,
            dry_run=True,
        )
        self.assertEqual(results["split_scheme"], "participant_disjoint_4fold_nested_cv")
        self.assertEqual(results["n_evaluated_videos"], 24)
        self.assertEqual(results["n_unique_participants"], 12)
        self.assertGreaterEqual(results["trainable_params"], 10_000)
        self.assertLessEqual(results["trainable_params"], 30_000)
        self.assertIn("grs", results["per_criterion"])
        self.assertIn("bootstrap_mil_vs_duration", results["per_criterion"]["grs"])
        self.assertIn("stage0_suture_count_only", results["per_criterion"]["grs"])
        self.assertIsNotNone(results["per_criterion"]["grs"]["mean_attention_entropy_nats"])
        # Confirm valid JSON serializable
        json.dumps(results)


if __name__ == "__main__":
    unittest.main()
