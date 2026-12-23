"""Phase 0 zero-GPU metadata & archive audit for AIxSuture (SPEC 01 Section 2.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
AUX_EXTS = {".json", ".csv", ".npy", ".npz"}
EXPECTED_VIDEOS = 314
EXPECTED_STUDENTS = 157

_COL_RE = re.compile(r"^([A-Za-z]+)")
_OSATS_HINTS = (
    "respect",
    "tissue",
    "time",
    "motion",
    "instrument",
    "handling",
    "suture",
    "flow",
    "knowledge",
    "overall",
    "global",
    "osats",
    "grs",
    "knot",
    "stitch",
    "economy",
    "technique",
    "criterion",
    "item",
    "score",
    "final",
    "product",
)
_NON_CRITERION_RE = re.compile(
    r"(video|clip|file|student|participant|subject|user|id|rater|annotator|evaluator|investigator|"
    r"pre|post|session|timepoint|phase|split|set|package|folder|path|duration|length|"
    r"^group$|^time$|^sutures?$|"
    r"fps|suture_?count|stitch_?count|throughput|comment|note|date|timestamp|grs|total|sum|"
    r"globa_?rating_?score)",
    re.IGNORECASE,
)


def _col_letters_to_idx(ref: str) -> int:
    match = _COL_RE.match(ref)
    if not match:
        return 0
    idx = 0
    for ch in match.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _read_xlsx_stdlib(path: Path) -> dict[str, pd.DataFrame]:
    """Read an .xlsx workbook into DataFrames using only the Python stdlib."""
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    ns_rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    ns_pkg = "{http://schemas.openxmlformats.org/package/2006/relationships}"

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall(f"{ns_main}si"):
                text = "".join(t.text or "" for t in si.iter(f"{ns_main}t"))
                shared_strings.append(text)

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_map: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root.findall(f"{ns_pkg}Relationship"):
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "").lstrip("/")
                if target and not target.startswith("xl/"):
                    target = f"xl/{target}"
                rels_map[rid] = target

        sheets: dict[str, pd.DataFrame] = {}
        for idx, sheet in enumerate(wb_root.iter(f"{ns_main}sheet"), start=1):
            sheet_name = sheet.attrib.get("name", f"Sheet{idx}")
            rid = sheet.attrib.get(f"{ns_rel}id", "")
            target = rels_map.get(rid, f"xl/worksheets/sheet{idx}.xml")
            if target not in names:
                continue
            ws_root = ET.fromstring(zf.read(target))
            rows_raw: list[dict[int, str]] = []
            max_col = 0
            for row_el in ws_root.iter(f"{ns_main}row"):
                row_vals: dict[int, str] = {}
                next_col = 0
                for c_el in row_el.findall(f"{ns_main}c"):
                    ref = c_el.attrib.get("r", "")
                    col_idx = _col_letters_to_idx(ref) if ref else next_col
                    next_col = col_idx + 1
                    cell_type = c_el.attrib.get("t", "")
                    val = ""
                    if cell_type == "inlineStr":
                        val = "".join(t.text or "" for t in c_el.iter(f"{ns_main}t"))
                    else:
                        v_el = c_el.find(f"{ns_main}v")
                        if v_el is not None and v_el.text is not None:
                            raw = v_el.text
                            if cell_type == "s":
                                val = shared_strings[int(raw)]
                            else:
                                val = raw
                    row_vals[col_idx] = val
                    max_col = max(max_col, col_idx + 1)
                if any(v != "" for v in row_vals.values()):
                    rows_raw.append(row_vals)
            if not rows_raw:
                sheets[sheet_name] = pd.DataFrame()
                continue
            grid = [[r.get(c, "") for c in range(max_col)] for r in rows_raw]
            headers = [
                str(h).strip() if str(h).strip() else f"col_{i}"
                for i, h in enumerate(grid[0])
            ]
            # Make duplicate header names unique
            seen_h: dict[str, int] = {}
            uniq_headers: list[str] = []
            for h in headers:
                count = seen_h.get(h, 0)
                seen_h[h] = count + 1
                uniq_headers.append(h if count == 0 else f"{h}_{count}")
            df = pd.DataFrame(grid[1:], columns=uniq_headers)
            sheets[sheet_name] = df
        return sheets


def read_spreadsheet(path: Path) -> dict[str, pd.DataFrame]:
    """Load .csv or .xlsx into a mapping of sheet_name -> DataFrame."""
    if not path.is_file():
        raise FileNotFoundError(f"Spreadsheet not found: {path}")
    if path.suffix.lower() == ".csv":
        return {"Sheet1": pd.read_csv(path)}
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        try:
            import openpyxl  # noqa: F401

            return pd.read_excel(path, sheet_name=None)
        except ImportError:
            return _read_xlsx_stdlib(path)
    raise ValueError(f"Unsupported spreadsheet format: {path.suffix}")


def _find_col(columns: list[str], patterns: tuple[str, ...]) -> str | None:
    for pat in patterns:
        regex = re.compile(pat, re.IGNORECASE)
        for col in columns:
            if regex.search(col):
                return col
    return None


def _normalize_id(val: Any) -> str:
    text = str(val).strip()
    return Path(text).stem if text.lower().endswith(tuple(VIDEO_EXTS)) else text


def _derive_student_id(video_id: str, session_hint: str | None = None) -> str:
    cleaned = re.sub(r"[_\-\s]*(pre|post|t1|t2|before|after|v1|v2)$", "", video_id, flags=re.IGNORECASE)
    if session_hint and cleaned.endswith(session_hint):
        cleaned = cleaned[: -len(session_hint)].rstrip("_- ")
    return cleaned or video_id


def _detect_suture_count_col(df: pd.DataFrame) -> str | None:
    return _find_col(
        list(df.columns),
        (r"^sutures?$", r"suture[_\s-]*count", r"stitch[_\s-]*count", r"num[_\s-]*sutures", r"throughput", r"n[_\s-]*sutures"),
    )


def _detect_criterion_cols(df: pd.DataFrame) -> list[str]:
    candidates: list[str] = []
    for col in df.columns:
        if _NON_CRITERION_RE.search(col):
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().sum() == 0:
            continue
        if any(hint in col.lower() for hint in _OSATS_HINTS):
            candidates.append(col)
    if not candidates:
        for col in df.columns:
            if _NON_CRITERION_RE.search(col):
                continue
            series = pd.to_numeric(df[col], errors="coerce")
            if series.notna().sum() > 0:
                valid = series.dropna()
                if valid.min() >= 0 and valid.max() <= 10:
                    candidates.append(col)
    return candidates


def compute_icc3_and_icc2(matrix: np.ndarray) -> dict[str, float | None]:
    """Compute Shrout & Fleiss 3-rater mean ICC(3,k) consistency and ICC(2,k) absolute agreement.

    Args:
        matrix: Array of shape ``[N_targets, k_raters]`` with no NaNs.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
        return {
            "n_complete": int(arr.shape[0]) if arr.ndim == 2 else 0,
            "icc3k_consistency": None,
            "sqrt_icc3k_consistency": None,
            "icc2k_agreement": None,
            "sqrt_icc2k_agreement": None,
        }
    n, k = arr.shape
    grand_mean = arr.mean()
    row_means = arr.mean(axis=1)
    col_means = arr.mean(axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_total = np.sum((arr - grand_mean) ** 2)
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    msr = ss_rows / max(1, n - 1)
    msc = ss_cols / max(1, k - 1)
    mse = ss_err / max(1, (n - 1) * (k - 1))

    icc3k = (msr - mse) / msr if msr > 1e-12 else float("nan")
    denom_2k = msr + (msc - mse) / n
    icc2k = (msr - mse) / denom_2k if denom_2k > 1e-12 else float("nan")

    def _clean(v: float) -> float | None:
        return round(float(v), 4) if np.isfinite(v) else None

    def _ceil(v: float) -> float | None:
        return round(float(np.sqrt(max(0.0, v))), 4) if np.isfinite(v) else None

    return {
        "n_complete": int(n),
        "icc3k_consistency": _clean(icc3k),
        "sqrt_icc3k_consistency": _ceil(icc3k),
        "icc2k_agreement": _clean(icc2k),
        "sqrt_icc2k_agreement": _ceil(icc2k),
    }


def _extract_long_ratings(sheets: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, list[str], str | None]:
    """Normalize workbook layouts into long [video_id, student_id, session, rater, criteria..., grs, suture_count]."""
    # Choose primary sheet or combine rater-named sheets
    rater_sheets = [
        (name, df)
        for name, df in sheets.items()
        if not df.empty and re.search(r"rater\s*[abc123]", name, re.IGNORECASE)
    ]
    frames: list[pd.DataFrame] = []
    if len(rater_sheets) >= 2:
        for name, df in rater_sheets:
            copy = df.copy()
            copy["__rater__"] = name.strip()
            frames.append(copy)
        raw = pd.concat(frames, ignore_index=True)
    else:
        raw = max(sheets.values(), key=lambda d: (len(d), len(d.columns))).copy()

    cols = list(raw.columns)
    video_col = _find_col(cols, (r"^video", r"clip", r"file", r"recording", r"^id$"))
    if video_col is None:
        raise ValueError(f"Could not locate video ID column in AIxSuture sheet. Columns: {cols}")
    student_col = _find_col(cols, (r"student", r"participant", r"subject", r"user", r"trainee"))
    session_col = _find_col(cols, (r"session", r"timepoint", r"pre[_\s/]*post", r"stage", r"^time$"))
    rater_col = "__rater__" if "__rater__" in cols else _find_col(cols, (r"^rater", r"annotator", r"evaluator", r"grader", r"investigator"))
    suture_col = _detect_suture_count_col(raw)
    grs_col = _find_col(cols, (r"^grs", r"total[_\s_-]*score", r"sum[_\s_-]*grs", r"global[_\s_-]*rating", r"globa[_\s_-]*rating[_\s_-]*score", r"summed"))

    # Wide rater format fallback: columns like RaterA_Respect, RaterB_Respect, RaterC_Respect
    wide_pat = re.compile(r"^(rater[_\s-]*[abc123])[_\s\-:]+(.+)$", re.IGNORECASE)
    wide_groups: dict[str, dict[str, str]] = {}
    if rater_col is None:
        for col in cols:
            m = wide_pat.match(col)
            if m:
                rname, cname = m.group(1).strip(), m.group(2).strip()
                wide_groups.setdefault(rname, {})[cname] = col

    if wide_groups:
        long_rows: list[pd.DataFrame] = []
        crit_names = sorted({cn for g in wide_groups.values() for cn in g if cn.lower() not in {"grs", "total"}})
        for rname, cmap in sorted(wide_groups.items()):
            sub = pd.DataFrame()
            sub["video_id"] = raw[video_col].map(_normalize_id)
            sub["student_id"] = (
                raw[student_col].astype(str).str.strip()
                if student_col
                else sub["video_id"].map(_derive_student_id)
            )
            sub["session"] = raw[session_col].astype(str).str.strip().str.lower() if session_col else "unknown"
            sub["rater"] = rname
            for cn in crit_names:
                sub[cn] = pd.to_numeric(raw[cmap[cn]], errors="coerce") if cn in cmap else np.nan
            grs_key = next((k for k in cmap if k.lower() in {"grs", "total"}), None)
            if grs_key:
                sub["grs"] = pd.to_numeric(raw[cmap[grs_key]], errors="coerce")
            else:
                sub["grs"] = sub[crit_names].sum(axis=1, min_count=len(crit_names))
            if suture_col:
                sub["suture_count"] = pd.to_numeric(raw[suture_col], errors="coerce")
            long_rows.append(sub)
        return pd.concat(long_rows, ignore_index=True), crit_names, suture_col

    crit_cols = _detect_criterion_cols(raw)
    if grs_col and grs_col in crit_cols:
        crit_cols = [c for c in crit_cols if c != grs_col]

    out = pd.DataFrame()
    out["video_id"] = raw[video_col].map(_normalize_id)
    out = out.loc[raw.index].copy()
    if student_col:
        out["student_id"] = raw[student_col].astype(str).str.strip()
    else:
        sess_vals = raw[session_col].astype(str).str.strip() if session_col else None
        out["student_id"] = [
            _derive_student_id(vid, sess_vals.iloc[i] if sess_vals is not None else None)
            for i, vid in enumerate(out["video_id"])
        ]
    out["session"] = raw[session_col].astype(str).str.strip().str.lower() if session_col else "unknown"
    out["rater"] = raw[rater_col].astype(str).str.strip() if rater_col else "rater_1"
    for col in crit_cols:
        out[col] = pd.to_numeric(raw[col], errors="coerce")
    if grs_col:
        out["grs"] = pd.to_numeric(raw[grs_col], errors="coerce")
    elif crit_cols:
        out["grs"] = out[crit_cols].sum(axis=1, min_count=len(crit_cols))
    else:
        out["grs"] = np.nan
    if suture_col:
        out["suture_count"] = pd.to_numeric(raw[suture_col], errors="coerce")
    out = out[out["video_id"].ne("")].reset_index(drop=True)
    return out, crit_cols, suture_col


def scan_archive(archive_dir: Path | None) -> dict[str, Any]:
    """Scan archive directory for videos and auxiliary trajectory/mask files."""
    if archive_dir is None or not archive_dir.is_dir():
        return {
            "archive_dir": str(archive_dir) if archive_dir else None,
            "exists": False,
            "video_count": 0,
            "video_paths_by_id": {},
            "aux_files": [],
            "release_type": "unknown",
        }
    videos: dict[str, str] = {}
    aux_files: list[str] = []
    for path in sorted(archive_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in VIDEO_EXTS:
            videos[path.stem] = str(path)
        elif ext in AUX_EXTS:
            aux_files.append(str(path.relative_to(archive_dir)))
    return {
        "archive_dir": str(archive_dir),
        "exists": True,
        "video_count": len(videos),
        "video_paths_by_id": videos,
        "aux_file_count": len(aux_files),
        "aux_files": aux_files[:50],
        "release_type": "oss_challenge_with_aux" if aux_files else "zenodo_v1_raw_videos_only",
    }


def run_audit(
    excel_path: Path,
    archive_dir: Path | None,
    out_json: Path,
    out_manifest: Path | None = None,
) -> dict[str, Any]:
    """Run the 4-point Phase 0 AIxSuture audit and save JSON (plus optional manifest CSV)."""
    sheets = read_spreadsheet(excel_path)
    long_df, crit_cols, suture_col = _extract_long_ratings(sheets)
    archive_info = scan_archive(archive_dir)
    videos_by_id: dict[str, str] = archive_info.pop("video_paths_by_id")

    # 1. Student IDs & Pre/Post Pairing
    video_table = long_df.groupby("video_id", as_index=False).agg(
        student_id=("student_id", "first"),
        session=("session", "first"),
        n_raters=("rater", "nunique"),
    )
    student_video_counts = video_table.groupby("student_id")["video_id"].nunique()
    student_unique_ids = int(student_video_counts.shape[0])
    paired_students = int((student_video_counts == 2).sum())
    video_conflicts = int((long_df.groupby("video_id")["student_id"].nunique() > 1).sum())
    matched_videos = int(sum(vid in videos_by_id for vid in video_table["video_id"]))

    check1_pairing = {
        "total_videos_in_excel": int(len(video_table)),
        "expected_videos": EXPECTED_VIDEOS,
        "matches_expected_videos": bool(len(video_table) == EXPECTED_VIDEOS),
        "unique_student_ids": student_unique_ids,
        "expected_students": EXPECTED_STUDENTS,
        "matches_expected_students": bool(student_unique_ids == EXPECTED_STUDENTS),
        "students_with_2_videos_paired": paired_students,
        "students_with_other_counts": int((student_video_counts != 2).sum()),
        "video_to_student_conflicts": video_conflicts,
        "videos_matched_in_archive": matched_videos,
    }

    # 2. 3-Rater Completeness, Rater A Offset, and ICC3/ICC2 Ceilings
    raters = sorted(long_df["rater"].dropna().unique().tolist())
    missing_ratings = {
        col: int(long_df[col].isna().sum()) for col in [*crit_cols, "grs"] if col in long_df.columns
    }
    videos_with_3_raters = int((video_table["n_raters"] >= 3).sum())
    per_rater_stats: dict[str, dict[str, float | int | None]] = {}
    for r in raters:
        sub = long_df.loc[long_df["rater"] == r, "grs"].dropna()
        per_rater_stats[r] = {
            "n_ratings": int(len(sub)),
            "grs_mean": round(float(sub.mean()), 4) if len(sub) else None,
            "grs_std": round(float(sub.std(ddof=1)), 4) if len(sub) > 1 else None,
        }
    rater_a_minus_b: float | None = None
    if len(raters) >= 2:
        ma = per_rater_stats[raters[0]]["grs_mean"]
        mb = per_rater_stats[raters[1]]["grs_mean"]
        if ma is not None and mb is not None:
            rater_a_minus_b = round(ma - mb, 4)

    icc_by_target: dict[str, dict[str, float | None]] = {}
    for target in [*crit_cols, "grs"]:
        piv = long_df.pivot_table(index="video_id", columns="rater", values=target, aggfunc="mean")
        complete = piv.dropna(axis=0, how="any")
        icc_by_target[target] = compute_icc3_and_icc2(complete.to_numpy(dtype=np.float64))

    check2_raters = {
        "raters_found": raters,
        "num_raters": len(raters),
        "videos_with_3plus_raters": videos_with_3_raters,
        "all_videos_have_3_raters": bool(videos_with_3_raters == len(video_table)),
        "missing_ratings_by_column": missing_ratings,
        "per_rater_grs_stats": per_rater_stats,
        "first_minus_second_rater_grs_offset": rater_a_minus_b,
        "icc_and_ceilings": icc_by_target,
    }

    # Aggregated video-level mean ratings for suture-count check & manifest export
    agg_cols = [*crit_cols, "grs"] + (["suture_count"] if "suture_count" in long_df.columns else [])
    mean_df = long_df.groupby("video_id", as_index=False)[agg_cols].mean()
    manifest_df = video_table.merge(mean_df, on="video_id", validate="one_to_one")
    manifest_df["video_path"] = manifest_df["video_id"].map(lambda vid: videos_by_id.get(vid, ""))
    manifest_df = manifest_df.sort_values("video_id").reset_index(drop=True)

    # 3. Suture-Count Column Check
    suture_rho: float | None = None
    suture_p: float | None = None
    if "suture_count" in manifest_df.columns:
        valid = manifest_df[["suture_count", "grs"]].dropna()
        if len(valid) >= 3 and valid["suture_count"].nunique() > 1 and valid["grs"].nunique() > 1:
            res = spearmanr(valid["suture_count"], valid["grs"])
            if np.isfinite(res.statistic):
                suture_rho = round(float(res.statistic), 4)
                suture_p = round(float(res.pvalue), 6)
    check3_suture = {
        "suture_count_column_present": bool(suture_col is not None),
        "suture_count_column_name": suture_col,
        "spearman_rho_with_grs": suture_rho,
        "spearman_pvalue": suture_p,
    }

    report: dict[str, Any] = {
        "excel_path": str(excel_path),
        "sheet_names": list(sheets.keys()),
        "criterion_columns": crit_cols,
        "check_1_student_pairing": check1_pairing,
        "check_2_rater_completeness_and_icc": check2_raters,
        "check_3_suture_count": check3_suture,
        "check_4_archive_type": archive_info,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest_df.to_csv(out_manifest, index=False)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0 zero-GPU AIxSuture metadata & archive audit.")
    parser.add_argument("--excel-path", type=Path, required=True, help="Path to AIxSuture OSATS.xlsx or CSV.")
    parser.add_argument("--archive-dir", type=Path, default=None, help="Mounted AIxSuture directory.")
    parser.add_argument("--out-json", type=Path, default=Path("phase0_aixsuture_audit.json"))
    parser.add_argument("--out-manifest", type=Path, default=None, help="Optional output CSV manifest path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = run_audit(args.excel_path, args.archive_dir, args.out_json, args.out_manifest)
    c1 = report["check_1_student_pairing"]
    c2 = report["check_2_rater_completeness_and_icc"]
    c3 = report["check_3_suture_count"]
    c4 = report["check_4_archive_type"]
    print(f"Phase 0 audit saved to {args.out_json}")
    print(f"  [1] Videos={c1['total_videos_in_excel']} | Students={c1['unique_student_ids']} | Paired={c1['students_with_2_videos_paired']} | Matched={c1['videos_matched_in_archive']}")
    print(f"  [2] Raters={c2['raters_found']} | 3+-rater videos={c2['videos_with_3plus_raters']} | Offset={c2['first_minus_second_rater_grs_offset']} | GRS ICC3k={c2['icc_and_ceilings'].get('grs', {}).get('icc3k_consistency')}")
    print(f"  [3] Suture count={c3['suture_count_column_present']} ({c3['suture_count_column_name']}) | rho={c3['spearman_rho_with_grs']}")
    print(f"  [4] Archive type={c4['release_type']} | Videos={c4['video_count']} | Aux files={c4.get('aux_file_count', 0)}")


if __name__ == "__main__":
    main()
