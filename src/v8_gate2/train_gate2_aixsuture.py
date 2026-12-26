"""Leak-free participant-disjoint 4-fold nested CV evaluation for Gate 2 (AIxSuture 314 videos).

Compares on identical participant-disjoint 4-fold CV splits (grouping pre/post clips per STUDENT):
1. `duration_only` (Stage-0 confound control)
2. `sutures_only` (Stage-0 `SUTURES` count control, when present)
3. `surgmotion_global` (`z_glob`, [T, 1024], fixed inside-fold target z-scoring & inner-CV epochs)
4. `surgmotion_ring_r0` (`[z_r0 || (z_r0 - z_glob)]`, [T, 2048])
5. `surgmotion_ring_r1` (`[z_r1 || (z_r1 - z_glob)]`, [T, 2048])
6. `surgmotion_ring_r2` (`[z_r2 || (z_r2 - z_glob)]`, [T, 2048])

Reports per-target MAE, CCC, Pearson, Spearman, 1,000-resample participant-clustered bootstrap
95% CIs (including delta vs. `surgmotion_global`), 3-rater sqrt(ICC3k)/sqrt(ICC2k) ceilings,
and tubelet mask fallback rates for `r0/r1/r2`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.v8_gate0.train_gate0_mil import (
    BagSample,
    _compute_metrics,
    _fit_and_predict_mil,
    _fit_ridge_control,
    _safe_spearman,
    _select_epochs_inner_cv,
    assert_disjoint_folds,
    make_participant_folds,
    participant_clustered_bootstrap_ci,
)


def _load_pass2_shard(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        return {k: d[k].astype(np.float32) if d[k].dtype == np.float16 else d[k] for k in d.files}


def _ring_features(shard: dict[str, Any], radius: int | None) -> np.ndarray:
    z_glob = np.asarray(shard["z_glob"], dtype=np.float32)
    if radius is None:
        return z_glob
    z_ring = np.asarray(shard[f"z_r{radius}"], dtype=np.float32)
    return np.concatenate([z_ring, z_ring - z_glob], axis=-1).astype(np.float32)


def _evaluate_arm_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    student_ids: np.ndarray,
    target_names: list[str],
    osats_names: list[str],
    *,
    y_ref: np.ndarray | None,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    per_target: dict[str, Any] = {}
    osats_rhos: list[float] = []
    delta_osats_rhos: list[float] = []

    for r, tname in enumerate(target_names):
        m = _compute_metrics(y_true[:, r], y_pred[:, r])
        ref_col = y_ref[:, r] if y_ref is not None else None
        ci = participant_clustered_bootstrap_ci(
            y_true[:, r],
            y_pred[:, r],
            student_ids,
            n_resamples=n_bootstrap,
            seed=seed + r,
            y_ref=ref_col,
        )
        m["bootstrap_95ci"] = ci
        per_target[tname] = m
        if tname in osats_names and m["spearman"] is not None:
            osats_rhos.append(float(m["spearman"]))
            if ref_col is not None:
                ref_sp = _safe_spearman(y_true[:, r], ref_col)
                if ref_sp is not None:
                    delta_osats_rhos.append(float(m["spearman"]) - float(ref_sp))

    grs_idx = target_names.index("grs") if "grs" in target_names else None
    grs_sp = per_target["grs"]["spearman"] if grs_idx is not None else None
    delta_grs_sp: float | None = None
    if grs_idx is not None and y_ref is not None and grs_sp is not None:
        ref_grs = _safe_spearman(y_true[:, grs_idx], y_ref[:, grs_idx])
        if ref_grs is not None:
            delta_grs_sp = round(float(grs_sp) - float(ref_grs), 4)

    return {
        "mean_osats_spearman": round(float(np.mean(osats_rhos)), 4) if osats_rhos else None,
        "mean_osats_delta_vs_global": round(float(np.mean(delta_osats_rhos)), 4) if delta_osats_rhos else None,
        "grs_spearman": grs_sp,
        "grs_delta_vs_global": delta_grs_sp,
        "per_target": per_target,
    }


def run_gate2_aixsuture_eval(
    manifest_csv: Path,
    audit_json: Path,
    pass2_dir: Path,
    out_json: Path,
    *,
    n_folds: int = 4,
    candidate_epochs: list[int] | None = None,
    seeds: list[int] | None = None,
    proj_dim: int = 24,
    lambda_rank: float = 0.25,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.3,
    n_bootstrap: int = 1000,
    device_str: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Run participant-disjoint 4-fold nested CV across global and `r0/r1/r2` ring MIL arms."""
    if candidate_epochs is None:
        candidate_epochs = [20, 40, 80, 120]
    if seeds is None:
        seeds = [42, 43, 44]

    audit = json.loads(Path(audit_json).read_text(encoding="utf-8"))
    crit_cols = list(audit["criterion_columns"])
    target_names = [*crit_cols, "grs"]
    icc_map = audit.get("check_2_rater_completeness_and_icc", {}).get("icc_and_ceilings", {})

    manifest_df = pd.read_csv(manifest_csv)
    pass2_dir = Path(pass2_dir)

    records: list[dict[str, Any]] = []
    fb_rows: list[np.ndarray] = []
    for _, row in manifest_df.iterrows():
        vid = str(row["video_id"]).strip()
        shard_path = pass2_dir / f"{vid}.npz"
        if not shard_path.is_file():
            continue
        vals = [float(row[t]) for t in target_names]
        if not np.all(np.isfinite(vals)):
            continue
        shard = _load_pass2_shard(shard_path)
        if "fallback_rates" in shard:
            fb_rows.append(np.asarray(shard["fallback_rates"], dtype=np.float32))
        suture_val: float | None = None
        if "suture_count" in row and pd.notna(row["suture_count"]):
            sv = float(row["suture_count"])
            if np.isfinite(sv):
                suture_val = sv
        records.append(
            {
                "video_id": vid,
                "student_id": str(row["student_id"]).strip(),
                "duration_s": float(shard["duration_s"]),
                "suture_count": suture_val,
                "targets": np.asarray(vals, dtype=np.float32),
                "shard": shard,
            }
        )

    if len(records) < n_folds:
        raise RuntimeError(f"Need at least {n_folds} matched AIxSuture Pass-2 shards, found {len(records)}.")

    uniq_students = sorted({r["student_id"] for r in records})
    eff_folds = min(n_folds, len(uniq_students))
    fold_map = make_participant_folds(uniq_students, n_folds=eff_folds, seed=seed)

    # Verify strict participant-disjoint pairing using BagSample check
    probe_bags = [
        BagSample(
            video_id=r["video_id"],
            participant_id=r["student_id"],
            split="cv",
            features=r["shard"]["z_glob"],
            duration_s=r["duration_s"],
            targets=r["targets"],
            suture_count=r["suture_count"],
        )
        for r in records
    ]
    assert_disjoint_folds(probe_bags, fold_map)

    n = len(records)
    n_t = len(target_names)
    y_true = np.stack([r["targets"] for r in records], axis=0).astype(np.float64)
    student_ids = np.asarray([r["student_id"] for r in records])
    folds_arr = np.asarray([fold_map[r["student_id"]] for r in records], dtype=np.int32)
    durations = np.asarray([[r["duration_s"]] for r in records], dtype=np.float64)
    has_sutures = all(r["suture_count"] is not None for r in records)
    sutures = np.asarray([[r["suture_count"] or 0.0] for r in records], dtype=np.float64) if has_sutures else None

    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    # Stage-0 controls
    oof_dur = np.zeros((n, n_t), dtype=np.float64)
    oof_sut = np.zeros((n, n_t), dtype=np.float64) if sutures is not None else None
    for f in range(eff_folds):
        tr = folds_arr != f
        te = folds_arr == f
        oof_dur[te] = _fit_ridge_control(durations[tr], y_true[tr], durations[te])
        if sutures is not None and oof_sut is not None:
            oof_sut[te] = _fit_ridge_control(sutures[tr], y_true[tr], sutures[te])

    # MIL arms: global + r0 + r1 + r2
    mil_specs: list[tuple[str, int | None]] = [
        ("surgmotion_global", None),
        ("surgmotion_ring_r0", 0),
        ("surgmotion_ring_r1", 1),
        ("surgmotion_ring_r2", 2),
    ]
    oof_preds: dict[str, np.ndarray] = {}
    arm_meta: dict[str, dict[str, Any]] = {}

    for arm_name, radius in mil_specs:
        bags = [
            BagSample(
                video_id=r["video_id"],
                participant_id=r["student_id"],
                split="cv",
                features=_ring_features(r["shard"], radius),
                duration_s=r["duration_s"],
                targets=r["targets"],
                suture_count=r["suture_count"],
            )
            for r in records
        ]
        preds = np.zeros((n, n_t), dtype=np.float64)
        epochs_chosen: list[int] = []
        ents_mean: list[float] = []
        n_params = 0
        for f in range(eff_folds):
            tr_bags = [b for b in bags if fold_map[b.participant_id] != f]
            te_idx = [i for i, b in enumerate(bags) if fold_map[b.participant_id] == f]
            te_bags = [bags[i] for i in te_idx]
            ep = _select_epochs_inner_cv(
                tr_bags,
                candidate_epochs,
                proj_dim=proj_dim,
                lambda_rank=lambda_rank,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                dropout=dropout,
                seed=seed + f,
                device=device,
            )
            epochs_chosen.append(int(ep))
            p_seeds, e_seeds = [], []
            for s in seeds:
                p_s, e_s, n_params = _fit_and_predict_mil(
                    tr_bags,
                    te_bags,
                    epochs=ep,
                    proj_dim=proj_dim,
                    lambda_rank=lambda_rank,
                    batch_size=batch_size,
                    lr=lr,
                    weight_decay=weight_decay,
                    dropout=dropout,
                    seed=s + f * 10,
                    device=device,
                )
                p_seeds.append(p_s)
                e_seeds.append(e_s)
            preds[te_idx] = np.mean(p_seeds, axis=0)
            ents_mean.append(round(float(np.mean(e_seeds)), 4))

        oof_preds[arm_name] = preds
        arm_meta[arm_name] = {
            "trainable_params": int(n_params),
            "inner_cv_epochs": epochs_chosen,
            "mean_attention_entropy_nats": ents_mean,
        }
        print(f"[gate2:eval] finished {arm_name} (params={n_params}, epochs={epochs_chosen})", flush=True)

    y_ref = oof_preds["surgmotion_global"]
    arms_report: dict[str, Any] = {
        "duration_only": _evaluate_arm_predictions(
            y_true, oof_dur, student_ids, target_names, crit_cols, y_ref=y_ref, n_bootstrap=n_bootstrap, seed=seed
        )
    }
    if oof_sut is not None:
        arms_report["sutures_only"] = _evaluate_arm_predictions(
            y_true, oof_sut, student_ids, target_names, crit_cols, y_ref=y_ref, n_bootstrap=n_bootstrap, seed=seed
        )
    for arm_name, _ in mil_specs:
        ref = None if arm_name == "surgmotion_global" else y_ref
        rep = _evaluate_arm_predictions(
            y_true,
            oof_preds[arm_name],
            student_ids,
            target_names,
            crit_cols,
            y_ref=ref,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        rep.update(arm_meta[arm_name])
        arms_report[arm_name] = rep

    # Summary comparison for ring ablations
    ring_names = ["surgmotion_ring_r0", "surgmotion_ring_r1", "surgmotion_ring_r2"]
    best_ring = max(
        ring_names,
        key=lambda k: (arms_report[k]["mean_osats_delta_vs_global"] if arms_report[k]["mean_osats_delta_vs_global"] is not None else -999.0),
    )
    mean_fb = (
        [round(float(x), 4) for x in np.mean(np.stack(fb_rows, axis=0), axis=0)]
        if fb_rows
        else [None, None, None]
    )

    result: dict[str, Any] = {
        "stage": "gate2_aixsuture_eval",
        "num_videos": int(n),
        "num_students": int(len(uniq_students)),
        "num_folds": int(eff_folds),
        "target_names": target_names,
        "osats_criteria": crit_cols,
        "icc_and_ceilings": {t: icc_map.get(t) for t in target_names},
        "mean_mask_fallback_rates_r0_r1_r2": {
            "r0": mean_fb[0],
            "r1": mean_fb[1],
            "r2": mean_fb[2],
        },
        "arms": arms_report,
        "summary": {
            "global_mean_osats_spearman": arms_report["surgmotion_global"]["mean_osats_spearman"],
            "global_grs_spearman": arms_report["surgmotion_global"]["grs_spearman"],
            "best_ring_arm": best_ring,
            "best_ring_mean_osats_spearman": arms_report[best_ring]["mean_osats_spearman"],
            "best_ring_delta_mean_osats_rho": arms_report[best_ring]["mean_osats_delta_vs_global"],
            "best_ring_grs_spearman": arms_report[best_ring]["grs_spearman"],
            "best_ring_delta_grs_rho": arms_report[best_ring]["grs_delta_vs_global"],
            "r1_beats_global_osats": bool((arms_report["surgmotion_ring_r1"]["mean_osats_delta_vs_global"] or 0.0) > 0.0),
            "r2_beats_global_osats": bool((arms_report["surgmotion_ring_r2"]["mean_osats_delta_vs_global"] or 0.0) > 0.0),
        },
    }

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[gate2:eval] SAVED {out_json} | global_osats={result['summary']['global_mean_osats_spearman']} | "
        f"best_ring={best_ring} (delta={result['summary']['best_ring_delta_mean_osats_rho']})",
        flush=True,
    )
    return result


__all__ = ["run_gate2_aixsuture_eval"]
