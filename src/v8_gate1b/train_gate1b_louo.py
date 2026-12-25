"""Leak-free 8-fold pooled LOUO evaluation for Gate 1B (JIGSAWS 103 trials).

Implements strict surgeon-disjoint LOUO across all 6 JIGSAWS GRS subscores plus
6-item and 5-item sums (OD-2), comparing:
1. `duration_only` (Stage-0 confound control)
2. `stage1_concepts` (Stage-1 RidgeCV over K=13 noise-verified physical concepts)
3. `surgmotion_global` (Pass-1 global [T, 1024] Softmax-MIL, d=24)
4. `surgmotion_ring_r0` / `surgmotion_ring_r1` / `surgmotion_ring_r2` (Pass-2 [z_ring || (z_ring - z_glob)] MIL)
5. `seq_physics_first_r1` / `seq_physics_first_r2` (Stage-1 frozen + Stage-2 OOF-residual MIL)
6. Visual-first reverse order check bracketing `[R2_phys_min, R2_phys_max]` above Stage-0 `duration_s`.

Automatically emits a `BRANCH_5A_FULL_PATH_A`, `BRANCH_5B_RING_MIL_ONLY`, or
`BRANCH_5C_PATH_B_PIVOT` recommendation matching `docs/master_research_plan_v8_1.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
from src.v8_gate1b import (
    DEFAULT_MIN_DELTA_RHO,
    DEFAULT_ORACLE_FAIL_RHO,
    DEFAULT_ORACLE_PASS_RHO,
    JIGSAWS_ALL_TARGETS,
    JIGSAWS_GRS_COLS,
    TARGET_FPS,
)
from src.v8_gate1b.dvrk_oracle import (
    aggregate_dvrk_oracle,
    evaluate_trial_dvrk_oracle,
    extract_trial_physical_concepts,
)
from src.v8_gate1b.jigsaws_io import JigsawsTrial, load_dvrk_kinematics_76d


def _load_primitives_dict(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}
    out["video_id"] = npz_path.stem
    return out


def _load_pass2_dict(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        return {k: d[k].astype(np.float32) if d[k].dtype == np.float16 else d[k] for k in d.files}


def _build_ring_features(p2: dict[str, Any], radius: int | None) -> np.ndarray:
    z_glob = np.asarray(p2["z_glob"], dtype=np.float32)
    if radius is None:
        return z_glob
    z_ring = np.asarray(p2[f"z_r{radius}"], dtype=np.float32)
    return np.concatenate([z_ring, z_ring - z_glob], axis=-1).astype(np.float32)


def _fit_ridge_with_inner_oof(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    surgeon_tr: np.ndarray,
    x_te: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit RidgeCV on ``x_tr -> y_tr`` and produce strict surgeon-disjoint inner OOF preds."""
    n_tr, n_rubrics = y_tr.shape
    y_oof = np.zeros((n_tr, n_rubrics), dtype=np.float64)
    uniq_s = sorted(set(surgeon_tr.tolist()))
    alphas = np.logspace(-3, 3, 25)

    if len(uniq_s) >= 2:
        for s_val in uniq_s:
            va_mask = surgeon_tr == s_val
            tr_mask = ~va_mask
            for r in range(n_rubrics):
                if int(tr_mask.sum()) < 3 or np.std(x_tr[tr_mask]) < 1e-12:
                    y_oof[va_mask, r] = float(np.mean(y_tr[tr_mask, r])) if tr_mask.any() else 0.0
                    continue
                reg = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
                reg.fit(x_tr[tr_mask], y_tr[tr_mask, r])
                y_oof[va_mask, r] = reg.predict(x_tr[va_mask])
    else:
        y_oof[:] = np.mean(y_tr, axis=0, keepdims=True)

    y_te_pred = _fit_ridge_control(x_tr, y_tr, x_te)
    return y_oof, y_te_pred


def _replace_bag_targets(bags: list[BagSample], new_targets: np.ndarray) -> list[BagSample]:
    return [
        BagSample(
            video_id=b.video_id,
            participant_id=b.participant_id,
            split=b.split,
            features=b.features,
            duration_s=b.duration_s,
            targets=new_targets[i].astype(np.float32),
        )
        for i, b in enumerate(bags)
    ]


def _run_mil_cv_arm(
    train_bags: list[BagSample],
    test_bags: list[BagSample],
    *,
    candidate_epochs: list[int],
    seeds: list[int],
    proj_dim: int,
    lambda_rank: float,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    ep = _select_epochs_inner_cv(
        train_bags,
        candidate_epochs,
        proj_dim=proj_dim,
        lambda_rank=lambda_rank,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        dropout=dropout,
        seed=seeds[0],
        device=device,
    )
    preds_seeds = []
    ents_seeds = []
    n_params = 0
    for s in seeds:
        p_s, e_s, n_params = _fit_and_predict_mil(
            train_bags,
            test_bags,
            epochs=ep,
            proj_dim=proj_dim,
            lambda_rank=lambda_rank,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            seed=s,
            device=device,
        )
        preds_seeds.append(p_s)
        ents_seeds.append(e_s)
    return np.mean(preds_seeds, axis=0), np.mean(ents_seeds, axis=0), ep, n_params


def _inner_visual_oof(
    train_bags: list[BagSample],
    *,
    epochs: int,
    proj_dim: int,
    lambda_rank: float,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Compute inner surgeon-disjoint OOF visual predictions for reverse Visual-First check."""
    y_mat = np.stack([b.targets for b in train_bags], axis=0)
    oof = np.zeros_like(y_mat, dtype=np.float64)
    uniq_s = sorted({b.participant_id for b in train_bags})
    n_inner = min(3, len(uniq_s))
    if n_inner < 2:
        return np.repeat(y_mat.mean(axis=0, keepdims=True), len(train_bags), axis=0)

    inner_map = make_participant_folds(uniq_s, n_folds=n_inner, seed=seed)
    for f in range(n_inner):
        itr = [b for b in train_bags if inner_map[b.participant_id] != f]
        iva_idx = [i for i, b in enumerate(train_bags) if inner_map[b.participant_id] == f]
        iva = [train_bags[i] for i in iva_idx]
        if not itr or not iva:
            continue
        p_va, _, _ = _fit_and_predict_mil(
            itr,
            iva,
            epochs=epochs,
            proj_dim=proj_dim,
            lambda_rank=lambda_rank,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            seed=seed,
            device=device,
        )
        oof[iva_idx] = p_va
    return oof


def _r2_above_baseline(y_true: np.ndarray, y_base: np.ndarray, y_model: np.ndarray) -> float | None:
    sse_base = float(np.sum((y_true - y_base) ** 2))
    if sse_base < 1e-12:
        return None
    sse_mod = float(np.sum((y_true - y_model) ** 2))
    return round(1.0 - sse_mod / sse_base, 4)


def _evaluate_arm_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    surgeons: np.ndarray,
    ref_pred: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    per_target: dict[str, Any] = {}
    sub6_rhos: list[float] = []
    sub6_deltas: list[float] = []
    for r, name in enumerate(JIGSAWS_ALL_TARGETS):
        yt = y_true[:, r]
        yp = y_pred[:, r]
        m = _compute_metrics(yt, yp)
        ref_r = ref_pred[:, r] if ref_pred is not None else None
        ci = participant_clustered_bootstrap_ci(
            yt, yp, surgeons, n_resamples=n_bootstrap, seed=seed + r, y_ref=ref_r
        )
        per_target[name] = {**m, "bootstrap_95ci": ci}
        if r < len(JIGSAWS_GRS_COLS) and m["spearman"] is not None:
            sub6_rhos.append(float(m["spearman"]))
            if ref_r is not None:
                ref_sp = _safe_spearman(yt, ref_r)
                if ref_sp is not None:
                    sub6_deltas.append(float(m["spearman"]) - ref_sp)

    # Pooled mean-6-subscore delta bootstrap (using row-wise mean z-score or grs_total_6).
    total6_idx = JIGSAWS_ALL_TARGETS.index("grs_total_6")
    total6_delta_ci = (
        per_target["grs_total_6"]["bootstrap_95ci"].get("delta_spearman_95ci")
        if ref_pred is not None
        else None
    )
    return {
        "mean_6subscore_spearman": round(float(np.mean(sub6_rhos)), 4) if sub6_rhos else None,
        "mean_6subscore_delta_vs_global": round(float(np.mean(sub6_deltas)), 4) if sub6_deltas else None,
        "grs_total_6_spearman": per_target["grs_total_6"]["spearman"],
        "grs_total_5_spearman": per_target["grs_total_5"]["spearman"],
        "grs_total_6_delta_ci_vs_global": total6_delta_ci,
        "per_target": per_target,
        "_total6_idx": total6_idx,
    }


def decide_gate1b_branch(
    oracle_report: dict[str, Any],
    arms: dict[str, dict[str, Any]],
    *,
    min_delta_rho: float = DEFAULT_MIN_DELTA_RHO,
    oracle_pass_rho: float = DEFAULT_ORACLE_PASS_RHO,
    oracle_fail_rho: float = DEFAULT_ORACLE_FAIL_RHO,
) -> dict[str, Any]:
    """Emit automatic Branch 5A / 5B / 5C verdict per `master_research_plan_v8_1.md`."""
    d_rho = oracle_report.get("primary_speed_median_rho")
    d_p = oracle_report.get("primary_speed_wilcoxon_p")
    oracle_ok = d_rho is not None and d_rho > oracle_pass_rho and (d_p is None or d_p < 0.01)
    oracle_dead = d_rho is not None and d_rho <= oracle_fail_rho

    seq_candidates = [(k, arms[k]) for k in ("seq_physics_first_r1", "seq_physics_first_r2") if k in arms]
    ring_candidates = [(k, arms[k]) for k in ("surgmotion_ring_r1", "surgmotion_ring_r2") if k in arms]

    best_seq_name, best_seq = max(
        seq_candidates,
        key=lambda item: item[1].get("mean_6subscore_delta_vs_global") if item[1].get("mean_6subscore_delta_vs_global") is not None else -9.0,
    ) if seq_candidates else (None, {})
    best_ring_name, best_ring = max(
        ring_candidates,
        key=lambda item: item[1].get("mean_6subscore_delta_vs_global") if item[1].get("mean_6subscore_delta_vs_global") is not None else -9.0,
    ) if ring_candidates else (None, {})

    seq_delta = best_seq.get("mean_6subscore_delta_vs_global")
    seq_ci = best_seq.get("grs_total_6_delta_ci_vs_global")
    ring_delta = best_ring.get("mean_6subscore_delta_vs_global")
    seq_beats = seq_delta is not None and seq_delta >= min_delta_rho and (seq_ci is None or seq_ci[0] > 0.0)
    ring_beats = ring_delta is not None and ring_delta >= min_delta_rho

    if oracle_ok and seq_beats:
        branch = "BRANCH_5A_FULL_PATH_A"
        note = "dVRK 3D oracle passed and sequential OOF+ring fusion beat Pass-1 global MIL. Proceed to full AIxSuture + LASANA Pass-2."
    elif (not oracle_dead) and ring_beats:
        branch = "BRANCH_5B_RING_MIL_ONLY"
        note = "Peritool-ring pooling beat Pass-1 global MIL; keep Pass-2 ring pooling and drop/simplify Stage-1 scalar kinematics."
    else:
        branch = "BRANCH_5C_PATH_B_PIVOT"
        note = "dVRK oracle failed or neither ring nor sequential fusion cleared OD-3 delta_rho. Pivot to confound-controlled SurgMotion-only Path B."

    return {
        "branch": branch,
        "oracle_median_rho": d_rho,
        "oracle_wilcoxon_p": d_p,
        "oracle_passed": bool(oracle_ok),
        "oracle_failed": bool(oracle_dead),
        "best_seq_arm": best_seq_name,
        "best_seq_delta_rho": seq_delta,
        "best_seq_grs6_delta_ci": seq_ci,
        "best_ring_arm": best_ring_name,
        "best_ring_delta_rho": ring_delta,
        "min_delta_rho_od3": float(min_delta_rho),
        "note": note,
    }


def run_gate1b_oracle_and_louo(
    trials: list[JigsawsTrial],
    *,
    prim_dir: Path = Path("/tmp/gate1b_primitives"),
    pass2_dir: Path = Path("/tmp/gate1b_pass2"),
    out_json: Path = Path("/kaggle/working/gate1b_oracle_and_louo.json"),
    fps: float = TARGET_FPS,
    min_delta_rho: float = DEFAULT_MIN_DELTA_RHO,
    proj_dim: int = 24,
    candidate_epochs: list[int] | None = None,
    seeds: list[int] | None = None,
    lambda_rank: float = 0.2,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.3,
    n_bootstrap: int = 1000,
    device_str: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Run 76D dVRK 3D oracle + leak-free 8-fold surgeon-disjoint LOUO across all 6 arms."""
    prim_dir = Path(prim_dir)
    pass2_dir = Path(pass2_dir)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    cand_epochs = list(candidate_epochs or [20, 40, 80, 120])
    seed_list = list(seeds or [42, 43, 44])

    paired_trials: list[JigsawsTrial] = []
    prim_map: dict[str, dict[str, Any]] = {}
    p2_map: dict[str, dict[str, Any]] = {}
    oracle_rows: list[dict[str, Any]] = []

    for tr in trials:
        pp = prim_dir / f"{tr.trial_id}.npz"
        p2p = pass2_dir / f"{tr.trial_id}.npz"
        if not pp.is_file() or not p2p.is_file():
            continue
        if not np.isfinite(tr.targets).all():
            continue
        prim = _load_primitives_dict(pp)
        p2 = _load_pass2_dict(p2p)
        paired_trials.append(tr)
        prim_map[tr.trial_id] = prim
        p2_map[tr.trial_id] = p2

        if tr.kinematics_path is not None and tr.kinematics_path.is_file():
            try:
                dvrk = load_dvrk_kinematics_76d(tr.kinematics_path)
                oracle_rows.append(evaluate_trial_dvrk_oracle(prim, dvrk, fps=fps))
            except Exception as exc:
                oracle_rows.append({"trial_id": tr.trial_id, "valid": False, "error": f"{type(exc).__name__}: {exc}"})

    oracle_report = aggregate_dvrk_oracle(oracle_rows)
    preferred_pt = str(oracle_report["preferred_point_source"])

    if len(paired_trials) < 2:
        raise RuntimeError(f"Need >= 2 paired labeled trials for LOUO, found {len(paired_trials)}.")

    # Extract K=13 physical concept vectors using oracle-selected point source (`tip_points` or `centroids`).
    concept_names: list[str] = []
    c_list: list[np.ndarray] = []
    dur_list: list[float] = []
    y_list: list[np.ndarray] = []
    surgeons_list: list[str] = []

    for tr in paired_trials:
        c_vec, c_names = extract_trial_physical_concepts(prim_map[tr.trial_id], point_source=preferred_pt, fps=fps)
        concept_names = c_names
        c_list.append(c_vec)
        dur_list.append(float(p2_map[tr.trial_id]["duration_s"]))
        y_list.append(tr.targets)
        surgeons_list.append(tr.surgeon_id)

    c_mat = np.stack(c_list, axis=0).astype(np.float64)
    dur_mat = np.array(dur_list, dtype=np.float64)[:, None]
    y_mat = np.stack(y_list, axis=0).astype(np.float64)
    surgeons_arr = np.array(surgeons_list)

    uniq_surgeons = sorted(set(surgeons_list))
    fold_map = {sid: idx for idx, sid in enumerate(uniq_surgeons)}
    n_folds = len(uniq_surgeons)

    def _make_bags(radius: int | None) -> list[BagSample]:
        return [
            BagSample(
                video_id=tr.trial_id,
                participant_id=tr.surgeon_id,
                split="louo",
                features=_build_ring_features(p2_map[tr.trial_id], radius),
                duration_s=float(p2_map[tr.trial_id]["duration_s"]),
                targets=tr.targets,
            )
            for tr in paired_trials
        ]

    bags_glob = _make_bags(None)
    bags_r0 = _make_bags(0)
    bags_r1 = _make_bags(1)
    bags_r2 = _make_bags(2)
    assert_disjoint_folds(bags_glob, fold_map)

    n_samples, n_rubrics = y_mat.shape
    arm_preds: dict[str, np.ndarray] = {
        "duration_only": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "stage1_concepts": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "surgmotion_global": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "surgmotion_ring_r0": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "surgmotion_ring_r1": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "surgmotion_ring_r2": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "seq_physics_first_r1": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "seq_physics_first_r2": np.zeros((n_samples, n_rubrics), dtype=np.float64),
        "seq_visual_first_r1": np.zeros((n_samples, n_rubrics), dtype=np.float64),
    }
    entropies_log: dict[str, list[np.ndarray]] = {k: [] for k in ("surgmotion_global", "surgmotion_ring_r1", "surgmotion_ring_r2")}
    epochs_selected: dict[str, list[int]] = {}
    params_by_arm: dict[str, int] = {}

    if n_folds >= 2:
        for f_idx in range(n_folds):
            te_idx = [i for i, s in enumerate(surgeons_list) if fold_map[s] == f_idx]
            tr_idx = [i for i, s in enumerate(surgeons_list) if fold_map[s] != f_idx]
            if not tr_idx or not te_idx:
                continue

            # Stage-0: duration_s only
            arm_preds["duration_only"][te_idx] = _fit_ridge_control(dur_mat[tr_idx], y_mat[tr_idx], dur_mat[te_idx])

            # Stage-1: Physical concepts RidgeCV + strict inner surgeon-disjoint OOF predictions
            y_phys_oof, y_phys_te = _fit_ridge_with_inner_oof(
                c_mat[tr_idx], y_mat[tr_idx], surgeons_arr[tr_idx], c_mat[te_idx], seed=seed + f_idx
            )
            arm_preds["stage1_concepts"][te_idx] = y_phys_te
            e_oof_tr = y_mat[tr_idx] - y_phys_oof

            # Visual-only arms
            for arm_name, bag_set in (
                ("surgmotion_global", bags_glob),
                ("surgmotion_ring_r0", bags_r0),
                ("surgmotion_ring_r1", bags_r1),
                ("surgmotion_ring_r2", bags_r2),
            ):
                tr_b = [bag_set[i] for i in tr_idx]
                te_b = [bag_set[i] for i in te_idx]
                p_te, ent_te, ep, n_p = _run_mil_cv_arm(
                    tr_b, te_b,
                    candidate_epochs=cand_epochs, seeds=seed_list, proj_dim=proj_dim,
                    lambda_rank=lambda_rank, batch_size=batch_size, lr=lr,
                    weight_decay=weight_decay, dropout=dropout, device=device,
                )
                arm_preds[arm_name][te_idx] = p_te
                params_by_arm[arm_name] = n_p
                epochs_selected.setdefault(arm_name, []).append(ep)
                if arm_name in entropies_log:
                    entropies_log[arm_name].append(ent_te)

            # Sequential Physics-First: frozen Stage-1 + Stage-2 Compact Softmax-MIL on OOF residuals
            for r_tag, bag_set in (("seq_physics_first_r1", bags_r1), ("seq_physics_first_r2", bags_r2)):
                tr_res_b = _replace_bag_targets([bag_set[i] for i in tr_idx], e_oof_tr)
                te_b = [bag_set[i] for i in te_idx]
                e_vis_te, _, ep, n_p = _run_mil_cv_arm(
                    tr_res_b, te_b,
                    candidate_epochs=cand_epochs, seeds=seed_list, proj_dim=proj_dim,
                    lambda_rank=lambda_rank, batch_size=batch_size, lr=lr,
                    weight_decay=weight_decay, dropout=dropout, device=device,
                )
                arm_preds[r_tag][te_idx] = y_phys_te + e_vis_te
                params_by_arm[r_tag] = n_p
                epochs_selected.setdefault(r_tag, []).append(ep)

            # Reverse Visual-First order check (brackets [R2_phys_min, R2_phys_max])
            ep_vis_r1 = epochs_selected["surgmotion_ring_r1"][-1]
            y_vis_oof = _inner_visual_oof(
                [bags_r1[i] for i in tr_idx],
                epochs=ep_vis_r1, proj_dim=proj_dim, lambda_rank=lambda_rank,
                batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                dropout=dropout, seed=seed + f_idx, device=device,
            )
            e_vis_first_tr = y_mat[tr_idx] - y_vis_oof
            phys_resid_te = _fit_ridge_control(c_mat[tr_idx], e_vis_first_tr, c_mat[te_idx])
            arm_preds["seq_visual_first_r1"][te_idx] = arm_preds["surgmotion_ring_r1"][te_idx] + phys_resid_te

    ref_glob = arm_preds["surgmotion_global"]
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_name, preds in arm_preds.items():
        summary = _evaluate_arm_summary(
            y_mat,
            preds,
            surgeons_arr,
            ref_pred=None if arm_name == "surgmotion_global" else ref_glob,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        summary.pop("_total6_idx", None)
        if arm_name in params_by_arm:
            summary["trainable_params"] = params_by_arm[arm_name]
        if arm_name in epochs_selected:
            summary["inner_cv_epochs"] = epochs_selected[arm_name]
        if arm_name in entropies_log and entropies_log[arm_name]:
            summary["mean_attention_entropy_nats"] = [
                round(float(v), 4) for v in np.mean(entropies_log[arm_name], axis=0).tolist()
            ]
        arm_summaries[arm_name] = summary

    # Bidirectional R2 attribution above Stage-0 duration_s on grs_total_6
    t6_idx = JIGSAWS_ALL_TARGETS.index("grs_total_6")
    y_t6 = y_mat[:, t6_idx]
    dur_t6 = arm_preds["duration_only"][:, t6_idx]
    r2_phys_first = _r2_above_baseline(y_t6, dur_t6, arm_preds["stage1_concepts"][:, t6_idx])
    r2_vis_only = _r2_above_baseline(y_t6, dur_t6, arm_preds["surgmotion_ring_r1"][:, t6_idx])
    r2_seq_vf = _r2_above_baseline(y_t6, dur_t6, arm_preds["seq_visual_first_r1"][:, t6_idx])
    r2_phys_visual_first = (
        round(r2_seq_vf - r2_vis_only, 4) if (r2_seq_vf is not None and r2_vis_only is not None) else None
    )
    r2_vals = [v for v in (r2_phys_first, r2_phys_visual_first) if v is not None]
    r2_bracket = [min(r2_vals), max(r2_vals)] if r2_vals else None

    verdict = decide_gate1b_branch(oracle_report, arm_summaries, min_delta_rho=min_delta_rho)
    report: dict[str, Any] = {
        "stage": "gate1b_oracle_and_louo",
        "num_trials": len(paired_trials),
        "num_surgeons_louo_folds": n_folds,
        "surgeons": uniq_surgeons,
        "concept_names": concept_names,
        "preferred_point_source": preferred_pt,
        "dvrk_oracle": oracle_report,
        "r2_above_duration_grs6": {
            "physics_first": r2_phys_first,
            "visual_only_r1": r2_vis_only,
            "visual_first_physics_increment": r2_phys_visual_first,
            "bracket_min_max": r2_bracket,
        },
        "arms": arm_summaries,
        "verdict": verdict,
        "od2_both_sums_reported": True,
        "od3_min_delta_rho": float(min_delta_rho),
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[gate1b] branch={verdict['branch']} | oracle_rho={verdict['oracle_median_rho']} | "
        f"seq_delta={verdict['best_seq_delta_rho']} | report={out_json}",
        flush=True,
    )
    return report


__all__ = [
    "decide_gate1b_branch",
    "run_gate1b_oracle_and_louo",
]
