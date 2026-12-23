"""Leak-free Gate 0 training, Stage-0 confound controls & bootstrap evaluation (SPEC 01 Section 2.4)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
import tarfile
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import Tensor
from torch.nn import functional as F

from lasana_skill.evaluation import metrics as eval_metrics_pair
from src.v8_gate0 import seed_everything
from src.v8_gate0.models.compact_mil import (
    CompactSoftmaxMIL,
    attention_entropy,
    count_trainable_params,
)


@dataclass(frozen=True)
class BagSample:
    video_id: str
    participant_id: str
    split: str
    features: np.ndarray  # [T_i, D] float32
    duration_s: float
    targets: np.ndarray  # [R] float32
    suture_count: float | None = None


def make_participant_folds(
    participant_ids: list[str] | np.ndarray,
    n_folds: int = 4,
    seed: int = 42,
) -> dict[str, int]:
    """Assign each unique participant_id to one fold in [0, n_folds-1] (zero leakage)."""
    uniq = sorted(set(str(p) for p in participant_ids))
    if len(uniq) < n_folds:
        raise ValueError(f"Need at least {n_folds} unique participants, got {len(uniq)}")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(uniq).tolist()
    return {pid: idx % n_folds for idx, pid in enumerate(shuffled)}


def assert_disjoint_folds(samples: list[BagSample], fold_map: dict[str, int]) -> None:
    """Assert zero participant_id overlap across any pair of folds."""
    seen: dict[str, int] = {}
    for s in samples:
        f = fold_map[s.participant_id]
        if s.participant_id in seen and seen[s.participant_id] != f:
            raise AssertionError(f"Participant leakage detected for {s.participant_id}")
        seen[s.participant_id] = f


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if y_true.size < 3 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        val = float(spearmanr(y_true, y_pred).statistic)
    return val if np.isfinite(val) else None


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    if y_true.size < 2 or not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        return {"mae": None, "ccc": None, "pearson": None, "spearman": None}
    raw = eval_metrics_pair(y_true, y_pred)
    return {k: (round(float(v), 4) if v is not None and np.isfinite(v) else None) for k, v in raw.items()}


def participant_clustered_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    participant_ids: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
    y_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    """1,000-resample participant-clustered bootstrap 95% CIs for Spearman, MAE, CCC (and optional delta)."""
    rng = np.random.default_rng(seed)
    uniq_p = sorted(set(str(p) for p in participant_ids))
    idx_by_p = {p: np.where(participant_ids == p)[0] for p in uniq_p}
    n_p = len(uniq_p)

    sp_vals, mae_vals, ccc_vals, delta_sp_vals = [], [], [], []
    for _ in range(n_resamples):
        drawn = rng.choice(uniq_p, size=n_p, replace=True)
        idx = np.concatenate([idx_by_p[p] for p in drawn])
        yt, yp = y_true[idx], y_pred[idx]
        m = eval_metrics_pair(yt, yp) if yt.size >= 2 else {"spearman": None, "mae": None, "ccc": None}
        if m["mae"] is not None:
            mae_vals.append(m["mae"])
        if m["ccc"] is not None:
            ccc_vals.append(m["ccc"])
        if m["spearman"] is not None:
            sp_vals.append(m["spearman"])
            if y_ref is not None:
                ref_sp = _safe_spearman(yt, y_ref[idx])
                if ref_sp is not None:
                    delta_sp_vals.append(m["spearman"] - ref_sp)

    def _ci(vals: list[float]) -> list[float] | None:
        if len(vals) < 10:
            return None
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    out: dict[str, Any] = {
        "n_resamples": n_resamples,
        "n_participants": n_p,
        "spearman_ci95": _ci(sp_vals),
        "mae_ci95": _ci(mae_vals),
        "ccc_ci95": _ci(ccc_vals),
    }
    if y_ref is not None:
        out["delta_spearman_vs_ref_ci95"] = _ci(delta_sp_vals)
        if delta_sp_vals:
            arr = np.asarray(delta_sp_vals)
            p_one_sided = float(np.mean(arr <= 0.0))
            out["delta_spearman_p_one_sided"] = round(p_one_sided, 4)
    return out


def _pairwise_rank_loss(preds: Tensor, targets: Tensor) -> Tensor:
    diff_y = targets[:, None, :] - targets[None, :, :]  # [B, B, R]
    diff_p = preds[:, None, :] - preds[None, :, :]
    pair_mask = diff_y > 1e-6
    if not pair_mask.any():
        return preds.new_zeros(())
    return F.softplus(-diff_p[pair_mask]).mean()


def _collate_bags(
    bags: list[BagSample],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    max_t = max(b.features.shape[0] for b in bags)
    dim = bags[0].features.shape[1]
    n_r = bags[0].targets.shape[0]
    x = np.zeros((len(bags), max_t, dim), dtype=np.float32)
    mask = np.zeros((len(bags), max_t), dtype=bool)
    y = np.zeros((len(bags), n_r), dtype=np.float32)
    for i, b in enumerate(bags):
        t = b.features.shape[0]
        x[i, :t] = (b.features - mean) / std
        mask[i, :t] = True
        y[i] = b.targets
    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(y).to(device),
    )


def _inside_fold_feature_stats(train_bags: list[BagSample]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate([b.features for b in train_bags], axis=0).astype(np.float64)
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.maximum(stacked.std(axis=0), 1e-6).astype(np.float32)
    return mean, std


def _inside_fold_target_stats(train_bags: list[BagSample]) -> tuple[np.ndarray, np.ndarray]:
    y = np.stack([b.targets for b in train_bags], axis=0).astype(np.float64)
    mean = y.mean(axis=0).astype(np.float32)
    std = np.maximum(y.std(axis=0), 1e-6).astype(np.float32)
    return mean, std


def _fit_and_predict_mil(
    train_bags: list[BagSample],
    eval_bags: list[BagSample],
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
) -> tuple[np.ndarray, np.ndarray, int]:
    seed_everything(seed)
    mean, std = _inside_fold_feature_stats(train_bags)
    y_mean_np, y_std_np = _inside_fold_target_stats(train_bags)
    y_mean_t = torch.from_numpy(y_mean_np).to(device)
    y_std_t = torch.from_numpy(y_std_np).to(device)

    in_dim = train_bags[0].features.shape[1]
    num_rubrics = train_bags[0].targets.shape[0]
    model = CompactSoftmaxMIL(in_dim=in_dim, proj_dim=proj_dim, num_rubrics=num_rubrics, dropout=dropout).to(device)
    n_params = count_trainable_params(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(train_bags)).tolist()
        for start in range(0, len(order), batch_size):
            batch = [train_bags[i] for i in order[start : start + batch_size]]
            bx, bm, by = _collate_bags(batch, mean, std, device)
            by_norm = (by - y_mean_t) / y_std_t
            optimizer.zero_grad(set_to_none=True)
            preds, _ = model(bx, bm)
            loss = F.smooth_l1_loss(preds, by_norm, beta=0.5)
            if lambda_rank > 0.0:
                loss = loss + lambda_rank * _pairwise_rank_loss(preds, by_norm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        ex, em, _ = _collate_bags(eval_bags, mean, std, device)
        preds_norm, attn_t = model(ex, em)
        preds_t = preds_norm * y_std_t + y_mean_t
        # Verify length-invariant softmax normalization invariant on every eval bag
        sums = attn_t.sum(dim=-1)
        if not torch.allclose(sums, torch.ones_like(sums), atol=1e-5):
            raise AssertionError(f"Softmax attention sum violated: min={sums.min().item()}, max={sums.max().item()}")
        ent = attention_entropy(attn_t, em).cpu().numpy()
        return preds_t.cpu().numpy().astype(np.float64), ent.astype(np.float64), n_params


def _select_epochs_inner_cv(
    outer_train: list[BagSample],
    candidate_epochs: list[int],
    *,
    proj_dim: int,
    lambda_rank: float,
    batch_size: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    seed: int,
    device: torch.device,
) -> int:
    if len(candidate_epochs) == 1:
        return candidate_epochs[0]
    uniq_p = sorted({b.participant_id for b in outer_train})
    n_inner = min(3, len(uniq_p))
    if n_inner < 2:
        return candidate_epochs[len(candidate_epochs) // 2]

    inner_map = make_participant_folds(uniq_p, n_folds=n_inner, seed=seed)
    best_ep = candidate_epochs[0]
    best_mae = float("inf")
    for ep in candidate_epochs:
        ys, ps = [], []
        for f in range(n_inner):
            itr = [b for b in outer_train if inner_map[b.participant_id] != f]
            iva = [b for b in outer_train if inner_map[b.participant_id] == f]
            if not itr or not iva:
                continue
            p_arr, _, _ = _fit_and_predict_mil(
                itr, iva, epochs=ep, proj_dim=proj_dim, lambda_rank=lambda_rank,
                batch_size=batch_size, lr=lr, weight_decay=weight_decay, dropout=dropout,
                seed=seed, device=device,
            )
            ys.append(np.stack([b.targets for b in iva], axis=0))
            ps.append(p_arr)
        if ys:
            mae = float(np.mean(np.abs(np.concatenate(ys) - np.concatenate(ps))))
            if mae < best_mae:
                best_mae = mae
                best_ep = ep
    return best_ep


def _fit_ridge_control(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray
) -> np.ndarray:
    alphas = np.logspace(-3, 3, 25)
    preds = np.zeros((x_te.shape[0], y_tr.shape[1]), dtype=np.float64)
    for r in range(y_tr.shape[1]):
        if np.std(x_tr) < 1e-12 or x_tr.shape[0] < 3:
            preds[:, r] = float(np.mean(y_tr[:, r]))
            continue
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
        reg.fit(x_tr, y_tr[:, r])
        preds[:, r] = reg.predict(x_te)
    return preds


def _load_tar_features(tar_path: Path) -> dict[str, tuple[np.ndarray, float]]:
    if not tar_path.is_file():
        raise FileNotFoundError(f"Features tar not found: {tar_path}")
    out: dict[str, tuple[np.ndarray, float]] = {}
    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".npz"):
                continue
            fobj = tar.extractfile(member)
            if fobj is None:
                continue
            with np.load(io.BytesIO(fobj.read()), allow_pickle=False) as data:
                vid = Path(member.name).stem
                out[vid] = (data["features"].astype(np.float32), float(data["duration_s"]))
    return out


def _build_real_bags(
    dataset: str,
    tar_path: Path,
    manifest_csv: Path,
) -> tuple[list[BagSample], list[str]]:
    feats_by_id = _load_tar_features(tar_path)
    df = pd.read_csv(manifest_csv)
    id_col = "video_id" if "video_id" in df.columns else "recording_id"
    if dataset == "lasana":
        target_cols = ["score"] if "score" in df.columns else ["grs"]
        part_col = "participant_id" if "participant_id" in df.columns else id_col
    else:
        meta_skip = {id_col, "student_id", "participant_id", "session", "group", "time", "n_raters", "video_path", "split", "suture_count", "duration_s"}
        target_cols = [c for c in df.columns if c not in meta_skip and pd.to_numeric(df[c], errors="coerce").notna().all()]
        part_col = "student_id" if "student_id" in df.columns else id_col

    bags: list[BagSample] = []
    for row in df.itertuples(index=False):
        vid = str(getattr(row, id_col))
        if vid not in feats_by_id:
            continue
        f_arr, dur_s = feats_by_id[vid]
        targets = np.array([float(getattr(row, c)) for c in target_cols], dtype=np.float32)
        s_cnt = float(getattr(row, "suture_count")) if "suture_count" in df.columns and pd.notna(getattr(row, "suture_count")) else None
        bags.append(
            BagSample(
                video_id=vid,
                participant_id=str(getattr(row, part_col)),
                split=str(getattr(row, "split", "all")).lower(),
                features=f_arr,
                duration_s=dur_s,
                targets=targets,
                suture_count=s_cnt,
            )
        )
    if not bags:
        raise RuntimeError(f"Zero aligned videos between {tar_path} and {manifest_csv}")
    return bags, target_cols


def make_synthetic_dryrun_bags(
    n_students: int = 12,
    in_dim: int = 1024,
    num_rubrics: int = 9,
    seed: int = 42,
) -> tuple[list[BagSample], list[str]]:
    """Create 24 synthetic videos across 12 student IDs (pre/post paired) for dry-run verification."""
    rng = np.random.default_rng(seed)
    signal_dir = rng.normal(0.0, 1.0, size=(in_dim,)).astype(np.float32)
    signal_dir /= np.linalg.norm(signal_dir) + 1e-8
    crit_names = [f"osats_{i+1}" for i in range(num_rubrics - 1)] + ["grs"]

    bags: list[BagSample] = []
    for s_idx in range(n_students):
        sid = f"S{s_idx:03d}"
        base_skill = float(rng.uniform(1.5, 4.0))
        for session_idx, session in enumerate(("pre", "post")):
            skill = float(np.clip(base_skill + 0.45 * session_idx + rng.normal(0, 0.25), 1.0, 5.0))
            n_win = int(rng.integers(3, 9))
            feats = rng.normal(0.0, 0.6, size=(n_win, in_dim)).astype(np.float32)
            feats += (skill - 3.0) * 0.5 * signal_dir[None, :]
            rubric_scores = np.clip(skill + rng.normal(0.0, 0.35, size=(num_rubrics - 1,)), 1.0, 5.0)
            grs = float(rubric_scores.sum())
            targets = np.append(rubric_scores, grs).astype(np.float32)
            dur_s = float(16.0 + 8.0 * (n_win - 1))
            suture_count = float(max(1.0, round(2.0 * skill + rng.normal(0.0, 1.0))))
            bags.append(
                BagSample(
                    video_id=f"{sid}_{session}",
                    participant_id=sid,
                    split="all",
                    features=feats,
                    duration_s=dur_s,
                    targets=targets,
                    suture_count=suture_count,
                )
            )
    return bags, crit_names


def evaluate_gate0(
    bags: list[BagSample],
    target_cols: list[str],
    *,
    dataset: str,
    proj_dim: int = 24,
    lambda_rank: float = 0.0,
    batch_size: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.3,
    seeds: tuple[int, ...] = (42, 139, 2026),
    candidate_epochs: tuple[int, ...] = (20, 40, 80, 120),
    bootstrap_resamples: int = 1000,
    audit_json: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_bags = len(bags)
    n_r = len(target_cols)
    y_all = np.stack([b.targets for b in bags], axis=0).astype(np.float64)
    dur_all = np.array([[b.duration_s] for b in bags], dtype=np.float64)
    part_all = np.array([b.participant_id for b in bags])
    has_suture = all(b.suture_count is not None for b in bags)
    sut_all = np.array([[b.suture_count or 0.0] for b in bags], dtype=np.float64) if has_suture else None

    oof_mil = np.zeros((n_bags, n_r), dtype=np.float64)
    oof_dur = np.zeros((n_bags, n_r), dtype=np.float64)
    oof_sut = np.zeros((n_bags, n_r), dtype=np.float64) if has_suture else None
    eval_mask = np.zeros(n_bags, dtype=bool)
    entropies: list[np.ndarray] = []
    chosen_epochs: dict[str, int] = {}
    n_params_reported = 0

    if dataset == "lasana" and not dry_run:
        tr_idx = [i for i, b in enumerate(bags) if b.split == "train"]
        va_idx = [i for i, b in enumerate(bags) if b.split == "val"]
        te_idx = [i for i, b in enumerate(bags) if b.split == "test"]
        if not tr_idx or not va_idx or not te_idx:
            raise ValueError("LASANA Gate 0 requires train, val, and test splits")
        best_ep, best_mae = candidate_epochs[0], float("inf")
        for ep in candidate_epochs:
            p_va, _, _ = _fit_and_predict_mil(
                [bags[i] for i in tr_idx], [bags[i] for i in va_idx],
                epochs=ep, proj_dim=proj_dim, lambda_rank=lambda_rank,
                batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                dropout=dropout, seed=seeds[0], device=device,
            )
            mae = float(np.mean(np.abs(y_all[va_idx] - p_va)))
            if mae < best_mae:
                best_mae, best_ep = mae, ep
        chosen_epochs["train_val"] = best_ep
        trva_idx = tr_idx + va_idx
        seed_preds = []
        for s in seeds:
            p_te, ent, n_params_reported = _fit_and_predict_mil(
                [bags[i] for i in trva_idx], [bags[i] for i in te_idx],
                epochs=best_ep, proj_dim=proj_dim, lambda_rank=lambda_rank,
                batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                dropout=dropout, seed=s, device=device,
            )
            seed_preds.append(p_te)
            entropies.append(ent)
        oof_mil[te_idx] = np.mean(seed_preds, axis=0)
        oof_dur[te_idx] = _fit_ridge_control(dur_all[trva_idx], y_all[trva_idx], dur_all[te_idx])
        if sut_all is not None and oof_sut is not None:
            oof_sut[te_idx] = _fit_ridge_control(sut_all[trva_idx], y_all[trva_idx], sut_all[te_idx])
        eval_mask[te_idx] = True
        split_scheme = "official_user_disjoint_test"
    else:
        n_folds = 4
        fold_map = make_participant_folds(part_all.tolist(), n_folds=n_folds, seed=seeds[0])
        assert_disjoint_folds(bags, fold_map)
        for fold in range(n_folds):
            tr_idx = [i for i, b in enumerate(bags) if fold_map[b.participant_id] != fold]
            te_idx = [i for i, b in enumerate(bags) if fold_map[b.participant_id] == fold]
            tr_parts = {bags[i].participant_id for i in tr_idx}
            te_parts = {bags[i].participant_id for i in te_idx}
            if tr_parts & te_parts:
                raise AssertionError(f"Participant overlap in fold {fold}: {tr_parts & te_parts}")
            tr_bags = [bags[i] for i in tr_idx]
            te_bags = [bags[i] for i in te_idx]
            best_ep = _select_epochs_inner_cv(
                tr_bags, list(candidate_epochs), proj_dim=proj_dim, lambda_rank=lambda_rank,
                batch_size=batch_size, lr=lr, weight_decay=weight_decay, dropout=dropout,
                seed=seeds[0] + fold, device=device,
            )
            chosen_epochs[f"fold_{fold}"] = best_ep
            seed_preds = []
            for s in seeds:
                p_te, ent, n_params_reported = _fit_and_predict_mil(
                    tr_bags, te_bags, epochs=best_ep, proj_dim=proj_dim, lambda_rank=lambda_rank,
                    batch_size=batch_size, lr=lr, weight_decay=weight_decay, dropout=dropout,
                    seed=s + fold * 100, device=device,
                )
                seed_preds.append(p_te)
                entropies.append(ent)
            oof_mil[te_idx] = np.mean(seed_preds, axis=0)
            oof_dur[te_idx] = _fit_ridge_control(dur_all[tr_idx], y_all[tr_idx], dur_all[te_idx])
            if sut_all is not None and oof_sut is not None:
                oof_sut[te_idx] = _fit_ridge_control(sut_all[tr_idx], y_all[tr_idx], sut_all[te_idx])
            eval_mask[te_idx] = True
        split_scheme = "participant_disjoint_4fold_nested_cv"

    y_eval = y_all[eval_mask]
    p_mil = oof_mil[eval_mask]
    p_dur = oof_dur[eval_mask]
    p_sut = oof_sut[eval_mask] if oof_sut is not None else None
    dur_eval = dur_all[eval_mask, 0]
    part_eval = part_all[eval_mask]
    mean_ent = np.mean(np.stack(entropies, axis=0), axis=0)

    per_criterion: dict[str, Any] = {}
    for r, name in enumerate(target_cols):
        mil_m = _compute_metrics(y_eval[:, r], p_mil[:, r])
        dur_m = _compute_metrics(y_eval[:, r], p_dur[:, r])
        res_corr = _safe_spearman(p_mil[:, r], dur_eval)
        entry: dict[str, Any] = {
            "surgmotion_mil": mil_m,
            "stage0_duration_only": dur_m,
            "bootstrap_mil_vs_duration": participant_clustered_bootstrap_ci(
                y_eval[:, r], p_mil[:, r], part_eval,
                n_resamples=bootstrap_resamples, seed=seeds[0] + r, y_ref=p_dur[:, r],
            ),
            "mean_attention_entropy_nats": round(float(mean_ent[r]), 4),
            "abs_rho_pred_vs_duration": round(abs(res_corr), 4) if res_corr is not None else None,
        }
        if p_sut is not None:
            sut_m = _compute_metrics(y_eval[:, r], p_sut[:, r])
            entry["stage0_suture_count_only"] = sut_m
            entry["bootstrap_mil_vs_suture_count"] = participant_clustered_bootstrap_ci(
                y_eval[:, r], p_mil[:, r], part_eval,
                n_resamples=bootstrap_resamples, seed=seeds[0] + 100 + r, y_ref=p_sut[:, r],
            )
        per_criterion[name] = entry

    def _macro(key: str) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for metric_name in ("spearman", "mae", "ccc", "pearson"):
            vals = [per_criterion[c][key][metric_name] for c in target_cols if per_criterion[c][key][metric_name] is not None]
            out[metric_name] = round(float(np.mean(vals)), 4) if vals else None
        return out

    rater_ceilings: dict[str, Any] | None = None
    if audit_json is not None and audit_json.is_file():
        audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
        rater_ceilings = audit_data.get("check_2_rater_completeness_and_icc", {}).get("icc_and_ceilings")

    results: dict[str, Any] = {
        "dataset": dataset,
        "dry_run": dry_run,
        "split_scheme": split_scheme,
        "n_evaluated_videos": int(eval_mask.sum()),
        "n_unique_participants": int(len(set(part_eval.tolist()))),
        "trainable_params": int(n_params_reported),
        "proj_dim": int(proj_dim),
        "seeds": list(seeds),
        "chosen_epochs": chosen_epochs,
        "macro_summary": {
            "surgmotion_mil": _macro("surgmotion_mil"),
            "stage0_duration_only": _macro("stage0_duration_only"),
            **({"stage0_suture_count_only": _macro("stage0_suture_count_only")} if p_sut is not None else {}),
        },
        "per_criterion": per_criterion,
        "rater_icc_ceilings": rater_ceilings,
    }
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate 0 compact Softmax-MIL training and evaluation.")
    parser.add_argument("--dataset", choices=("aixsuture", "lasana"), default="aixsuture")
    parser.add_argument("--features-tar", type=Path, default=None)
    parser.add_argument("--manifest-csv", type=Path, default=None)
    parser.add_argument("--audit-json", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("gate0_results.json"))
    parser.add_argument("--proj-dim", type=int, default=24)
    parser.add_argument("--lambda-rank", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 139, 2026])
    parser.add_argument("--candidate-epochs", type=int, nargs="+", default=[20, 40, 80, 120])
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        bags, target_cols = make_synthetic_dryrun_bags(seed=args.seeds[0])
    else:
        if args.features_tar is None or args.manifest_csv is None:
            raise ValueError("Provide --features-tar and --manifest-csv (or use --dry-run)")
        bags, target_cols = _build_real_bags(args.dataset, args.features_tar, args.manifest_csv)

    results = evaluate_gate0(
        bags,
        target_cols,
        dataset=args.dataset,
        proj_dim=args.proj_dim,
        lambda_rank=args.lambda_rank,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        seeds=tuple(args.seeds),
        candidate_epochs=tuple(args.candidate_epochs),
        bootstrap_resamples=args.bootstrap_resamples,
        audit_json=args.audit_json,
        dry_run=args.dry_run,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Gate 0 results saved to {args.out_json}")
    print(f"  Params={results['trainable_params']} | Split={results['split_scheme']} | N={results['n_evaluated_videos']}")
    print(f"  Macro summary: {json.dumps(results['macro_summary'])}")


if __name__ == "__main__":
    main()
