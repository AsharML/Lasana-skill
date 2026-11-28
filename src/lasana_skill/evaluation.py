"""Metrics for recording-level skill regression on the original GRS scale."""

import warnings

import numpy as np
from scipy.stats import ConstantInputWarning, pearsonr, spearmanr


def ccc(scores, predictions) -> float:
    y, p = np.asarray(scores, dtype=float), np.asarray(predictions, dtype=float)
    mean_gap = y.mean() - p.mean()
    denominator = y.var() + p.var() + mean_gap**2
    if denominator == 0:
        return float("nan")
    covariance = ((y - y.mean()) * (p - p.mean())).mean()
    return float(2 * covariance / denominator)


def metrics(scores, predictions) -> dict:
    y, p = np.asarray(scores, dtype=float), np.asarray(predictions, dtype=float)
    if y.shape != p.shape or y.size < 2 or not np.isfinite([y, p]).all():
        raise ValueError("Metrics require two aligned, finite vectors with at least two scores")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        values = {
            "mae": float(np.mean(np.abs(y - p))),
            "ccc": ccc(y, p),
            "pearson": float(pearsonr(y, p).statistic),
            "spearman": float(spearmanr(y, p).statistic),
        }
    return {key: value if np.isfinite(value) else None for key, value in values.items()}
