"""Evaluation metrics, calibration, telescope-screening recall@K, and statistical tests."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def recall_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Fraction of all positive habitable planets captured in top-K ranked candidates."""
    y_true = np.asarray(y_true, dtype=int)
    total_pos = int(y_true.sum())
    if total_pos == 0:
        return float("nan")
    k_eff = min(k, len(y_true))
    top_idx = np.argsort(-np.asarray(y_prob))[:k_eff]
    return float(y_true[top_idx].sum() / total_pos)


def enrichment_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Telescope screening enrichment factor: Precision@K / Base Positive Rate."""
    y_true = np.asarray(y_true, dtype=int)
    base_rate = float(y_true.mean())
    if base_rate <= 0:
        return float("nan")
    k_eff = min(k, len(y_true))
    top_idx = np.argsort(-np.asarray(y_prob))[:k_eff]
    prec_k = float(y_true[top_idx].mean())
    return float(prec_k / base_rate)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select F1-maximizing probability threshold strictly on a validation split."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.sum() == 0:
        return 0.5
    candidates = np.unique(np.concatenate([np.linspace(0.02, 0.98, 97), np.quantile(y_prob, np.linspace(0.8, 0.999, 60))]))
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        preds = (y_prob >= thr).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute comprehensive imbalanced-classification and screening metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    has_both = len(np.unique(y_true)) == 2
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")

    # Top-2% and Top-5% follow-up telescope budgets
    k_2pct = max(1, int(round(0.02 * len(y_true))))
    k_5pct = max(1, int(round(0.05 * len(y_true))))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)) if has_both else float("nan"),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "recall_at_2pct": recall_at_k(y_true, y_prob, k_2pct),
        "recall_at_5pct": recall_at_k(y_true, y_prob, k_5pct),
        "enrichment_at_2pct": enrichment_at_k(y_true, y_prob, k_2pct),
        "threshold": float(threshold),
    }


def compute_esi_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics for continuous Earth Similarity Index (P_ESI)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if mask.sum() < 2:
        return {"esi_rmse": float("nan"), "esi_mae": float("nan"), "esi_spearman": float("nan")}
    yt = yt[mask]
    yp = yp[mask]
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    rho = float(stats.spearmanr(yt, yp).statistic)
    return {"esi_rmse": rmse, "esi_mae": mae, "esi_spearman": rho}


def paired_significance_test(
    baseline: np.ndarray,
    candidate: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Paired statistical comparison (delta, 95% bootstrap CI, t-test, Wilcoxon, win rate)."""
    b = np.asarray(baseline, dtype=np.float64)
    c = np.asarray(candidate, dtype=np.float64)
    mask = np.isfinite(b) & np.isfinite(c)
    b, c = b[mask], c[mask]
    diff = (c - b) if higher_is_better else (b - c)
    n = len(diff)
    if n < 2:
        return {
            "n": int(n),
            "mean_baseline": float(np.mean(b)) if n else float("nan"),
            "mean_candidate": float(np.mean(c)) if n else float("nan"),
            "mean_delta": float(np.mean(diff)) if n else float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_ttest": float("nan"),
            "p_wilcoxon": float("nan"),
            "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum()),
        }

    mean_delta = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    if np.allclose(diff, 0.0):
        p_t = 1.0
        p_w = 1.0
    else:
        p_t = float(stats.ttest_rel(c, b).pvalue)
        nonzero = diff[diff != 0.0]
        if len(nonzero) >= 1:
            p_w = float(stats.wilcoxon(nonzero).pvalue)
        else:
            p_w = 1.0

    return {
        "n": int(n),
        "mean_baseline": float(np.mean(b)),
        "mean_candidate": float(np.mean(c)),
        "mean_delta": mean_delta,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_ttest": p_t,
        "p_wilcoxon": p_w,
        "wins": int((diff > 1e-12).sum()),
        "ties": int((np.abs(diff) <= 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }
