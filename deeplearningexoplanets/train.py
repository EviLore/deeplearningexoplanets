"""Training, leak-free system-grouped CV, temporal holdout, and candidate screening."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

from deeplearningexoplanets.features import FeatureTier, FoldPreprocessor
from deeplearningexoplanets.metrics import (
    compute_binary_metrics,
    compute_esi_metrics,
    find_optimal_f1_threshold,
)
from deeplearningexoplanets.models import (
    FTTransformer,
    HabitabilityLoss,
    LossConfig,
    OriginalNotebookMLP,
    PlattCalibrator,
    TabResNet,
    set_seed,
)

ModelKind = Literal[
    "original_mlp",
    "tab_resnet",
    "ft_transformer",
    "logreg",
    "random_forest",
    "hist_gbdt",
]


@dataclass
class ExperimentSpec:
    """Declarative specification for an ablation variant."""

    name: str
    model_kind: ModelKind
    feature_tier: FeatureTier
    scaler_type: Literal["standard", "robust"] = "robust"
    imputer_strategy: Literal["mean", "median"] = "median"
    clip_value: float | None = 10.0
    # Neural training hyperparameters
    epochs: int = 80
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    patience: int = 15
    d_model: int = 128
    n_blocks: int = 3
    dropout: float = 0.20
    loss_cfg: LossConfig | None = None
    select_by: Literal["val_loss", "val_pr_auc"] = "val_pr_auc"
    calibrate: bool = True
    tune_threshold: bool = True
    # Legacy notebook bug simulation flags (only used for v0 audit)
    restore_best_weights: bool = True
    drop_missing_rows_in_train: bool = False


def _build_torch_model(spec: ExperimentSpec, in_features: int) -> torch.nn.Module:
    if spec.model_kind == "original_mlp":
        return OriginalNotebookMLP(in_features=in_features)
    if spec.model_kind == "tab_resnet":
        return TabResNet(
            in_features=in_features,
            d_model=spec.d_model,
            n_blocks=spec.n_blocks,
            dropout=spec.dropout,
        )
    if spec.model_kind == "ft_transformer":
        return FTTransformer(
            in_features=in_features,
            d_token=spec.d_model,
            n_layers=spec.n_blocks,
            n_heads=4,
            dropout=spec.dropout,
        )
    raise ValueError(f"Not a PyTorch model kind: {spec.model_kind!r}")


def _inner_train_val_split(df_train: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """System-grouped inner 80/20 split for early stopping, calibration, and threshold selection."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    y = df_train["y_habitable"].to_numpy(dtype=int)
    groups = df_train["hostname"].fillna("unknown").astype(str).to_numpy()
    best_split = None
    best_pos_diff = 1e9
    target_pos = max(1, int(round(0.2 * y.sum())))
    for tr_idx, va_idx in sgkf.split(df_train, y, groups):
        pos = int(y[va_idx].sum())
        if pos >= 2 and abs(pos - target_pos) < best_pos_diff:
            best_pos_diff = abs(pos - target_pos)
            best_split = (tr_idx, va_idx)
    if best_split is None:
        best_split = next(sgkf.split(df_train, y, groups))
    return best_split


def _extract_targets(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "y_hab": np.array(df["y_habitable"].to_numpy(dtype=np.float32), copy=True),
        "y_hab3": np.array(df["y_habitable_3class"].to_numpy(dtype=np.int64), copy=True),
        "y_esi": np.array(df["y_esi"].to_numpy(dtype=np.float32), copy=True),
        "y_hz": np.array(
            np.stack(
                [
                    df["y_habzone_opt"].to_numpy(dtype=np.float32),
                    df["y_habzone_con"].to_numpy(dtype=np.float32),
                ],
                axis=1,
            ),
            copy=True,
        ),
    }


@dataclass
class FoldPrediction:
    """Outputs of fitting and evaluating a single model on one fold."""

    probs: np.ndarray
    logits: np.ndarray
    esi_pred: np.ndarray | None
    threshold: float
    val_pr_auc: float
    metrics: dict[str, float]


def fit_and_predict_fold(
    spec: ExperimentSpec,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    seed: int = 42,
    device: str = "cpu",
) -> FoldPrediction:
    """Fit a single model strictly inside df_train and predict on untouched df_test."""
    set_seed(seed)

    # Optional legacy dropna simulation (drops rows with any NaN in raw features)
    if spec.drop_missing_rows_in_train:
        from deeplearningexoplanets.features import extract_feature_frame

        raw_tr = extract_feature_frame(df_train, spec.feature_tier)
        valid_tr = raw_tr.notna().all(axis=1).to_numpy()
        if df_train.loc[valid_tr, "y_habitable"].sum() >= 2:
            df_train_eff = df_train.loc[valid_tr].reset_index(drop=True)
        else:
            df_train_eff = df_train.reset_index(drop=True)
    else:
        df_train_eff = df_train.reset_index(drop=True)

    tr_idx, va_idx = _inner_train_val_split(df_train_eff, seed=seed + 1000)
    df_tr = df_train_eff.iloc[tr_idx].reset_index(drop=True)
    df_va = df_train_eff.iloc[va_idx].reset_index(drop=True)

    prep = FoldPreprocessor(
        tier=spec.feature_tier,
        scaler_type=spec.scaler_type,
        imputer_strategy=spec.imputer_strategy,
        clip_value=spec.clip_value,
    )
    X_tr = prep.fit_transform(df_tr)
    X_va = prep.transform(df_va)
    X_te = prep.transform(df_test)

    t_tr = _extract_targets(df_tr)
    t_va = _extract_targets(df_va)
    y_te = df_test["y_habitable"].to_numpy(dtype=int)

    # --- Classical / GBDT branch ---
    if spec.model_kind in ("logreg", "random_forest", "hist_gbdt"):
        if spec.model_kind == "logreg":
            clf = LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            )
            clf.fit(X_tr, t_tr["y_hab"].astype(int))
            va_prob = clf.predict_proba(X_va)[:, 1]
            te_prob = clf.predict_proba(X_te)[:, 1]
        elif spec.model_kind == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=400,
                max_depth=10,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )
            clf.fit(X_tr, t_tr["y_hab"].astype(int))
            va_prob = clf.predict_proba(X_va)[:, 1]
            te_prob = clf.predict_proba(X_te)[:, 1]
        else:
            # HistGradientBoosting handles NaNs natively; we pass the clean fold-transformed matrix
            # with balanced sample weights
            pos = max(1.0, float(t_tr["y_hab"].sum()))
            neg = max(1.0, float(len(t_tr["y_hab"]) - pos))
            sw = np.where(t_tr["y_hab"] > 0.5, min(20.0, neg / pos), 1.0)
            clf = HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.04,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=None,
                random_state=seed,
            )
            clf.fit(X_tr, t_tr["y_hab"].astype(int), sample_weight=sw)
            va_prob = clf.predict_proba(X_va)[:, 1]
            te_prob = clf.predict_proba(X_te)[:, 1]

        eps = 1e-6
        va_logits = np.log(np.clip(va_prob, eps, 1 - eps) / np.clip(1 - va_prob, eps, 1 - eps))
        te_logits = np.log(np.clip(te_prob, eps, 1 - eps) / np.clip(1 - te_prob, eps, 1 - eps))
        if spec.calibrate:
            cal = PlattCalibrator().fit(va_logits, t_va["y_hab"])
            va_prob = cal.predict_proba(va_logits)
            te_prob = cal.predict_proba(te_logits)

        thr = find_optimal_f1_threshold(t_va["y_hab"], va_prob) if spec.tune_threshold else 0.5
        val_m = compute_binary_metrics(t_va["y_hab"], va_prob, threshold=thr)
        te_m = compute_binary_metrics(y_te, te_prob, threshold=thr)
        return FoldPrediction(
            probs=te_prob,
            logits=te_logits,
            esi_pred=None,
            threshold=thr,
            val_pr_auc=val_m["pr_auc"],
            metrics=te_m,
        )

    # --- PyTorch Deep Learning branch ---
    dev = torch.device(device)
    model = _build_torch_model(spec, in_features=X_tr.shape[1]).to(dev)
    loss_cfg = spec.loss_cfg or LossConfig(use_focal=False, pos_weight=1.0, multitask=False)
    criterion = HabitabilityLoss(loss_cfg)

    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=spec.epochs, eta_min=spec.lr * 0.05)

    ds_tr = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(t_tr["y_hab"]),
        torch.from_numpy(t_tr["y_hab3"]),
        torch.from_numpy(t_tr["y_esi"]),
        torch.from_numpy(t_tr["y_hz"]),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=spec.batch_size, shuffle=True, drop_last=False, generator=g)

    X_va_t = torch.from_numpy(X_va).to(dev)
    y_va_t = torch.from_numpy(t_va["y_hab"]).to(dev)
    y_va3_t = torch.from_numpy(t_va["y_hab3"]).to(dev)
    y_va_esi_t = torch.from_numpy(t_va["y_esi"]).to(dev)
    y_va_hz_t = torch.from_numpy(t_va["y_hz"]).to(dev)

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for _epoch in range(spec.epochs):
        model.train()
        for bx, by_hab, by_hab3, by_esi, by_hz in loader:
            if bx.size(0) < 2 and spec.model_kind == "original_mlp":
                continue  # BatchNorm1d requires batch >= 2
            bx = bx.to(dev)
            by_hab = by_hab.to(dev)
            by_hab3 = by_hab3.to(dev)
            by_esi = by_esi.to(dev)
            by_hz = by_hz.to(dev)

            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by_hab, by_hab3, by_esi, by_hz)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_out = model(X_va_t)
            va_loss = float(criterion(va_out, y_va_t, y_va3_t, y_va_esi_t, y_va_hz_t).item())
            va_logits_ep = va_out["hab_logit"].detach().cpu().numpy()
            va_probs_ep = 1.0 / (1.0 + np.exp(-np.clip(va_logits_ep, -30.0, 30.0)))
            va_pr = compute_binary_metrics(t_va["y_hab"], va_probs_ep)["pr_auc"]

        score = -va_loss if spec.select_by == "val_loss" else (va_pr - 0.05 * va_loss)
        if score > best_score + 1e-6:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= spec.patience:
                break

    if spec.restore_best_weights:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        va_out = model(X_va_t)
        te_out = model(torch.from_numpy(X_te).to(dev))
        va_logits = va_out["hab_logit"].detach().cpu().numpy()
        te_logits = te_out["hab_logit"].detach().cpu().numpy()
        te_esi = te_out["esi_pred"].detach().cpu().numpy() if "esi_pred" in te_out else None

    if spec.calibrate:
        cal = PlattCalibrator().fit(va_logits, t_va["y_hab"])
        va_prob = cal.predict_proba(va_logits)
        te_prob = cal.predict_proba(te_logits)
    else:
        va_prob = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -30.0, 30.0)))
        te_prob = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -30.0, 30.0)))

    thr = find_optimal_f1_threshold(t_va["y_hab"], va_prob) if spec.tune_threshold else 0.5
    val_m = compute_binary_metrics(t_va["y_hab"], va_prob, threshold=thr)
    te_m = compute_binary_metrics(y_te, te_prob, threshold=thr)
    if te_esi is not None:
        te_m.update(compute_esi_metrics(df_test["y_esi"].to_numpy(dtype=np.float64), te_esi))

    return FoldPrediction(
        probs=te_prob,
        logits=te_logits,
        esi_pred=te_esi,
        threshold=thr,
        val_pr_auc=val_m["pr_auc"],
        metrics=te_m,
    )


def get_ablation_specs() -> list[ExperimentSpec]:
    """Ordered progression of controlled ablation models from v0 legacy to v3 modern DL."""
    return [
        # v0: Exact original notebook MLP + buggy density + standard BCE + no calibration/threshold tuning
        ExperimentSpec(
            name="v0_original_mlp",
            model_kind="original_mlp",
            feature_tier="raw_legacy",
            scaler_type="standard",
            imputer_strategy="mean",
            clip_value=None,
            epochs=50,
            batch_size=32,
            lr=1e-3,
            weight_decay=0.0,
            patience=10,
            loss_cfg=LossConfig(use_focal=False, pos_weight=1.0, multitask=False),
            select_by="val_loss",
            calibrate=False,
            tune_threshold=False,
            restore_best_weights=False,
        ),
        # v1: Same 12-feature MLP, fixed density (5.51*M/R^3), best-weights restore, imbalance-aware loss + calibration
        ExperimentSpec(
            name="v1_clean_mlp",
            model_kind="original_mlp",
            feature_tier="clean_12",
            scaler_type="standard",
            imputer_strategy="median",
            clip_value=None,
            epochs=65,
            batch_size=64,
            lr=1e-3,
            weight_decay=1e-4,
            patience=12,
            loss_cfg=LossConfig(use_focal=True, focal_gamma=1.5, pos_weight=10.0, multitask=False),
            select_by="val_pr_auc",
            calibrate=True,
            tune_threshold=True,
            restore_best_weights=True,
        ),
        # v2a: Log10 transforms on the same 12 features (proves heavy-tail log-space impact)
        ExperimentSpec(
            name="v2a_log12_mlp",
            model_kind="original_mlp",
            feature_tier="log_12",
            scaler_type="robust",
            imputer_strategy="median",
            epochs=65,
            batch_size=64,
            lr=1e-3,
            weight_decay=1e-4,
            patience=12,
            loss_cfg=LossConfig(use_focal=True, focal_gamma=1.5, pos_weight=10.0, multitask=False),
            select_by="val_pr_auc",
            calibrate=True,
            tune_threshold=True,
        ),
        # v2b: Fundamental physics reconstructions (Kepler, Stefan-Boltzmann, Chen-Kipping M-R, masks) — NO Kopparapu HZ
        ExperimentSpec(
            name="v2b_physics_core_mlp",
            model_kind="original_mlp",
            feature_tier="physics_core",
            scaler_type="robust",
            imputer_strategy="median",
            epochs=75,
            batch_size=128,
            lr=1.5e-3,
            weight_decay=1e-4,
            patience=15,
            loss_cfg=LossConfig(use_focal=True, focal_gamma=1.5, pos_weight=10.0, multitask=False),
            select_by="val_pr_auc",
            calibrate=True,
            tune_threshold=True,
        ),
        # v3a: PLR-TabResNet + Multi-Task (ESI + HZ + 3-class) on physics_core (no Kopparapu HZ)
        ExperimentSpec(
            name="v3a_tabresnet_core_mt",
            model_kind="tab_resnet",
            feature_tier="physics_core",
            scaler_type="robust",
            imputer_strategy="median",
            epochs=75,
            batch_size=128,
            lr=1.5e-3,
            weight_decay=3e-4,
            patience=15,
            d_model=128,
            n_blocks=3,
            dropout=0.25,
            loss_cfg=LossConfig(use_focal=True, focal_gamma=1.5, pos_weight=10.0, multitask=True),
            select_by="val_pr_auc",
            calibrate=True,
            tune_threshold=True,
        ),
        # v3b: PLR-TabResNet + Multi-Task on physics_full (+ Kopparapu HZ + analytical ESI)
        ExperimentSpec(
            name="v3b_tabresnet_full_mt",
            model_kind="tab_resnet",
            feature_tier="physics_full",
            scaler_type="robust",
            imputer_strategy="median",
            epochs=75,
            batch_size=128,
            lr=1.5e-3,
            weight_decay=3e-4,
            patience=15,
            d_model=128,
            n_blocks=3,
            dropout=0.25,
            loss_cfg=LossConfig(use_focal=True, focal_gamma=1.5, pos_weight=10.0, multitask=True),
            select_by="val_pr_auc",
            calibrate=True,
            tune_threshold=True,
        ),
        # v3c: FT-Transformer + Multi-Task on physics_full
        ExperimentSpec(
            name="v3c_fttransformer_full_mt",
            model_kind="ft_transformer",
            feature_tier="physics_full",
            scaler_type="robust",
            imputer_strategy="median",
            epochs=75,
            batch_size=256,
            lr=1.8e-3,
            weight_decay=2e-4,
            patience=15,
            d_model=48,
            n_blocks=2,
            dropout=0.15,
            loss_cfg=LossConfig(use_focal=True, focal_gamma=1.5, pos_weight=10.0, multitask=True),
            select_by="val_pr_auc",
            calibrate=True,
            tune_threshold=True,
        ),
        # Classical & GBDT comparators on physics_full
        ExperimentSpec(
            name="ref_logreg_full",
            model_kind="logreg",
            feature_tier="physics_full",
            scaler_type="robust",
            imputer_strategy="median",
        ),
        ExperimentSpec(
            name="ref_rf_full",
            model_kind="random_forest",
            feature_tier="physics_full",
            scaler_type="robust",
            imputer_strategy="median",
        ),
        ExperimentSpec(
            name="ref_histgbdt_full",
            model_kind="hist_gbdt",
            feature_tier="physics_full",
            scaler_type="robust",
            imputer_strategy="median",
        ),
    ]
