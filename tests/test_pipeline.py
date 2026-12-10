"""Unit tests for physics feature pipeline, anti-leakage guarantees, models, and metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from deeplearningexoplanets.evaluate import _make_repeated_splits
from deeplearningexoplanets.features import (
    EARTH_DENSITY_GCM3,
    FoldPreprocessor,
    assert_no_leakage_columns,
    chen_kipping_mass_from_radius,
    chen_kipping_radius_from_mass,
    extract_feature_frame,
    kopparapu_hz_fluxes,
    legacy_buggy_density,
    physical_planetary_density,
)
from deeplearningexoplanets.metrics import (
    compute_binary_metrics,
    expected_calibration_error,
    paired_significance_test,
    recall_at_k,
)
from deeplearningexoplanets.models import (
    FTTransformer,
    HabitabilityLoss,
    LossConfig,
    OriginalNotebookMLP,
    PlattCalibrator,
    TabResNet,
)


def _make_synthetic_catalog(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hosts = [f"Host-{i // 2}" for i in range(n)]
    df = pd.DataFrame(
        {
            "pl_name": [f"Planet-{i}" for i in range(n)],
            "hostname": hosts,
            "discoverymethod": rng.choice(["Transit", "Radial Velocity"], size=n),
            "disc_year": rng.integers(2012, 2024, size=n),
            "pl_rade": rng.lognormal(0.5, 0.7, size=n),
            "pl_bmasse": rng.lognormal(1.2, 1.5, size=n),
            "pl_orbper": rng.lognormal(2.5, 1.8, size=n),
            "pl_orbsmax": rng.lognormal(-2.0, 1.2, size=n),
            "pl_orbeccen": rng.uniform(0.0, 0.4, size=n),
            "pl_insol": rng.lognormal(2.0, 2.5, size=n),
            "pl_eqt": rng.uniform(150.0, 2000.0, size=n),
            "st_teff": rng.uniform(2800.0, 6800.0, size=n),
            "st_rad": rng.uniform(0.15, 2.0, size=n),
            "st_mass": rng.uniform(0.15, 1.8, size=n),
            "st_met": rng.normal(0.0, 0.2, size=n),
            "st_logg": rng.uniform(4.0, 5.1, size=n),
            "st_lum": rng.normal(-0.5, 0.8, size=n),
            "sy_dist": rng.lognormal(4.0, 1.0, size=n),
            "sy_pnum": rng.integers(1, 5, size=n),
            "sy_snum": np.ones(n),
            "pl_bmassprov": rng.choice(["Mass", "Msini", "M-R relationship"], size=n),
        }
    )
    # Inject realistic missingness
    df.loc[rng.random(n) < 0.3, "pl_insol"] = np.nan
    df.loc[rng.random(n) < 0.3, "pl_bmasse"] = np.nan
    df.loc[rng.random(n) < 0.2, "pl_orbsmax"] = np.nan

    # Synthetic targets
    y = np.zeros(n, dtype=int)
    y[:15] = 1
    df["y_habitable"] = y
    df["y_habitable_3class"] = np.where(y == 1, rng.choice([1, 2], size=n), 0)
    df["y_habzone_opt"] = y
    df["y_habzone_con"] = (df["y_habitable_3class"] == 1).astype(int)
    df["y_esi"] = np.where(y == 1, rng.uniform(0.75, 0.95, size=n), rng.uniform(0.1, 0.5, size=n))
    df.loc[0, "y_esi"] = np.nan
    return df


def test_original_mlp_exact_param_parity() -> None:
    """OriginalNotebookMLP(12) must match the exact 6,817 trainable / 6,881 total params in README."""
    model = OriginalNotebookMLP(in_features=12)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bn_buffers = model.bn1.running_mean.numel() + model.bn1.running_var.numel()
    assert trainable == 6817
    assert bn_buffers == 64
    assert trainable + bn_buffers == 6881


def test_physical_density_fixes_legacy_unit_bug() -> None:
    """Earth (1 M_earth, 1 R_earth) must have density 5.51 g/cm^3, vs legacy 0.2387 (~23.08x off)."""
    rho_phys = physical_planetary_density(np.array([1.0]), np.array([1.0]))[0]
    rho_legacy = legacy_buggy_density(np.array([1.0]), np.array([1.0]))[0]
    assert math.isclose(rho_phys, EARTH_DENSITY_GCM3, rel_tol=1e-6)
    assert math.isclose(rho_legacy, 3.0 / (4.0 * math.pi), rel_tol=1e-6)
    assert math.isclose(rho_phys / rho_legacy, EARTH_DENSITY_GCM3 * (4.0 * math.pi / 3.0), rel_tol=1e-6)


def test_kepler_and_stefan_boltzmann_reconstruction() -> None:
    """An Earth twin with missing a, insol, and eqt must recover ~1 AU, ~1 S_earth, and ~255 K."""
    earth_twin = pd.DataFrame(
        [
            {
                "pl_rade": 1.0,
                "pl_bmasse": 1.0,
                "pl_orbper": 365.25,
                "pl_orbsmax": np.nan,
                "pl_orbeccen": 0.0167,
                "pl_insol": np.nan,
                "pl_eqt": np.nan,
                "st_teff": 5772.0,
                "st_rad": 1.0,
                "st_mass": 1.0,
                "st_met": 0.0,
                "st_logg": 4.438,
                "st_lum": 0.0,
                "sy_dist": 10.0,
                "sy_pnum": 8,
                "sy_snum": 1,
                "discoverymethod": "Transit",
                "pl_bmassprov": "Mass",
            }
        ]
    )
    feats = extract_feature_frame(earth_twin, "physics_full")
    assert abs(10 ** feats.loc[0, "log_pl_orbsmax"] - 1.0) < 1e-3
    assert abs(10 ** feats.loc[0, "log_pl_insol"] - 1.0) < 1e-2
    assert abs(10 ** feats.loc[0, "log_pl_eqt"] - 255.0) < 1.0
    assert feats.loc[0, "hz_in_con_phys"] == 1.0
    assert feats.loc[0, "hz_in_opt_phys"] == 1.0
    assert feats.loc[0, "phys_esi_global"] > 0.99
    assert feats.loc[0, "miss_pl_insol"] == 1.0
    assert feats.loc[0, "miss_pl_orbsmax"] == 1.0


def test_kopparapu_hz_and_chen_kipping() -> None:
    hz = kopparapu_hz_fluxes(np.array([5772.0]))
    assert hz["hz_early_mars"][0] < hz["hz_max_gh"][0] < 1.0 < hz["hz_runaway_gh"][0] < hz["hz_recent_venus"][0]
    r_earth = chen_kipping_radius_from_mass(np.array([1.0]))[0]
    m_earth = chen_kipping_mass_from_radius(np.array([1.0]))[0]
    assert 0.95 <= r_earth <= 1.05
    assert 0.90 <= m_earth <= 1.10


def test_no_target_leakage_guardrail() -> None:
    for bad in ("P_HABITABLE", "P_ESI", "P_HABZONE_OPT", "S_HZ_CON_MIN", "P_TEMP_SURF", "y_habitable"):
        with pytest.raises(ValueError, match="leakage"):
            assert_no_leakage_columns(["pl_rade", bad])

    df = _make_synthetic_catalog(20)
    for tier in ("raw_legacy", "clean_12", "log_12", "physics_core", "physics_full"):
        feats = extract_feature_frame(df, tier)  # type: ignore[arg-type]
        assert_no_leakage_columns(list(feats.columns))


def test_fold_preprocessor_zero_test_leakage() -> None:
    """Changing test set values to extreme outliers must never alter fitted train scaling."""
    df = _make_synthetic_catalog(60)
    df_tr = df.iloc[:40].copy()
    df_te_clean = df.iloc[40:].copy()
    df_te_wild = df.iloc[40:].copy()
    df_te_wild["pl_orbper"] = 1e8
    df_te_wild["st_teff"] = 50000.0

    p1 = FoldPreprocessor(tier="physics_full").fit(df_tr)
    p2 = FoldPreprocessor(tier="physics_full").fit(df_tr)
    x1 = p1.transform(df_tr)
    _ = p2.transform(df_te_wild)
    x2 = p2.transform(df_tr)
    np.testing.assert_allclose(x1, x2, atol=0.0, rtol=0.0)
    assert np.isfinite(p1.transform(df_te_clean)).all()
    assert np.isfinite(p2.transform(df_te_wild)).all()


def test_system_grouped_splits_have_zero_host_overlap() -> None:
    df = _make_synthetic_catalog(120)
    splits = _make_repeated_splits(df, n_splits=5, n_repeats=2, base_seed=42)
    assert len(splits) == 10
    for _rep, _fold, tr_idx, te_idx in splits:
        tr_hosts = set(df.iloc[tr_idx]["hostname"])
        te_hosts = set(df.iloc[te_idx]["hostname"])
        assert tr_hosts.isdisjoint(te_hosts)


@pytest.mark.parametrize("model_cls", [TabResNet, FTTransformer])
def test_multitask_models_forward_and_backward(model_cls) -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 20)
    y_hab = torch.randint(0, 2, (16,)).float()
    y_hab3 = torch.randint(0, 3, (16,))
    y_esi = torch.rand(16)
    y_esi[0] = float("nan")
    y_hz = torch.randint(0, 2, (16, 2)).float()

    model = model_cls(in_features=20)
    out = model(x)
    assert out["hab_logit"].shape == (16,)
    assert out["hab3_logits"].shape == (16, 3)
    assert out["esi_pred"].shape == (16,)
    assert out["hz_logits"].shape == (16, 2)
    assert (out["esi_pred"] >= 0.0).all() and (out["esi_pred"] <= 1.0).all()

    loss = HabitabilityLoss(LossConfig(use_focal=True, multitask=True))(out, y_hab, y_hab3, y_esi, y_hz)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_metrics_calibration_and_significance() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p_good = np.array([0.95, 0.85, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01])
    m = compute_binary_metrics(y, p_good, threshold=0.5)
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["f1"] == 1.0
    assert recall_at_k(y, p_good, k=2) == 1.0
    assert expected_calibration_error(y, p_good) < 0.05

    cal = PlattCalibrator().fit(np.array([4.0, 3.0, -3.0, -4.0, -5.0, -5.0]), np.array([1, 1, 0, 0, 0, 0]))
    probs = cal.predict_proba(np.array([4.0, -4.0]))
    assert probs[0] > probs[1]

    sig = paired_significance_test(np.array([0.2, 0.25, 0.22, 0.21, 0.24]), np.array([0.85, 0.88, 0.86, 0.87, 0.89]))
    assert sig["wins"] == 5
    assert sig["mean_delta"] > 0.6
    assert sig["p_ttest"] < 1e-4


@pytest.mark.parametrize(
    "kind,tier",
    [
        ("original_mlp", "raw_legacy"),
        ("tab_resnet", "physics_full"),
        ("ft_transformer", "physics_full"),
        ("logreg", "physics_full"),
        ("hist_gbdt", "physics_full"),
    ],
)
def test_end_to_end_fit_and_predict_fold(kind, tier) -> None:
    """End-to-end leak-free fold fit/predict smoke test across all model families."""
    from deeplearningexoplanets.train import ExperimentSpec, fit_and_predict_fold

    df = _make_synthetic_catalog(120, seed=7)
    df_tr = df.iloc[:90].reset_index(drop=True)
    df_te = df.iloc[90:].reset_index(drop=True)
    spec = ExperimentSpec(
        name=f"test_{kind}",
        model_kind=kind,
        feature_tier=tier,
        epochs=4,
        batch_size=32,
        d_model=16,
        n_blocks=1,
        patience=3,
        loss_cfg=LossConfig(use_focal=True, multitask=(kind in ("tab_resnet", "ft_transformer"))),
    )
    pred = fit_and_predict_fold(spec, df_tr, df_te, seed=42)
    assert pred.probs.shape == (len(df_te),)
    assert np.isfinite(pred.probs).all()
    assert (pred.probs >= 0.0).all() and (pred.probs <= 1.0).all()
    assert "pr_auc" in pred.metrics

