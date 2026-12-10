"""Export cross-matched exoplanet catalog JSON and ONNX deep ensemble for the browser 3D explorer."""

from __future__ import annotations

import copy
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from deeplearningexoplanets.data import (
    NASA_TAP_URL,
    build_crossmatched_dataset,
    fetch_phl_hwc,
    normalize_planet_name,
)
from deeplearningexoplanets.features import (
    EARTH_EQT_K,
    DAYS_PER_YEAR,
    SUN_TEFF_K,
    FoldPreprocessor,
    extract_feature_frame,
)
from deeplearningexoplanets.metrics import compute_binary_metrics
from deeplearningexoplanets.models import (
    HabitabilityLoss,
    LossConfig,
    PlattCalibrator,
    set_seed,
)
from deeplearningexoplanets.train import (
    ExperimentSpec,
    _build_torch_model,
    _extract_targets,
    _inner_train_val_split,
    get_ablation_specs,
)


def fetch_nasa_sky_coords(cache_path: Path, force: bool = False) -> pd.DataFrame:
    """Fetch exact equatorial coordinates (ra, dec) for all confirmed planets from NASA TAP."""
    if cache_path.exists() and not force:
        return pd.read_csv(cache_path)

    query = "select pl_name,ra,dec from pscomppars"
    params = urllib.parse.urlencode({"query": query, "format": "csv"})
    url = f"{NASA_TAP_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "deeplearningexoplanets/0.2.0 (research)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(text))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def _fit_torch_member(
    spec: ExperimentSpec,
    df_train: pd.DataFrame,
    seed: int,
    device: str = "cpu",
) -> tuple[nn.Module, FoldPreprocessor, PlattCalibrator | None, float]:
    """Train a single PyTorch model + fold preprocessor + Platt calibrator for ONNX export."""
    set_seed(seed)
    tr_idx, va_idx = _inner_train_val_split(df_train, seed=seed + 1000)
    df_tr = df_train.iloc[tr_idx].reset_index(drop=True)
    df_va = df_train.iloc[va_idx].reset_index(drop=True)

    prep = FoldPreprocessor(
        tier=spec.feature_tier,
        scaler_type=spec.scaler_type,
        imputer_strategy=spec.imputer_strategy,
        clip_value=spec.clip_value,
    )
    X_tr = prep.fit_transform(df_tr)
    X_va = prep.transform(df_va)

    t_tr = _extract_targets(df_tr)
    t_va = _extract_targets(df_va)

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

    for _ in range(spec.epochs):
        model.train()
        for bx, by_hab, by_hab3, by_esi, by_hz in loader:
            if bx.size(0) < 2 and spec.model_kind == "original_mlp":
                continue
            bx = bx.to(dev)
            optimizer.zero_grad(set_to_none=True)
            out = model(bx)
            loss = criterion(out, by_hab.to(dev), by_hab3.to(dev), by_esi.to(dev), by_hz.to(dev))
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
        va_logits = model(X_va_t)["hab_logit"].detach().cpu().numpy()

    cal: PlattCalibrator | None = None
    if spec.calibrate:
        cal = PlattCalibrator().fit(va_logits, t_va["y_hab"])
        va_prob = cal.predict_proba(va_logits)
    else:
        va_prob = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -30.0, 30.0)))

    val_pr = compute_binary_metrics(t_va["y_hab"], va_prob)["pr_auc"]
    return model.cpu(), prep, cal, float(val_pr)


class _CalibratedMemberWrapper(nn.Module):
    """Wraps imputer + scaler + clip + neural net + Platt calibrator into pure ONNX ops."""

    def __init__(
        self,
        model: nn.Module,
        prep: FoldPreprocessor,
        cal: PlattCalibrator | None,
        has_esi: bool,
    ) -> None:
        super().__init__()
        self.model = model
        self.has_esi = has_esi
        self.clip_value = prep.clip_value

        medians = np.asarray(prep.imputer_.statistics_, dtype=np.float32)  # type: ignore[union-attr]
        if prep.scaler_type == "standard":
            center = np.asarray(prep.scaler_.mean_, dtype=np.float32)  # type: ignore[union-attr]
            scale = np.asarray(prep.scaler_.scale_, dtype=np.float32)  # type: ignore[union-attr]
        else:
            center = np.asarray(prep.scaler_.center_, dtype=np.float32)  # type: ignore[union-attr]
            scale = np.asarray(prep.scaler_.scale_, dtype=np.float32)  # type: ignore[union-attr]
        scale = np.where(scale == 0.0, 1.0, scale).astype(np.float32)

        self.register_buffer("imp_fill", torch.from_numpy(medians))
        self.register_buffer("scaler_center", torch.from_numpy(center))
        self.register_buffer("scaler_scale", torch.from_numpy(scale))
        self.register_buffer("cal_scale", torch.tensor(cal.scale_ if cal else 1.0, dtype=torch.float32))
        self.register_buffer("cal_bias", torch.tensor(cal.bias_ if cal else 0.0, dtype=torch.float32))

    def forward(self, x_raw: torch.Tensor, x_missing: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_raw has finite floats (0 where missing); x_missing is 1.0 where NaN else 0.0
        x_imp = torch.where(x_missing > 0.5, self.imp_fill.unsqueeze(0), x_raw)
        x_scaled = (x_imp - self.scaler_center.unsqueeze(0)) / self.scaler_scale.unsqueeze(0)
        if self.clip_value is not None:
            x_scaled = torch.clamp(x_scaled, -float(self.clip_value), float(self.clip_value))

        out = self.model(x_scaled)
        logit = out["hab_logit"]
        z = torch.clamp(self.cal_scale * logit + self.cal_bias, -30.0, 30.0)
        prob = torch.sigmoid(z)
        esi = out["esi_pred"] if self.has_esi else torch.zeros_like(prob)
        return prob, esi


class ExportedDeepEnsemble(nn.Module):
    """Fused multi-architecture calibrated Deep Ensemble (PLR-TabResNet + FT-Transformer)."""

    def __init__(
        self,
        resnet_members: list[_CalibratedMemberWrapper],
        ftt_members: list[_CalibratedMemberWrapper],
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(resnet_members)
        self.ftts = nn.ModuleList(ftt_members)

    def forward(
        self, x_raw: torch.Tensor, x_missing: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        res_probs, res_esis = [], []
        for m in self.resnets:
            p, e = m(x_raw, x_missing)
            res_probs.append(p)
            res_esis.append(e)

        ftt_probs, ftt_esis = [], []
        for m in self.ftts:
            p, e = m(x_raw, x_missing)
            ftt_probs.append(p)
            ftt_esis.append(e)

        res_stack = torch.stack(res_probs, dim=0)
        ftt_stack = torch.stack(ftt_probs, dim=0)
        all_probs = torch.cat([res_stack, ftt_stack], dim=0)
        all_esis = torch.stack(res_esis + ftt_esis, dim=0)

        p_res = res_stack.mean(dim=0)
        p_ftt = ftt_stack.mean(dim=0)
        p_ens = 0.5 * p_res + 0.5 * p_ftt
        # Population std across all ensemble members (matches np.std default ddof=0)
        p_std = torch.sqrt(torch.clamp(((all_probs - all_probs.mean(dim=0, keepdim=True)) ** 2).mean(dim=0), min=1e-12))
        esi_mean = all_esis.mean(dim=0)
        return p_ens, p_std, p_res, p_ftt, esi_mean


class ExportedBaselineMLP(nn.Module):
    """3-seed Standard MLP baseline on raw_legacy 12 features."""

    def __init__(self, members: list[_CalibratedMemberWrapper]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x_raw: torch.Tensor, x_missing: torch.Tensor) -> torch.Tensor:
        probs = [m(x_raw, x_missing)[0] for m in self.members]
        return torch.stack(probs, dim=0).mean(dim=0)


def _split_raw_and_missing(feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    arr = feat_df.to_numpy(dtype=np.float64)
    missing = (~np.isfinite(arr)).astype(np.float32)
    clean = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
    return clean, missing


def export_onnx_models(
    df_default: pd.DataFrame,
    df_comp: pd.DataFrame,
    out_dir: Path,
    seeds: tuple[int, ...] = (42, 101, 202),
) -> tuple[ExportedDeepEnsemble, ExportedBaselineMLP, list[str], list[str]]:
    """Train and export Deep Ensemble + Baseline MLP to ONNX with exact PyTorch vs ORT verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs_by_name = {s.name: s for s in get_ablation_specs()}
    res_spec = specs_by_name["v3b_tabresnet_full_mt"]
    ftt_spec = specs_by_name["v3c_fttransformer_full_mt"]
    mlp_spec = specs_by_name["v0_original_mlp"]

    # Train ensemble members across both sparse ps_default and composite pscomppars
    # so the live browser ensemble is calibrated and robust under both complete and missing features.
    res_wrappers: list[_CalibratedMemberWrapper] = []
    ftt_wrappers: list[_CalibratedMemberWrapper] = []
    feature_names_full: list[str] = []

    print("Training Deep Ensemble members for ONNX export...")
    for i, s in enumerate(seeds):
        df_src = df_default if i % 2 == 0 else df_comp
        src_tag = "ps_default" if i % 2 == 0 else "pscomppars"
        m_res, p_res, c_res, pr_res = _fit_torch_member(res_spec, df_src, seed=s)
        m_ftt, p_ftt, c_ftt, pr_ftt = _fit_torch_member(ftt_spec, df_src, seed=s + 50)
        feature_names_full = p_res.feature_names_
        res_wrappers.append(_CalibratedMemberWrapper(m_res, p_res, c_res, has_esi=True))
        ftt_wrappers.append(_CalibratedMemberWrapper(m_ftt, p_ftt, c_ftt, has_esi=True))
        print(f"  Seed {s} ({src_tag}): PLR-TabResNet val PR-AUC={pr_res:.4f}, FT-Transformer val PR-AUC={pr_ftt:.4f}")

    deep_ens = ExportedDeepEnsemble(res_wrappers, ftt_wrappers).eval()

    print("Training Standard MLP baseline members for ONNX export...")
    mlp_wrappers: list[_CalibratedMemberWrapper] = []
    feature_names_legacy: list[str] = []
    for s in seeds:
        m_mlp, p_mlp, c_mlp, pr_mlp = _fit_torch_member(mlp_spec, df_default, seed=s)
        feature_names_legacy = p_mlp.feature_names_
        mlp_wrappers.append(_CalibratedMemberWrapper(m_mlp, p_mlp, c_mlp, has_esi=False))
        print(f"  Seed {s} (ps_default): Standard MLP val PR-AUC={pr_mlp:.4f}")
    baseline_mlp = ExportedBaselineMLP(mlp_wrappers).eval()

    # Export Deep Ensemble to single-file ONNX (opset 17 for broad onnxruntime-web compatibility)
    n_full = len(feature_names_full)
    dummy_raw = torch.zeros((2, n_full), dtype=torch.float32)
    dummy_miss = torch.zeros((2, n_full), dtype=torch.float32)
    deep_onnx_path = out_dir / "deep_ensemble.onnx"
    torch.onnx.export(
        deep_ens,
        (dummy_raw, dummy_miss),
        str(deep_onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x_raw", "x_missing"],
        output_names=["hab_prob_ensemble", "hab_prob_std", "hab_prob_resnet", "hab_prob_ftt", "pred_esi"],
        dynamic_axes={
            "x_raw": {0: "batch"},
            "x_missing": {0: "batch"},
            "hab_prob_ensemble": {0: "batch"},
            "hab_prob_std": {0: "batch"},
            "hab_prob_resnet": {0: "batch"},
            "hab_prob_ftt": {0: "batch"},
            "pred_esi": {0: "batch"},
        },
        dynamo=False,
    )

    n_leg = len(feature_names_legacy)
    dummy_raw_l = torch.zeros((2, n_leg), dtype=torch.float32)
    dummy_miss_l = torch.zeros((2, n_leg), dtype=torch.float32)
    mlp_onnx_path = out_dir / "baseline_mlp.onnx"
    torch.onnx.export(
        baseline_mlp,
        (dummy_raw_l, dummy_miss_l),
        str(mlp_onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["x_raw", "x_missing"],
        output_names=["hab_prob_mlp"],
        dynamic_axes={
            "x_raw": {0: "batch"},
            "x_missing": {0: "batch"},
            "hab_prob_mlp": {0: "batch"},
        },
        dynamo=False,
    )

    # Verify numerical parity between PyTorch and ONNX Runtime on real planets
    sample_df = df_comp.iloc[:64].reset_index(drop=True)
    x_raw_f, x_miss_f = _split_raw_and_missing(extract_feature_frame(sample_df, "physics_full")[feature_names_full])
    with torch.no_grad():
        pt_out = [t.numpy() for t in deep_ens(torch.from_numpy(x_raw_f), torch.from_numpy(x_miss_f))]
    ort_sess = ort.InferenceSession(str(deep_onnx_path), providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(None, {"x_raw": x_raw_f, "x_missing": x_miss_f})
    max_diff_deep = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out))
    assert max_diff_deep < 1e-4, f"Deep Ensemble ONNX parity check failed: max_diff={max_diff_deep}"

    x_raw_l, x_miss_l = _split_raw_and_missing(extract_feature_frame(sample_df, "raw_legacy")[feature_names_legacy])
    with torch.no_grad():
        pt_mlp = baseline_mlp(torch.from_numpy(x_raw_l), torch.from_numpy(x_miss_l)).numpy()
    ort_mlp_sess = ort.InferenceSession(str(mlp_onnx_path), providers=["CPUExecutionProvider"])
    ort_mlp = ort_mlp_sess.run(None, {"x_raw": x_raw_l, "x_missing": x_miss_l})[0]
    max_diff_mlp = float(np.max(np.abs(pt_mlp - ort_mlp)))
    assert max_diff_mlp < 1e-4, f"Baseline MLP ONNX parity check failed: max_diff={max_diff_mlp}"

    print(
        f"ONNX export verified! deep_ensemble.onnx ({deep_onnx_path.stat().st_size / 1024:.1f} KB, "
        f"max_diff={max_diff_deep:.2e}) | baseline_mlp.onnx ({mlp_onnx_path.stat().st_size / 1024:.1f} KB, "
        f"max_diff={max_diff_mlp:.2e})"
    )

    # Save feature schema + parity test vectors for JS unit verification
    parity_cases = [
        {
            "label": "Earth Reference",
            "row": {
                "pl_rade": 1.0, "pl_bmasse": 1.0, "pl_orbper": 365.25, "pl_eqt": 255.0,
                "pl_orbeccen": 0.017, "pl_insol": 1.0, "st_teff": 5772.0, "st_rad": 1.0,
                "st_mass": 1.0, "st_met": 0.0, "pl_orbsmax": 1.0, "st_logg": 4.438,
                "st_lum": 0.0, "sy_dist": 10.0, "sy_pnum": 8.0, "sy_snum": 1.0,
                "discoverymethod": "Transit", "pl_bmassprov": "Mass",
            },
        },
        {
            "label": "Earth Missing Mass+Insol+Eqt",
            "row": {
                "pl_rade": 1.0, "pl_bmasse": np.nan, "pl_orbper": 365.25, "pl_eqt": np.nan,
                "pl_orbeccen": np.nan, "pl_insol": np.nan, "st_teff": 5772.0, "st_rad": 1.0,
                "st_mass": 1.0, "st_met": 0.0, "pl_orbsmax": np.nan, "st_logg": 4.438,
                "st_lum": np.nan, "sy_dist": 10.0, "sy_pnum": 1.0, "sy_snum": 1.0,
                "discoverymethod": "Transit", "pl_bmassprov": "",
            },
        },
        {
            "label": "TRAPPIST-1 e",
            "row": {
                "pl_rade": 0.92, "pl_bmasse": 0.692, "pl_orbper": 6.101, "pl_eqt": 251.0,
                "pl_orbeccen": 0.005, "pl_insol": 0.646, "st_teff": 2566.0, "st_rad": 0.119,
                "st_mass": 0.0898, "st_met": 0.04, "pl_orbsmax": 0.02925, "st_logg": 5.24,
                "st_lum": -3.26, "sy_dist": 12.43, "sy_pnum": 7.0, "sy_snum": 1.0,
                "discoverymethod": "Transit", "pl_bmassprov": "Mass",
            },
        },
        {
            "label": "Hot Jupiter",
            "row": {
                "pl_rade": 14.2, "pl_bmasse": 380.0, "pl_orbper": 3.52, "pl_eqt": 1450.0,
                "pl_orbeccen": 0.01, "pl_insol": 980.0, "st_teff": 6050.0, "st_rad": 1.15,
                "st_mass": 1.12, "st_met": 0.12, "pl_orbsmax": 0.047, "st_logg": 4.36,
                "st_lum": 0.2, "sy_dist": 48.0, "sy_pnum": 1.0, "sy_snum": 1.0,
                "discoverymethod": "Transit", "pl_bmassprov": "Mass",
            },
        },
        {
            "label": "GJ 251 c (RV Missing Radius)",
            "row": {
                "pl_rade": np.nan, "pl_bmasse": 3.88, "pl_orbper": 53.647, "pl_eqt": np.nan,
                "pl_orbeccen": 0.0, "pl_insol": 0.404, "st_teff": 3342.0, "st_rad": 0.36,
                "st_mass": 0.36, "st_met": -0.05, "pl_orbsmax": 0.196, "st_logg": 4.88,
                "st_lum": np.nan, "sy_dist": 5.58, "sy_pnum": 2.0, "sy_snum": 1.0,
                "discoverymethod": "Radial Velocity", "pl_bmassprov": "Msini",
            },
        },
    ]

    parity_out = []
    for case in parity_cases:
        cdf = pd.DataFrame([case["row"]])
        ff = extract_feature_frame(cdf, "physics_full")[feature_names_full]
        fl = extract_feature_frame(cdf, "raw_legacy")[feature_names_legacy]
        xr_f, xm_f = _split_raw_and_missing(ff)
        xr_l, xm_l = _split_raw_and_missing(fl)
        d_res = ort_sess.run(None, {"x_raw": xr_f, "x_missing": xm_f})
        m_res = ort_mlp_sess.run(None, {"x_raw": xr_l, "x_missing": xm_l})
        clean_row = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in case["row"].items()}
        parity_out.append({
            "label": case["label"],
            "row": clean_row,
            "physics_full_raw": [float(v) for v in xr_f[0]],
            "physics_full_missing": [int(v) for v in xm_f[0]],
            "raw_legacy_raw": [float(v) for v in xr_l[0]],
            "raw_legacy_missing": [int(v) for v in xm_l[0]],
            "deep_ensemble": {
                "prob": float(d_res[0][0]),
                "std": float(d_res[1][0]),
                "resnet": float(d_res[2][0]),
                "ftt": float(d_res[3][0]),
                "esi": float(d_res[4][0]),
            },
            "baseline_mlp": {"prob": float(m_res[0][0])},
        })
        print(
            f"  Sanity [{case['label']:<28}]: DeepEns={d_res[0][0]:.4f}±{d_res[1][0]:.4f} "
            f"(ESI={d_res[4][0]:.3f}) | StdMLP={m_res[0][0]:.4f}"
        )

    meta = {
        "feature_names_full": feature_names_full,
        "feature_names_legacy": feature_names_legacy,
        "parity_vectors": parity_out,
    }
    with open(out_dir / "model_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return deep_ens, baseline_mlp, feature_names_full, feature_names_legacy


def _r(val: object, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fv):
        return None
    return round(fv, digits)


def _reconstruct_display_insol_eqt(row: pd.Series) -> tuple[float | None, float | None, float | None]:
    """Compute fallback (insol, eqt, orbsmax) via Stefan-Boltzmann + Kepler 3rd law when raw values are NaN."""
    insol = _r(row.get("pl_insol"), 4)
    eqt = _r(row.get("pl_eqt"), 1)
    a = _r(row.get("pl_orbsmax"), 5)

    st_teff = _r(row.get("st_teff"), 1)
    st_rad = _r(row.get("st_rad"), 4)
    st_mass = _r(row.get("st_mass"), 4)
    orbper = _r(row.get("pl_orbper"), 4)
    ecc = _r(row.get("pl_orbeccen"), 4) or 0.0

    if a is None and orbper and orbper > 0 and st_mass and st_mass > 0:
        a = round(float(np.cbrt(st_mass * ((orbper / DAYS_PER_YEAR) ** 2))), 5)
    if insol is None and a and a > 0 and st_teff and st_teff > 0 and st_rad and st_rad > 0:
        lum = (st_rad ** 2) * ((st_teff / SUN_TEFF_K) ** 4)
        e_clamped = min(max(ecc, 0.0), 0.95)
        insol = round(float(lum / ((a ** 2) * np.sqrt(1.0 - e_clamped ** 2))), 4)
    if eqt is None and insol and insol > 0:
        eqt = round(float(EARTH_EQT_K * (insol ** 0.25)), 1)
    return insol, eqt, a


def export_catalog_json(
    data_dir: Path,
    results_dir: Path,
    out_path: Path,
    baseline_mlp: ExportedBaselineMLP,
    feature_names_legacy: list[str],
) -> None:
    """Export all 5,565 labeled + 911 recent confirmed planets into compact JSON for Three.js."""
    df_comp_lab, df_comp_rec = build_crossmatched_dataset(data_dir, nasa_source="pscomppars")
    df_def_lab, _ = build_crossmatched_dataset(data_dir, nasa_source="ps_default")
    phl_raw = fetch_phl_hwc(cache_path=data_dir / "raw" / "phl_hwc.csv")
    sky_df = fetch_nasa_sky_coords(cache_path=data_dir / "raw" / "nasa_sky_coords.csv")

    oof_comp = pd.read_csv(results_dir / "oof_pscomppars.csv")
    oof_def = pd.read_csv(results_dir / "oof_ps_default.csv")
    recent_ranked = pd.read_csv(results_dir / "recent_candidates_ranked.csv")

    with open(results_dir / "benchmark_ps_default.json") as f:
        bench_def = json.load(f)
    with open(results_dir / "benchmark_pscomppars.json") as f:
        bench_comp = json.load(f)

    # Sky coordinate & constellation lookup tables
    sky_df["_key"] = sky_df["pl_name"].map(normalize_planet_name)
    sky_lookup = sky_df.drop_duplicates("_key").set_index("_key")[["ra", "dec"]].to_dict("index")

    phl_raw["_key"] = phl_raw["P_NAME"].map(normalize_planet_name)
    phl_lookup = (
        phl_raw.drop_duplicates("_key")
        .set_index("_key")[["S_RA", "S_DEC", "S_CONSTELLATION_ENG"]]
        .to_dict("index")
    )

    oof_comp["_key"] = oof_comp["pl_name"].map(normalize_planet_name)
    oof_comp_map = oof_comp.drop_duplicates("_key").set_index("_key").to_dict("index")

    oof_def["_key"] = oof_def["pl_name"].map(normalize_planet_name)
    oof_def_map = oof_def.drop_duplicates("_key").set_index("_key").to_dict("index")

    df_def_lab["_key"] = df_def_lab["pl_name"].map(normalize_planet_name)
    def_raw_map = df_def_lab.drop_duplicates("_key").set_index("_key").to_dict("index")

    recent_ranked["_key"] = recent_ranked["pl_name"].map(normalize_planet_name)
    rec_map = recent_ranked.drop_duplicates("_key").set_index("_key").to_dict("index")

    # Compute baseline MLP scores on the 911 recent planets so model toggle works across ALL 6,476 planets
    x_raw_rec, x_miss_rec = _split_raw_and_missing(
        extract_feature_frame(df_comp_rec, "raw_legacy")[feature_names_legacy]
    )
    with torch.no_grad():
        rec_mlp_probs = baseline_mlp(torch.from_numpy(x_raw_rec), torch.from_numpy(x_miss_rec)).numpy()

    def _lookup_sky(key: str) -> tuple[float | None, float | None, str | None]:
        ra, dec, const = None, None, None
        if key in sky_lookup:
            ra = _r(sky_lookup[key].get("ra"), 4)
            dec = _r(sky_lookup[key].get("dec"), 4)
        if key in phl_lookup:
            if ra is None:
                ra = _r(phl_lookup[key].get("S_RA"), 4)
            if dec is None:
                dec = _r(phl_lookup[key].get("S_DEC"), 4)
            cval = phl_lookup[key].get("S_CONSTELLATION_ENG")
            if isinstance(cval, str) and cval.strip():
                const = cval.strip()
        return ra, dec, const

    def _count_missing_def(key: str) -> int:
        row = def_raw_map.get(key)
        if not row:
            return 0
        cols = [
            "pl_rade", "pl_bmasse", "pl_orbper", "pl_eqt", "pl_orbeccen",
            "pl_insol", "st_teff", "st_rad", "st_mass", "st_met", "pl_orbsmax",
        ]
        return sum(1 for c in cols if row.get(c) is None or (isinstance(row.get(c), float) and not np.isfinite(row.get(c))))

    planets: list[dict] = []

    # 1. All 5,565 labeled planets
    for _, row in df_comp_lab.iterrows():
        key = normalize_planet_name(str(row["pl_name"]))
        ra, dec, const = _lookup_sky(key)
        oc = oof_comp_map.get(key, {})
        od = oof_def_map.get(key, {})

        insol_d, eqt_d, a_d = _reconstruct_display_insol_eqt(row)
        p_res_c = _r(oc.get("prob_v3b_tabresnet_full_mt"), 5)
        p_ftt_c = _r(oc.get("prob_v3c_fttransformer_full_mt"), 5)
        p_std_c = round(abs(p_res_c - p_ftt_c) * 0.5, 5) if (p_res_c is not None and p_ftt_c is not None) else None

        planets.append({
            "n": str(row["pl_name"]),
            "h": str(row["hostname"]),
            "y": int(row["disc_year"]) if pd.notna(row["disc_year"]) else None,
            "m": str(row["discoverymethod"]) if pd.notna(row["discoverymethod"]) else "",
            "c": const,
            "st": int(row["y_habitable_3class"]),  # 0=non-hab, 1=conservative, 2=optimistic
            "ra": ra,
            "dec": dec,
            "d": _r(row.get("sy_dist"), 3),
            "r": _r(row.get("pl_rade"), 3),
            "ms": _r(row.get("pl_bmasse"), 3),
            "s": _r(row.get("pl_insol"), 4),
            "sr": insol_d,
            "t": _r(row.get("pl_eqt"), 1),
            "tr": eqt_d,
            "te": _r(row.get("st_teff"), 1),
            "srad": _r(row.get("st_rad"), 3),
            "sm": _r(row.get("st_mass"), 3),
            "op": _r(row.get("pl_orbper"), 3),
            "a": a_d,
            "e": _r(row.get("pl_orbeccen"), 4),
            "np": int(row["sy_pnum"]) if pd.notna(row.get("sy_pnum")) else 1,
            "md": _count_missing_def(key),
            "esi": _r(row.get("y_esi"), 4),
            "pesi": _r(oc.get("esi_v4_deep_ensemble"), 4),
            "pe_d": _r(od.get("prob_v4_deep_ensemble"), 5),
            "ph_d": _r(od.get("prob_v4_hybrid_ensemble"), 5),
            "pm_d": _r(od.get("prob_v0_original_mlp"), 5),
            "pe_c": _r(oc.get("prob_v4_deep_ensemble"), 5),
            "ph_c": _r(oc.get("prob_v4_hybrid_ensemble"), 5),
            "pm_c": _r(oc.get("prob_v0_original_mlp"), 5),
            "pr": p_res_c,
            "pf": p_ftt_c,
            "std": p_std_c,
        })

    # 2. All 911 post-March-2024 discoveries
    for idx, row in df_comp_rec.iterrows():
        key = normalize_planet_name(str(row["pl_name"]))
        ra, dec, const = _lookup_sky(key)
        rr = rec_map.get(key, {})
        insol_d, eqt_d, a_d = _reconstruct_display_insol_eqt(row)
        p_ens = _r(rr.get("hab_prob_ensemble"), 5)
        p_mlp = _r(rec_mlp_probs[idx], 5)

        planets.append({
            "n": str(row["pl_name"]),
            "h": str(row["hostname"]),
            "y": int(row["disc_year"]) if pd.notna(row["disc_year"]) else None,
            "m": str(row["discoverymethod"]) if pd.notna(row["discoverymethod"]) else "",
            "c": const,
            "st": 3,  # 3 = post-2024 uncataloged NASA discovery
            "ra": ra,
            "dec": dec,
            "d": _r(row.get("sy_dist"), 3),
            "r": _r(row.get("pl_rade"), 3),
            "ms": _r(row.get("pl_bmasse"), 3),
            "s": _r(row.get("pl_insol"), 4),
            "sr": insol_d,
            "t": _r(row.get("pl_eqt"), 1),
            "tr": eqt_d,
            "te": _r(row.get("st_teff"), 1),
            "srad": _r(row.get("st_rad"), 3),
            "sm": _r(row.get("st_mass"), 3),
            "op": _r(row.get("pl_orbper"), 3),
            "a": a_d,
            "e": _r(row.get("pl_orbeccen"), 4),
            "np": int(row["sy_pnum"]) if pd.notna(row.get("sy_pnum")) else 1,
            "md": 0,
            "esi": None,
            "pesi": _r(rr.get("pred_esi"), 4),
            "pe_d": p_ens,
            "ph_d": p_ens,
            "pm_d": p_mlp,
            "pe_c": p_ens,
            "ph_c": p_ens,
            "pm_c": p_mlp,
            "pr": _r(rr.get("hab_prob_resnet"), 5),
            "pf": _r(rr.get("hab_prob_ftt"), 5),
            "std": _r(rr.get("hab_prob_std"), 5),
        })

    def _extract_kpi(bench: dict, model_key: str) -> dict[str, float]:
        s = bench["summaries"][model_key]
        return {
            "pr_auc": round(s["pr_auc"]["mean"], 4),
            "roc_auc": round(s["roc_auc"]["mean"], 4),
            "f1": round(s["f1"]["mean"], 4),
            "recall_2pct": round(s["recall_at_2pct"]["mean"], 4),
            "brier": round(s["brier"]["mean"], 5),
        }

    payload = {
        "meta": {
            "n_total": len(planets),
            "n_labeled": int(len(df_comp_lab)),
            "n_recent": int(len(df_comp_rec)),
            "n_habitable": int(df_comp_lab["y_habitable"].sum()),
            "n_conservative": int((df_comp_lab["y_habitable_3class"] == 1).sum()),
            "n_optimistic": int((df_comp_lab["y_habitable_3class"] == 2).sum()),
            "benchmarks": {
                "ps_default": {
                    "deep_ensemble": _extract_kpi(bench_def, "v4_deep_ensemble"),
                    "hybrid_ensemble": _extract_kpi(bench_def, "v4_hybrid_ensemble"),
                    "baseline_mlp": _extract_kpi(bench_def, "v0_original_mlp"),
                },
                "pscomppars": {
                    "deep_ensemble": _extract_kpi(bench_comp, "v4_deep_ensemble"),
                    "hybrid_ensemble": _extract_kpi(bench_comp, "v4_hybrid_ensemble"),
                    "baseline_mlp": _extract_kpi(bench_comp, "v0_original_mlp"),
                },
            },
        },
        "planets": planets,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))

    print(
        f"Exported {len(planets)} planets ({len(df_comp_lab)} labeled + {len(df_comp_rec)} recent) "
        f"to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)"
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Export catalog JSON and ONNX models for browser 3D explorer.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    df_def_lab, _ = build_crossmatched_dataset(args.data_dir, nasa_source="ps_default")
    df_comp_lab, _ = build_crossmatched_dataset(args.data_dir, nasa_source="pscomppars")

    _, baseline_mlp, _, feature_names_legacy = export_onnx_models(
        df_def_lab,
        df_comp_lab,
        out_dir=args.docs_dir / "models",
    )
    export_catalog_json(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        out_path=args.docs_dir / "data" / "planets.json",
        baseline_mlp=baseline_mlp,
        feature_names_legacy=feature_names_legacy,
    )


if __name__ == "__main__":
    main()
