"""Publication-grade benchmark, calibration, habitable-zone, and discovery visualizations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from deeplearningexoplanets.features import extract_feature_frame, kopparapu_hz_fluxes

MODEL_LABELS = {
    "v0_original_mlp": "Standard MLP (Raw 12)",
    "v1_clean_mlp": "MLP + Focal & Cal",
    "v2a_log12_mlp": "MLP + Log10 Scaling",
    "v2b_physics_core_mlp": "MLP + Core Physics",
    "v3a_tabresnet_core_mt": "PLR-TabResNet (Core Phys)",
    "v3b_tabresnet_full_mt": "PLR-TabResNet (Full Phys)",
    "v3c_fttransformer_full_mt": "FT-Transformer (Full Phys)",
    "ref_logreg_full": "Logistic Regression",
    "ref_rf_full": "Random Forest",
    "ref_histgbdt_full": "HistGradientBoosting",
    "v4_deep_ensemble": "Deep Ensemble (ResNet+FTT)",
    "v4_hybrid_ensemble": "Hybrid Ensemble (DL+GBDT)",
}

MODEL_ORDER = [
    "v4_hybrid_ensemble",
    "v4_deep_ensemble",
    "v3c_fttransformer_full_mt",
    "v3b_tabresnet_full_mt",
    "ref_rf_full",
    "ref_histgbdt_full",
    "ref_logreg_full",
    "v3a_tabresnet_core_mt",
    "v2b_physics_core_mlp",
    "v2a_log12_mlp",
    "v0_original_mlp",
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#cccccc",
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
        }
    )


def plot_benchmark_summary(results_dir: Path) -> Path:
    """Create 4-panel standalone benchmark summary comparing deep learning & tabular baselines."""
    _setup_style()
    with open(results_dir / "benchmark_ps_default.json") as f:
        rep_def = json.load(f)
    with open(results_dir / "benchmark_pscomppars.json") as f:
        rep_comp = json.load(f)
    oof_def = pd.read_csv(results_dir / "oof_ps_default.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))

    # --- Panel A: PR-AUC Across Model Families & Feature Regimes ---
    ax = axes[0, 0]
    models = [m for m in MODEL_ORDER if m in rep_def["summaries"]]
    y_pos = np.arange(len(models))
    h = 0.38
    def_means = [rep_def["summaries"][m]["pr_auc"]["mean"] for m in models]
    def_stds = [rep_def["summaries"][m]["pr_auc"]["std"] for m in models]
    comp_means = [rep_comp["summaries"][m]["pr_auc"]["mean"] for m in models]
    comp_stds = [rep_comp["summaries"][m]["pr_auc"]["std"] for m in models]

    ax.barh(
        y_pos - h / 2,
        def_means,
        height=h,
        xerr=def_stds,
        color="#2563eb",
        alpha=0.88,
        capsize=2.5,
        label="NASA ps_default (single-paper, up to 88% missing)",
    )
    ax.barh(
        y_pos + h / 2,
        comp_means,
        height=h,
        xerr=comp_stds,
        color="#0d9488",
        alpha=0.85,
        capsize=2.5,
        label="NASA pscomppars (composite parameters)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models])
    ax.set_ylim(len(models) + 0.9, -0.6)
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("PR-AUC (Average Precision, 5×5 System-Grouped CV)")
    ax.set_title("A. Model & Feature Comparison Across NASA Catalogs")
    for idx, (dm, ds, cm, cs) in enumerate(zip(def_means, def_stds, comp_means, comp_stds)):
        ax.text(min(dm + ds + 0.012, 1.04), idx - h / 2, f"{dm:.3f}", va="center", fontsize=7.5, color="#1e3a8a")
        ax.text(min(cm + cs + 0.012, 1.04), idx + h / 2, f"{cm:.3f}", va="center", fontsize=7.5, color="#115e59")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    # --- Panel B: Out-of-Fold Precision-Recall Curves on ps_default ---
    ax = axes[0, 1]
    y_true = oof_def["y_habitable"].to_numpy(dtype=int)
    pr_curves = [
        ("v4_hybrid_ensemble", "#0f172a", "-", 2.4),
        ("v4_deep_ensemble", "#1d4ed8", "-", 2.5),
        ("v3c_fttransformer_full_mt", "#16a34a", "-", 2.0),
        ("ref_rf_full", "#0ea5e9", "--", 1.8),
        ("ref_histgbdt_full", "#64748b", ":", 2.0),
        ("v3a_tabresnet_core_mt", "#8b5cf6", "-.", 1.8),
        ("v0_original_mlp", "#dc2626", "--", 1.7),
    ]
    for m, color, ls, lw in pr_curves:
        col = f"prob_{m}"
        if col not in oof_def.columns:
            continue
        prec, rec, _ = precision_recall_curve(y_true, oof_def[col].to_numpy())
        ap = rep_def["oof_pooled"][m]["pr_auc"]
        ax.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{MODEL_LABELS[m]} (OOF AP={ap:.3f})")
    ax.axhline(y_true.mean(), color="#94a3b8", linestyle=":", linewidth=1.2, label=f"Random baseline ({y_true.mean():.3f})")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Fraction of 70 PHL Habitable Worlds Found)")
    ax.set_ylabel("Precision")
    ax.set_title("B. Precision–Recall Curves on Strict ps_default (N = 5,565)")
    ax.legend(loc="lower left", frameon=True, fontsize=7.8)

    # --- Panel C: Standalone 25-Fold PR-AUC Distributions Across Model Families ---
    ax = axes[1, 0]
    box_models = [
        "v0_original_mlp",
        "v3a_tabresnet_core_mt",
        "ref_logreg_full",
        "ref_histgbdt_full",
        "ref_rf_full",
        "v3b_tabresnet_full_mt",
        "v3c_fttransformer_full_mt",
        "v4_deep_ensemble",
        "v4_hybrid_ensemble",
    ]
    short_names = [
        "Standard\nMLP",
        "PLR-ResNet\n(Core Phys)",
        "Logistic\nRegression",
        "HistGBDT",
        "Random\nForest",
        "PLR-ResNet\n(Full Phys)",
        "FT-\nTransformer",
        "Deep\nEnsemble",
        "Hybrid\nEnsemble",
    ]
    fold_vals = [
        np.array([x["pr_auc"] for x in rep_def["per_model_folds"][m]])
        for m in box_models
    ]
    bp = ax.boxplot(fold_vals, orientation="vertical", patch_artist=True, widths=0.55)
    palette = ["#fca5a5", "#c4b5fd", "#cbd5e1", "#94a3b8", "#7dd3fc", "#6ee7b7", "#34d399", "#3b82f6", "#1e3a8a"]
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
    for median in bp["medians"]:
        median.set_color("#111827")
        median.set_linewidth(1.8)
    ax.set_xticks(np.arange(1, len(short_names) + 1))
    ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.3)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Held-Out Fold PR-AUC (ps_default)")
    ax.set_title("C. 25-Fold PR-AUC Distribution Across Model Families")

    # --- Panel D: Telescope Screening Curve (Recall @ Top-K Candidates) ---
    ax = axes[1, 1]
    ks = np.arange(10, 260, 5)
    for m, color, ls, lw in [
        ("v4_hybrid_ensemble", "#0f172a", "-", 2.4),
        ("v4_deep_ensemble", "#1d4ed8", "-", 2.5),
        ("v3c_fttransformer_full_mt", "#16a34a", "-", 2.0),
        ("ref_histgbdt_full", "#64748b", ":", 2.0),
        ("v3a_tabresnet_core_mt", "#8b5cf6", "-.", 1.9),
        ("v0_original_mlp", "#dc2626", "--", 1.8),
    ]:
        probs = oof_def[f"prob_{m}"].to_numpy()
        order = np.argsort(-probs)
        recalls = [y_true[order[:k]].sum() / y_true.sum() for k in ks]
        ax.plot(ks, np.array(recalls) * 100.0, color=color, linestyle=ls, linewidth=lw, label=MODEL_LABELS[m])
    ax.axvline(70, color="#475569", linestyle=":", linewidth=1.1, label="70 total habitable worlds")
    ax.axvline(111, color="#0f172a", linestyle="--", linewidth=1.0, alpha=0.6, label="Top 2% budget (111 planets)")
    ax.set_xlim(10, 250)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Telescope Follow-Up Budget (Top-K Ranked Planets out of 5,565)")
    ax.set_ylabel("Habitable Worlds Recovered (%)")
    ax.set_title("D. Telescope Target Screening Efficiency (ps_default OOF)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.suptitle(
        "Earth-like Exoplanet Identification Using Deep Learning — Benchmark Overview",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = results_dir / "benchmark_summary.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_habitable_zone_and_esi(results_dir: Path, data_dir: Path) -> Path:
    """Create 2-panel astrophysical HZ map + multi-task ESI regression plot."""
    _setup_style()
    oof = pd.read_csv(results_dir / "oof_pscomppars.csv")
    raw_comp = pd.read_csv(data_dir / "raw" / "nasa_pscomppars.csv")
    merged = oof.merge(
        raw_comp[
            [
                "pl_name",
                "pl_orbper",
                "pl_orbsmax",
                "pl_orbeccen",
                "st_rad",
                "st_mass",
                "st_met",
                "st_logg",
                "st_lum",
                "sy_dist",
                "sy_pnum",
                "sy_snum",
                "pl_bmassprov",
                "pl_dens",
            ]
        ],
        on="pl_name",
        how="left",
    )
    feats = extract_feature_frame(merged, "physics_full")
    insol_rec = 10.0 ** feats["log_pl_insol"].to_numpy()
    teff = merged["st_teff"].to_numpy(dtype=np.float64)
    prob = merged["prob_v4_deep_ensemble"].to_numpy()
    y_hab = merged["y_habitable"].to_numpy(dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))

    # --- Panel A: Kopparapu Habitable Zone & Deep Ensemble OOF Probabilities ---
    ax = axes[0]
    t_grid = np.linspace(2600, 7200, 300)
    hz = kopparapu_hz_fluxes(t_grid)
    ax.fill_betweenx(t_grid, hz["hz_early_mars"], hz["hz_recent_venus"], color="#bbf7d0", alpha=0.45, label="Optimistic HZ (Kopparapu)")
    ax.fill_betweenx(t_grid, hz["hz_max_gh"], hz["hz_runaway_gh"], color="#4ade80", alpha=0.45, label="Conservative HZ (Kopparapu)")

    valid = np.isfinite(insol_rec) & np.isfinite(teff) & (insol_rec > 1e-2) & (insol_rec < 1e3) & (teff >= 2400) & (teff <= 7500)
    neg = valid & (y_hab == 0)
    pos = valid & (y_hab == 1)

    ax.scatter(insol_rec[neg], teff[neg], c=prob[neg], cmap="viridis", s=12, alpha=0.45, vmin=0, vmax=1, edgecolors="none")
    sc = ax.scatter(
        insol_rec[pos],
        teff[pos],
        c=prob[pos],
        cmap="viridis",
        s=58,
        alpha=0.95,
        vmin=0,
        vmax=1,
        edgecolors="#111827",
        linewidths=0.8,
        label="PHL Habitable Worlds (N = 70)",
        zorder=5,
    )
    ax.scatter([1.0], [5772.0], marker="*", s=220, color="#ef4444", edgecolors="#111827", linewidths=0.8, label="Earth", zorder=6)

    landmarks = [
        ("Kepler-186 f", (-18, 30)),
        ("TOI-700 d", (-118, 16)),
        ("Teegarden's Star b", (-142, 4)),
        ("Proxima Cen b", (24, -4)),
        ("TRAPPIST-1 e", (20, -14)),
    ]
    for lm, offset in landmarks:
        sub = merged.loc[merged["pl_name"] == lm]
        if len(sub) == 1:
            idx = sub.index[0]
            if np.isfinite(insol_rec[idx]) and np.isfinite(teff[idx]):
                ax.annotate(
                    f"{lm} ({prob[idx]:.2f})",
                    xy=(insol_rec[idx], teff[idx]),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#0f172a",
                    arrowprops=dict(arrowstyle="-", color="#475569", lw=0.8),
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#94a3b8", alpha=0.92),
                    zorder=7,
                )

    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlim(120, 0.03)
    ax.set_ylim(2400, 7200)
    ax.set_xlabel("Reconstructed Insolation Flux S / S⊕ (log scale, hotter ← → cooler)")
    ax.set_ylabel("Host Star Effective Temperature T_eff (K)")
    ax.set_title("A. Habitable Zone Landscape & Deep Ensemble OOF Probabilities")
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Out-of-Fold P(Habitable)")
    ax.legend(loc="upper left", frameon=True, fontsize=8)

    # --- Panel B: Multi-Task Predicted ESI vs True PHL ESI ---
    ax = axes[1]
    y_esi = merged["y_esi"].to_numpy(dtype=np.float64)
    p_esi = merged["esi_v4_deep_ensemble"].to_numpy(dtype=np.float64)
    ok = np.isfinite(y_esi) & np.isfinite(p_esi)
    rmse = float(np.sqrt(np.mean((y_esi[ok] - p_esi[ok]) ** 2)))
    from scipy.stats import spearmanr

    rho = float(spearmanr(y_esi[ok], p_esi[ok]).statistic)

    ax.scatter(y_esi[ok & (y_hab == 0)], p_esi[ok & (y_hab == 0)], s=10, alpha=0.35, color="#3b82f6", label="Non-habitable planets")
    ax.scatter(
        y_esi[ok & (y_hab == 1)],
        p_esi[ok & (y_hab == 1)],
        s=42,
        alpha=0.92,
        color="#16a34a",
        edgecolors="#111827",
        linewidths=0.6,
        label="PHL Habitable Worlds",
        zorder=5,
    )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Perfect identity (y = x)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Ground-Truth PHL Earth Similarity Index (P_ESI)")
    ax.set_ylabel("Multi-Task Predicted ESI (Out-of-Fold)")
    ax.set_title(f"B. Auxiliary Multi-Task ESI Prediction (RMSE = {rmse:.4f}, Spearman ρ = {rho:.4f})")
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    out_path = results_dir / "habitable_zone_map.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_temporal_and_candidates(results_dir: Path) -> Path:
    """Create 2-panel plot: chronological 2021-2024 holdout + top post-March-2024 candidates."""
    _setup_style()
    with open(results_dir / "benchmark_ps_default.json") as f:
        rep_def = json.load(f)
    with open(results_dir / "benchmark_pscomppars.json") as f:
        rep_comp = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.0))

    # --- Panel A: Chronological Holdout (Train <= 2020 -> Test >= 2021) ---
    ax = axes[0]
    t_models = [
        "v4_hybrid_ensemble",
        "v4_deep_ensemble",
        "v3c_fttransformer_full_mt",
        "v3b_tabresnet_full_mt",
        "ref_rf_full",
        "ref_histgbdt_full",
        "v3a_tabresnet_core_mt",
        "v2a_log12_mlp",
        "v0_original_mlp",
    ]
    def_t = rep_def["temporal_holdout"]["metrics_all_post_cutoff"]
    comp_t = rep_comp["temporal_holdout"]["metrics_all_post_cutoff"]
    y_pos = np.arange(len(t_models))
    h = 0.36
    vals_def = [def_t[m]["pr_auc"] for m in t_models]
    vals_comp = [comp_t[m]["pr_auc"] for m in t_models]

    ax.barh(y_pos - h / 2, vals_def, height=h, color="#2563eb", alpha=0.88, label="ps_default (≥2021 holdout)")
    ax.barh(y_pos + h / 2, vals_comp, height=h, color="#0d9488", alpha=0.85, label="pscomppars (≥2021 holdout)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS[m] for m in t_models])
    ax.set_ylim(len(t_models) + 0.8, -0.6)
    ax.set_xlim(0.0, 1.13)
    ax.set_xlabel("PR-AUC on Unseen Future Discoveries (2021–2024, N = 1,249, 13 Habitable)")
    ax.set_title("A. Chronological Generalization (Train ≤ 2020 → Test ≥ 2021)")
    for idx, (vd, vc) in enumerate(zip(vals_def, vals_comp)):
        ax.text(vd + 0.015, idx - h / 2, f"{vd:.3f}", va="center", fontsize=8, color="#1e3a8a")
        ax.text(vc + 0.015, idx + h / 2, f"{vc:.3f}", va="center", fontsize=8, color="#115e59")
    ax.legend(loc="lower right", frameon=True)

    # --- Panel B: Top Post-March-2024 Newly Confirmed Exoplanet Candidates ---
    ax = axes[1]
    cand_path = results_dir / "recent_candidates_ranked.csv"
    if cand_path.exists():
        cand = pd.read_csv(cand_path).head(12)
        y_c = np.arange(len(cand))
        probs = cand["hab_prob_ensemble"].to_numpy()
        stds = cand["hab_prob_std"].to_numpy()
        err_lo = np.minimum(stds, probs)
        err_hi = np.minimum(stds, 1.0 - probs)
        colors = ["#16a34a" if p >= 0.5 else "#3b82f6" for p in probs]
        ax.barh(y_c, probs, xerr=np.vstack([err_lo, err_hi]), color=colors, alpha=0.85, capsize=3)
        labels_c = []
        for _, row in cand.iterrows():
            r_str = f"{row['pl_rade']:.2f}R⊕" if pd.notna(row["pl_rade"]) else "R?"
            s_str = f"{row['pl_insol']:.2f}S⊕" if pd.notna(row["pl_insol"]) else "S?"
            yr = int(row["disc_year"]) if pd.notna(row["disc_year"]) else 0
            labels_c.append(f"{row['pl_name']} ({yr}, {r_str}, {s_str})")
        ax.set_yticks(y_c)
        ax.set_yticklabels(labels_c, fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.34)
        ax.set_xlabel("Calibrated Deep Ensemble Probability (± ensemble std, clipped to [0, 1])")
        ax.set_title("B. Top Newly Confirmed NASA Planets Not Yet in PHL HWC (N = 911)")
        for idx, (p, esi) in enumerate(zip(probs, cand["pred_esi"].to_numpy())):
            ax.text(1.03, idx, f"p={p:.2f} | ESI≈{esi:.2f}", va="center", fontsize=7.8, color="#111827")

    plt.tight_layout()
    out_path = results_dir / "temporal_and_candidates.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_overview_impact(results_dir: Path, data_dir: Path) -> Path:
    """Create a sleek, accessible 2-panel hero visual showing practical telescope & discovery value."""
    _setup_style()
    oof_def = pd.read_csv(results_dir / "oof_ps_default.csv")
    oof_comp = pd.read_csv(results_dir / "oof_pscomppars.csv")
    cand = pd.read_csv(results_dir / "recent_candidates_ranked.csv")
    raw_comp = pd.read_csv(data_dir / "raw" / "nasa_pscomppars.csv")

    y_true = oof_def["y_habitable"].to_numpy(dtype=int)
    n_total = len(y_true)
    n_pos = int(y_true.sum())
    k_top2 = max(1, int(round(0.02 * n_total)))  # 111 planets

    def _hits_at_k(df_oof: pd.DataFrame, col: str, k: int) -> int:
        order = np.argsort(-df_oof[col].to_numpy())
        return int(df_oof["y_habitable"].to_numpy(dtype=int)[order[:k]].sum())

    hits_random = n_pos * (k_top2 / n_total)
    hits_mlp = _hits_at_k(oof_def, "prob_v0_original_mlp", k_top2)
    hits_gbdt = _hits_at_k(oof_def, "prob_ref_histgbdt_full", k_top2)
    hits_deep_def = _hits_at_k(oof_def, "prob_v4_deep_ensemble", k_top2)
    hits_deep_comp = _hits_at_k(oof_comp, "prob_v4_deep_ensemble", k_top2)

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # --- Panel A: Practical Telescope Follow-Up Impact (Top 2% = 111 of 5,565 planets) ---
    ax = axes[0]
    labels = [
        "Deep Ensemble\n(Composite NASA)",
        "Deep Ensemble\n(Incomplete NASA,\n88% missing flux)",
        "HistGradientBoosting\n(Incomplete NASA)",
        "Standard MLP\n(Incomplete NASA)",
        "Random Search\n(No ML)",
    ]
    vals = [hits_deep_comp, hits_deep_def, hits_gbdt, hits_mlp, hits_random]
    colors = ["#0d9488", "#2563eb", "#64748b", "#f97316", "#cbd5e1"]
    y_pos = np.arange(len(labels))

    bars = ax.barh(y_pos, vals, height=0.56, color=colors, edgecolor="#1e293b", linewidth=0.5, alpha=0.92)
    ax.axvline(n_pos, color="#0f172a", linestyle="--", linewidth=1.2, alpha=0.65)
    ax.text(n_pos, -0.54, f"All {n_pos} habitable worlds", ha="center", va="bottom",
            fontsize=8.2, color="#0f172a", fontweight="bold")

    for idx, (bar, v) in enumerate(zip(bars, vals)):
        pct = 100.0 * v / n_pos
        if idx == len(vals) - 1:
            txt = f"~{v:.1f} / {n_pos}  ({pct:.1f}%)"
            x_txt = v + 1.8
        else:
            mult = (v / k_top2) / (n_pos / n_total)
            txt = f"{int(round(v))} / {n_pos}  ({pct:.1f}% · {mult:.0f}×)"
            x_txt = max(v + 1.8, n_pos + 1.8) if v >= 55 else v + 1.8
        ax.text(x_txt, idx, txt, va="center", ha="left", fontsize=8.8,
                fontweight="bold" if idx < 2 else "normal",
                color="#0f172a" if idx < 2 else "#334155")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.set_ylim(len(labels) - 0.35, -0.85)
    ax.set_xlim(0, 108)
    ax.set_xlabel(f"Habitable Worlds Captured in Model's Top-2% Shortlist ({k_top2} of {n_total:,} scored planets)")
    ax.set_title("A. Telescope Triage: 98% Less Follow-Up, 97–99% Recovery")

    # Subtle callout box in open lower-right area
    ax.text(
        0.98,
        0.05,
        "Model scores all 5,565 planets and ranks 68–69 of the 70\nhabitable worlds in its top-2% shortlist (111 targets),\nsaving 98% of follow-up telescope time (~49× speedup).",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", fc="#eff6ff", ec="#93c5fd", lw=1.0),
    )

    # --- Panel B: Real Exoplanet Landscape (Radius vs Incident Sunlight) + New 2025-2026 Finds ---
    ax = axes[1]
    merged = oof_comp.merge(
        raw_comp[["pl_name", "pl_orbper", "pl_orbsmax", "pl_orbeccen", "st_rad", "st_mass", "st_met", "st_logg", "st_lum", "sy_dist", "sy_pnum", "sy_snum", "pl_bmassprov", "pl_dens"]],
        on="pl_name",
        how="left",
    )
    feats = extract_feature_frame(merged, "physics_full")
    insol = 10.0 ** feats["log_pl_insol"].to_numpy()
    rade = 10.0 ** feats["log_pl_rade"].to_numpy()
    prob = merged["prob_v4_deep_ensemble"].to_numpy()
    y_hab = merged["y_habitable"].to_numpy(dtype=int)

    # Shaded Earth-like rocky + temperate zone guide
    ax.axvspan(0.25, 1.85, ymin=0.0, ymax=1.0, color="#dcfce7", alpha=0.35, zorder=0)
    ax.fill_between([0.25, 1.85], [0.5, 0.5], [2.5, 2.5], color="#86efac", alpha=0.30, label="Temperate Rocky Regime (0.5–2.5 R⊕)", zorder=1)

    valid = np.isfinite(insol) & np.isfinite(rade) & (insol > 1e-2) & (insol < 1e4) & (rade > 0.25) & (rade < 25)
    neg = valid & (y_hab == 0)
    pos = valid & (y_hab == 1)

    ax.scatter(insol[neg], rade[neg], s=10, color="#94a3b8", alpha=0.28, edgecolors="none", label="Other Confirmed Exoplanets (N = 5,495)", zorder=2)
    ax.scatter(insol[pos], rade[pos], s=44, color="#2563eb", alpha=0.88, edgecolors="white", linewidths=0.5, label="PHL Habitable Worlds Recovered (N = 70)", zorder=4)

    # Top newly confirmed 2025-2026 candidates flagged by our Deep Ensemble (p >= 0.90)
    top_new = cand.loc[(cand["hab_prob_ensemble"] >= 0.90) & cand["pl_insol"].notna() & cand["pl_rade"].notna()].copy()
    ax.scatter(
        top_new["pl_insol"],
        top_new["pl_rade"],
        marker="D",
        s=58,
        color="#16a34a",
        edgecolors="#052e16",
        linewidths=0.8,
        label=f"New 2025–2026 Candidates Flagged (N = {len(top_new)})",
        zorder=6,
    )

    # Earth marker
    ax.scatter([1.0], [1.0], marker="*", s=260, color="#ef4444", edgecolors="#111827", linewidths=0.9, label="Earth (Reference)", zorder=7)

    # Clean non-overlapping annotations for Earth + standout new 2025-2026 discoveries
    ann_specs = [
        ("Earth", 1.0, 1.0, (-72, -34), "#fee2e2", "#ef4444"),
        ("GJ 3378 b (2026)", 0.91, 1.32, (-128, 12), "#dcfce7", "#16a34a"),
        ("L 98-59 f (2025)", 1.10, 1.48, (-132, 34), "#dcfce7", "#16a34a"),
        ("Gl 725 B c (2026)", 0.4742, 1.66, (30, 32), "#dcfce7", "#16a34a"),
        ("HD 20794 f (2025)", 0.3746, 2.28, (24, 24), "#dcfce7", "#16a34a"),
    ]
    for label_txt, sx, ry, offset, fc, ec in ann_specs:
        ax.annotate(
            label_txt,
            xy=(sx, ry),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
            arrowprops=dict(arrowstyle="-", color="#334155", lw=0.85),
            bbox=dict(boxstyle="round,pad=0.22", fc=fc, ec=ec, alpha=0.94),
            zorder=8,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlim(5e3, 2e-2)
    ax.set_ylim(0.35, 22)
    ax.set_yticks([0.5, 1, 2, 4, 10, 20])
    ax.set_yticklabels(["0.5", "1 (Earth)", "2", "4", "10", "20"])
    ax.set_xlabel("Incident Sunlight S / S⊕ (log scale, hotter ← → cooler)")
    ax.set_ylabel("Planet Radius R / R⊕ (log scale)")
    ax.set_title("B. Real-World Discovery Map: 5,565 Planets & New 2025–2026 Candidates")
    ax.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.suptitle(
        "Earth-like Exoplanet Identification Using Deep Learning — Real-World Utility",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = results_dir / "overview_impact.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate benchmark and astrophysical summary plots.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    p0 = plot_overview_impact(args.results_dir, args.data_dir)
    p1 = plot_benchmark_summary(args.results_dir)
    p2 = plot_habitable_zone_and_esi(args.results_dir, args.data_dir)
    p3 = plot_temporal_and_candidates(args.results_dir)
    print(f"Saved plots:\n  {p0}\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
