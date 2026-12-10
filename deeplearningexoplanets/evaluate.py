"""End-to-end evaluation harness: repeated system-grouped CV, temporal holdout, and candidate screening."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from deeplearningexoplanets.data import ORIGINAL_RAW_FEATURES, build_crossmatched_dataset
from deeplearningexoplanets.metrics import (
    compute_binary_metrics,
    compute_esi_metrics,
    paired_significance_test,
)
from deeplearningexoplanets.train import (
    ExperimentSpec,
    FoldPrediction,
    fit_and_predict_fold,
    get_ablation_specs,
)


def _make_repeated_splits(
    df: pd.DataFrame, n_splits: int = 5, n_repeats: int = 5, base_seed: int = 42
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Generate deterministic system-grouped stratified splits (no host star leaks across folds)."""
    y = df["y_habitable"].to_numpy(dtype=int)
    groups = df["hostname"].fillna("unknown").astype(str).to_numpy()
    splits = []
    for rep in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + rep * 17)
        for fold, (tr_idx, te_idx) in enumerate(sgkf.split(df, y, groups)):
            splits.append((rep, fold, tr_idx, te_idx))
    return splits


def _aggregate_fold_metrics(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = sorted({k for m in fold_metrics for k in m.keys()})
    summary: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([m.get(k, np.nan) for m in fold_metrics], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            summary[k] = {"mean": float("nan"), "std": float("nan")}
        else:
            summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
    return summary


def _eval_single_split_worker(payload: tuple) -> dict:
    """Worker evaluating all ExperimentSpecs + ensembles on one (repeat, fold) split."""
    torch.set_num_threads(1)
    rep, fold, tr_idx, te_idx, df, specs, base_seed, device = payload

    df_tr = df.iloc[tr_idx].reset_index(drop=True)
    df_te = df.iloc[te_idx].reset_index(drop=True)
    y_te = df_te["y_habitable"].to_numpy(dtype=int)

    fold_preds: dict[str, FoldPrediction] = {}
    metrics_out: dict[str, dict[str, float]] = {}
    probs_out: dict[str, np.ndarray] = {}
    esi_out: dict[str, np.ndarray] = {}

    for s_i, spec in enumerate(specs):
        seed = base_seed + rep * 100 + fold * 10 + s_i
        pred = fit_and_predict_fold(spec, df_tr, df_te, seed=seed, device=device)
        fold_preds[spec.name] = pred
        metrics_out[spec.name] = pred.metrics
        probs_out[spec.name] = pred.probs
        if pred.esi_pred is not None:
            esi_out[spec.name] = pred.esi_pred

    if "v3b_tabresnet_full_mt" in fold_preds and "v3c_fttransformer_full_mt" in fold_preds:
        p_res = fold_preds["v3b_tabresnet_full_mt"]
        p_ftt = fold_preds["v3c_fttransformer_full_mt"]
        ens_prob = 0.5 * p_res.probs + 0.5 * p_ftt.probs
        ens_thr = 0.5 * (p_res.threshold + p_ftt.threshold)
        ens_m = compute_binary_metrics(y_te, ens_prob, threshold=ens_thr)
        if p_res.esi_pred is not None and p_ftt.esi_pred is not None:
            ens_esi = 0.5 * p_res.esi_pred + 0.5 * p_ftt.esi_pred
            ens_m.update(compute_esi_metrics(df_te["y_esi"].to_numpy(dtype=np.float64), ens_esi))
            esi_out["v4_deep_ensemble"] = ens_esi
        metrics_out["v4_deep_ensemble"] = ens_m
        probs_out["v4_deep_ensemble"] = ens_prob

        if "ref_histgbdt_full" in fold_preds:
            p_gb = fold_preds["ref_histgbdt_full"]
            hyb_prob = (p_res.probs + p_ftt.probs + p_gb.probs) / 3.0
            hyb_thr = (p_res.threshold + p_ftt.threshold + p_gb.threshold) / 3.0
            hyb_m = compute_binary_metrics(y_te, hyb_prob, threshold=hyb_thr)
            metrics_out["v4_hybrid_ensemble"] = hyb_m
            probs_out["v4_hybrid_ensemble"] = hyb_prob

    return {
        "rep": rep,
        "fold": fold,
        "te_idx": te_idx,
        "metrics": metrics_out,
        "probs": probs_out,
        "esi": esi_out,
    }


def run_legacy_dropna_audit(df: pd.DataFrame) -> dict[str, float]:
    """Audit what survives if we apply the original notebook's dropna(subset=11 features)."""
    complete = df[ORIGINAL_RAW_FEATURES].notna().all(axis=1)
    y = df["y_habitable"].to_numpy(dtype=int)
    n_total = len(df)
    n_surv = int(complete.sum())
    n_hab_total = int(y.sum())
    n_hab_surv = int(y[complete.to_numpy()].sum())
    return {
        "n_total_planets": n_total,
        "n_complete_surviving": n_surv,
        "pct_planets_dropped": round(100.0 * (1.0 - n_surv / max(1, n_total)), 2),
        "n_habitable_total": n_hab_total,
        "n_habitable_surviving": n_hab_surv,
        "pct_habitable_lost": round(100.0 * (1.0 - n_hab_surv / max(1, n_hab_total)), 2),
        "max_possible_recall_if_dropna": round(n_hab_surv / max(1, n_hab_total), 4),
    }


def run_cv_benchmark(
    df: pd.DataFrame,
    specs: list[ExperimentSpec],
    n_splits: int = 5,
    n_repeats: int = 5,
    base_seed: int = 42,
    device: str = "cpu",
    workers: int = 5,
) -> dict:
    """Evaluate all ExperimentSpecs + Deep Ensemble on identical repeated system-grouped CV folds."""
    splits = _make_repeated_splits(df, n_splits=n_splits, n_repeats=n_repeats, base_seed=base_seed)
    all_names = [s.name for s in specs] + ["v4_deep_ensemble", "v4_hybrid_ensemble"]

    per_model_folds: dict[str, list[dict[str, float]]] = {name: [] for name in all_names}
    oof_probs: dict[str, np.ndarray] = {name: np.zeros(len(df), dtype=np.float64) for name in all_names}
    oof_counts = np.zeros(len(df), dtype=np.float64)
    oof_esi: dict[str, np.ndarray] = {
        "v3b_tabresnet_full_mt": np.zeros(len(df), dtype=np.float64),
        "v3c_fttransformer_full_mt": np.zeros(len(df), dtype=np.float64),
        "v4_deep_ensemble": np.zeros(len(df), dtype=np.float64),
    }

    t0 = time.time()
    payloads = [
        (rep, fold, tr_idx, te_idx, df, specs, base_seed, device)
        for (rep, fold, tr_idx, te_idx) in splits
    ]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_eval_single_split_worker, payloads))
    else:
        results = [_eval_single_split_worker(p) for p in payloads]

    # Results preserve exact deterministic split order
    for r in results:
        te_idx = r["te_idx"]
        oof_counts[te_idx] += 1.0
        for name, m in r["metrics"].items():
            per_model_folds[name].append(m)
        for name, p in r["probs"].items():
            oof_probs[name][te_idx] += p
        for name, e in r["esi"].items():
            if name in oof_esi:
                oof_esi[name][te_idx] += e

    print(f"  Completed {n_repeats}x{n_splits} ({len(splits)} folds) in {time.time() - t0:.1f}s (workers={workers})")

    for name in oof_probs:
        oof_probs[name] = oof_probs[name] / np.maximum(oof_counts, 1.0)
    for name in oof_esi:
        oof_esi[name] = oof_esi[name] / np.maximum(oof_counts, 1.0)

    summaries = {name: _aggregate_fold_metrics(fm) for name, fm in per_model_folds.items() if fm}

    # Paired statistical significance against v0_original_mlp AND classical/GBDT baselines
    sig_tables: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for ref_name in ("v0_original_mlp", "ref_logreg_full", "ref_rf_full", "ref_histgbdt_full"):
        if ref_name not in per_model_folds or not per_model_folds[ref_name]:
            continue
        sig_tables[ref_name] = {}
        for name, fm in per_model_folds.items():
            if not fm or name == ref_name:
                continue
            sig_tables[ref_name][name] = {}
            for metric in ("pr_auc", "roc_auc", "f1", "mcc", "recall_at_2pct", "brier", "ece"):
                b_vals = np.array([m[metric] for m in per_model_folds[ref_name]], dtype=np.float64)
                c_vals = np.array([m[metric] for m in fm], dtype=np.float64)
                higher = metric not in ("brier", "ece")
                sig_tables[ref_name][name][metric] = paired_significance_test(
                    b_vals, c_vals, higher_is_better=higher
                )

    y_all = df["y_habitable"].to_numpy(dtype=int)
    oof_pooled = {}
    for name, probs in oof_probs.items():
        if not per_model_folds.get(name):
            continue
        mean_thr = float(np.mean([m["threshold"] for m in per_model_folds[name]]))
        m_pool = compute_binary_metrics(y_all, probs, threshold=mean_thr)
        if name in oof_esi and np.any(oof_esi[name] > 0):
            m_pool.update(compute_esi_metrics(df["y_esi"].to_numpy(dtype=np.float64), oof_esi[name]))
        oof_pooled[name] = m_pool

    return {
        "n_planets": int(len(df)),
        "n_host_stars": int(df["hostname"].nunique()),
        "n_habitable": int(df["y_habitable"].sum()),
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "total_folds": len(splits),
        "legacy_dropna_audit": run_legacy_dropna_audit(df),
        "summaries": summaries,
        "per_model_folds": per_model_folds,
        "significance_vs_v0": sig_tables.get("v0_original_mlp", {}),
        "significance_tables": sig_tables,
        "oof_pooled": oof_pooled,
        "oof_probs": oof_probs,
        "oof_esi": oof_esi,
    }


def run_temporal_holdout(
    df: pd.DataFrame,
    specs: list[ExperimentSpec],
    cutoff_year: int = 2020,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
    device: str = "cpu",
) -> dict:
    """Chronological holdout: train strictly on disc_year <= cutoff_year, test on unseen > cutoff_year."""
    tr_mask = df["disc_year"] <= cutoff_year
    te_mask = df["disc_year"] > cutoff_year
    df_tr = df.loc[tr_mask].reset_index(drop=True)
    df_te_all = df.loc[te_mask].reset_index(drop=True)

    train_hosts = set(df_tr["hostname"].dropna().astype(str))
    unseen_host_mask = ~df_te_all["hostname"].astype(str).isin(train_hosts)
    df_te_unseen_hosts = df_te_all.loc[unseen_host_mask].reset_index(drop=True)

    y_all = df_te_all["y_habitable"].to_numpy(dtype=int)
    y_unseen = df_te_unseen_hosts["y_habitable"].to_numpy(dtype=int)

    results_all: dict[str, dict[str, float]] = {}
    results_unseen: dict[str, dict[str, float]] = {}
    probs_store: dict[str, np.ndarray] = {}
    thr_store: dict[str, float] = {}

    for spec in specs:
        p_seeds, t_seeds = [], []
        for s in seeds:
            pred = fit_and_predict_fold(spec, df_tr, df_te_all, seed=s, device=device)
            p_seeds.append(pred.probs)
            t_seeds.append(pred.threshold)
        p_mean = np.mean(p_seeds, axis=0)
        thr_mean = float(np.mean(t_seeds))
        probs_store[spec.name] = p_mean
        thr_store[spec.name] = thr_mean
        results_all[spec.name] = compute_binary_metrics(y_all, p_mean, threshold=thr_mean)
        results_unseen[spec.name] = compute_binary_metrics(
            y_unseen, p_mean[unseen_host_mask.to_numpy()], threshold=thr_mean
        )

    if "v3b_tabresnet_full_mt" in probs_store and "v3c_fttransformer_full_mt" in probs_store:
        p_ens = 0.5 * probs_store["v3b_tabresnet_full_mt"] + 0.5 * probs_store["v3c_fttransformer_full_mt"]
        t_ens = 0.5 * (thr_store["v3b_tabresnet_full_mt"] + thr_store["v3c_fttransformer_full_mt"])
        results_all["v4_deep_ensemble"] = compute_binary_metrics(y_all, p_ens, threshold=t_ens)
        results_unseen["v4_deep_ensemble"] = compute_binary_metrics(
            y_unseen, p_ens[unseen_host_mask.to_numpy()], threshold=t_ens
        )
        if "ref_histgbdt_full" in probs_store:
            p_hyb = (
                probs_store["v3b_tabresnet_full_mt"]
                + probs_store["v3c_fttransformer_full_mt"]
                + probs_store["ref_histgbdt_full"]
            ) / 3.0
            t_hyb = (
                thr_store["v3b_tabresnet_full_mt"]
                + thr_store["v3c_fttransformer_full_mt"]
                + thr_store["ref_histgbdt_full"]
            ) / 3.0
            results_all["v4_hybrid_ensemble"] = compute_binary_metrics(y_all, p_hyb, threshold=t_hyb)
            results_unseen["v4_hybrid_ensemble"] = compute_binary_metrics(
                y_unseen, p_hyb[unseen_host_mask.to_numpy()], threshold=t_hyb
            )

    return {
        "cutoff_year": cutoff_year,
        "n_train": int(len(df_tr)),
        "n_train_habitable": int(df_tr["y_habitable"].sum()),
        "n_test_all": int(len(df_te_all)),
        "n_test_all_habitable": int(y_all.sum()),
        "n_test_unseen_hosts": int(len(df_te_unseen_hosts)),
        "n_test_unseen_hosts_habitable": int(y_unseen.sum()),
        "metrics_all_post_cutoff": results_all,
        "metrics_unseen_hosts_post_cutoff": results_unseen,
    }


def screen_recent_discoveries(
    df_labeled: pd.DataFrame,
    df_recent: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
    device: str = "cpu",
) -> pd.DataFrame:
    """Train calibrated v4_deep_ensemble on all labeled planets and rank post-HWC discoveries."""
    specs_by_name = {s.name: s for s in get_ablation_specs()}
    res_spec = specs_by_name["v3b_tabresnet_full_mt"]
    ftt_spec = specs_by_name["v3c_fttransformer_full_mt"]

    probs_res, probs_ftt, esis = [], [], []
    for s in seeds:
        pr = fit_and_predict_fold(res_spec, df_labeled, df_recent, seed=s, device=device)
        pf = fit_and_predict_fold(ftt_spec, df_labeled, df_recent, seed=s + 50, device=device)
        probs_res.append(pr.probs)
        probs_ftt.append(pf.probs)
        if pr.esi_pred is not None and pf.esi_pred is not None:
            esis.append(0.5 * pr.esi_pred + 0.5 * pf.esi_pred)

    p_res_m = np.mean(probs_res, axis=0)
    p_ftt_m = np.mean(probs_ftt, axis=0)
    p_ens = 0.5 * p_res_m + 0.5 * p_ftt_m
    p_std = np.std(np.vstack(probs_res + probs_ftt), axis=0)
    esi_mean = np.mean(esis, axis=0) if esis else np.full(len(df_recent), np.nan)

    out = df_recent[
        [
            "pl_name",
            "hostname",
            "disc_year",
            "discoverymethod",
            "pl_rade",
            "pl_bmasse",
            "pl_orbper",
            "pl_insol",
            "pl_eqt",
            "st_teff",
            "sy_dist",
        ]
    ].copy()
    out["hab_prob_ensemble"] = p_ens
    out["hab_prob_std"] = p_std
    out["hab_prob_resnet"] = p_res_m
    out["hab_prob_ftt"] = p_ftt_m
    out["pred_esi"] = esi_mean
    return out.sort_values("hab_prob_ensemble", ascending=False).reset_index(drop=True)


def print_summary_table(title: str, summaries: dict, sig_tables: dict | None = None) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Model':<27} {'PR-AUC':>13} {'ROC-AUC':>13} {'F1':>13} "
        f"{'MCC':>13} {'R@2%':>11} {'Brier':>9} {'ECE':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, s in summaries.items():
        pr = f"{s['pr_auc']['mean']:.4f}±{s['pr_auc']['std']:.3f}"
        roc = f"{s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.3f}"
        f1 = f"{s['f1']['mean']:.4f}±{s['f1']['std']:.3f}"
        mcc = f"{s['mcc']['mean']:.4f}±{s['mcc']['std']:.3f}"
        r2 = f"{s['recall_at_2pct']['mean']:.4f}"
        br = f"{s['brier']['mean']:.5f}"
        ec = f"{s['ece']['mean']:.4f}"
        print(f"{name:<27} {pr:>13} {roc:>13} {f1:>13} {mcc:>13} {r2:>11} {br:>9} {ec:>8}")

    if sig_tables and "v0_original_mlp" in sig_tables:
        print("\nPaired Significance vs v0_original_mlp (PR-AUC):")
        for name, m_dict in sig_tables["v0_original_mlp"].items():
            st = m_dict["pr_auc"]
            print(
                f"  {name:<27} Δ={st['mean_delta']:+.4f} "
                f"[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}] "
                f"wins={st['wins']}/{st['n']} "
                f"p_t={st['p_ttest']:.2e} p_w={st['p_wilcoxon']:.2e}"
            )
    if sig_tables and "ref_histgbdt_full" in sig_tables:
        print("\nPaired Significance vs ref_histgbdt_full (PR-AUC):")
        for name in ("v3b_tabresnet_full_mt", "v3c_fttransformer_full_mt", "v4_deep_ensemble", "v4_hybrid_ensemble"):
            if name in sig_tables["ref_histgbdt_full"]:
                st = sig_tables["ref_histgbdt_full"][name]["pr_auc"]
                print(
                    f"  {name:<27} Δ={st['mean_delta']:+.4f} "
                    f"[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}] "
                    f"wins={st['wins']}/{st['n']} "
                    f"p_t={st['p_ttest']:.2e} p_w={st['p_wilcoxon']:.2e}"
                )
    if sig_tables and "ref_rf_full" in sig_tables:
        print("\nPaired Significance vs ref_rf_full (PR-AUC):")
        for name in ("v3b_tabresnet_full_mt", "v3c_fttransformer_full_mt", "v4_deep_ensemble", "v4_hybrid_ensemble"):
            if name in sig_tables["ref_rf_full"]:
                st = sig_tables["ref_rf_full"][name]["pr_auc"]
                print(
                    f"  {name:<27} Δ={st['mean_delta']:+.4f} "
                    f"[{st['ci_low']:+.4f}, {st['ci_high']:+.4f}] "
                    f"wins={st['wins']}/{st['n']} "
                    f"p_t={st['p_ttest']:.2e} p_w={st['p_wilcoxon']:.2e}"
                )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run exoplanet habitability benchmarks and ablation study.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--sources", nargs="+", default=["ps_default", "pscomppars"])
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--skip-temporal", action="store_true")
    parser.add_argument("--screen-recent", action="store_true")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    specs = get_ablation_specs()

    for src in args.sources:
        print(f"\n{'='*70}\nBenchmarking dataset: {src} ({args.repeats}x{args.splits} system-grouped CV)\n{'='*70}")
        df_labeled, df_recent = build_crossmatched_dataset(args.data_dir, nasa_source=src)

        cv_res = run_cv_benchmark(
            df_labeled,
            specs=specs,
            n_splits=args.splits,
            n_repeats=args.repeats,
            workers=args.workers,
        )
        print_summary_table(f"{src} — Repeated System-Grouped CV", cv_res["summaries"], cv_res["significance_tables"])
        print("Legacy dropna audit:", json.dumps(cv_res["legacy_dropna_audit"]))

        report = {k: v for k, v in cv_res.items() if k not in ("oof_probs", "oof_esi")}
        if not args.skip_temporal:
            print(f"\nRunning chronological holdout (train <= 2020, test >= 2021) on {src}...")
            temp_res = run_temporal_holdout(df_labeled, specs=specs, cutoff_year=2020)
            report["temporal_holdout"] = temp_res
            print(
                f"Temporal holdout (all >= 2021, N={temp_res['n_test_all']}, "
                f"pos={temp_res['n_test_all_habitable']}; "
                f"unseen hosts N={temp_res['n_test_unseen_hosts']}, pos={temp_res['n_test_unseen_hosts_habitable']}):"
            )
            for mname, mm in temp_res["metrics_all_post_cutoff"].items():
                mu = temp_res["metrics_unseen_hosts_post_cutoff"][mname]
                print(
                    f"  {mname:<27} ALL PR={mm['pr_auc']:.4f} ROC={mm['roc_auc']:.4f} F1={mm['f1']:.4f} "
                    f"| UNSEEN-HOST PR={mu['pr_auc']:.4f} F1={mu['f1']:.4f}"
                )

        oof_df = df_labeled[
            [
                "pl_name",
                "hostname",
                "disc_year",
                "discoverymethod",
                "y_habitable",
                "y_habitable_3class",
                "y_esi",
                "pl_rade",
                "pl_bmasse",
                "pl_insol",
                "pl_eqt",
                "st_teff",
            ]
        ].copy()
        for name, arr in cv_res["oof_probs"].items():
            oof_df[f"prob_{name}"] = arr
        for name, arr in cv_res["oof_esi"].items():
            oof_df[f"esi_{name}"] = arr
        oof_df.to_csv(args.results_dir / f"oof_{src}.csv", index=False)

        with open(args.results_dir / f"benchmark_{src}.json", "w") as f:
            json.dump(report, f, indent=2)

        if args.screen_recent and src == "pscomppars" and len(df_recent) > 0:
            print(f"\nScreening {len(df_recent)} newly confirmed post-HWC NASA planets...")
            df_recent_eval = df_recent.copy()
            df_recent_eval["y_habitable"] = 0
            df_recent_eval["y_habitable_3class"] = 0
            df_recent_eval["y_habzone_opt"] = 0
            df_recent_eval["y_habzone_con"] = 0
            df_recent_eval["y_esi"] = np.nan
            ranked = screen_recent_discoveries(df_labeled, df_recent_eval)
            ranked.to_csv(args.results_dir / "recent_candidates_ranked.csv", index=False)
            print("\nTop 15 newly confirmed post-March-2024 potentially habitable candidates:")
            print(
                ranked.head(15)[
                    ["pl_name", "disc_year", "pl_rade", "pl_bmasse", "pl_insol", "pl_eqt", "st_teff", "hab_prob_ensemble", "pred_esi"]
                ].to_string(index=False)
            )


if __name__ == "__main__":
    main()
