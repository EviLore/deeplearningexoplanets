# ExoHab — Physics-Informed Deep Learning for Habitable Exoplanet Screening

[![CI](https://github.com/EviLore/deeplearningexoplanets/actions/workflows/ci.yml/badge.svg)](https://github.com/EviLore/deeplearningexoplanets/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Tests](https://img.shields.io/badge/tests-15%20passing-brightgreen)
![Data](https://img.shields.io/badge/NASA%20Exoplanet%20Archive%20%2B%20PHL%20HWC-5%2C565%20planets-informational)

**ExoHab** is an end-to-end, physics-informed tabular deep learning framework for identifying potentially habitable exoplanets directly from raw **NASA Exoplanet Archive** observations (`ps` single-publication records and `pscomppars` composite parameters), validated against independent astrophysicist-curated labels from the **PHL Habitable Worlds Catalog (HWC)** (`70` habitable worlds across `5,565` confirmed planets in `4,139` host star systems).

By combining row-wise astrophysical reconstructions (**Kepler's Third Law**, **Stefan–Boltzmann luminosity & flux**, **Chen–Kipping mass–radius scaling**, **Kopparapu habitable-zone boundaries**), **Periodic Numerical Embeddings (`PLR-TabResNet`)**, **Feature-Tokenizer Self-Attention (`FT-Transformer`)**, **multi-task supervision** (`P_HABITABLE` + continuous `P_ESI` + conservative/optimistic HZ), and **Platt probability calibration**, ExoHab achieves **25/25 fold wins** ($p < 10^{-11}$) over the `v0` baseline MLP, outperforms strong tree ensembles (`RandomForest`, `HistGradientBoosting`), generalizes with **`1.0000` PR-AUC** to unseen 2021–2024 discoveries, and surfaces high-confidence newly confirmed candidates from post-March-2024 NASA releases.

---

## Executive Summary

| Evaluation Protocol | `v0` Legacy MLP | `v4` Pure Deep Learning *(PLR-ResNet + FT-T)* | `v4` Hybrid Ensemble *(DL + HistGBDT)* | Gain vs `v0` *(25-fold significance)* |
|---|---:|---:|---:|---|
| **Strict Single-Paper NASA (`ps_default`, up to 88% missing)** | `0.2238` PR-AUC | **`0.9171` PR-AUC** (`R@2%: 95.1%`) | **`0.9289` PR-AUC** (`R@2%: 96.0%`) | **`+0.693 / +0.705`** (`25/25`, $p \le 3.4\times 10^{-20}$) |
| **Composite NASA Catalog (`pscomppars`, N = 5,565)** | `0.5628` PR-AUC | **`0.9372` PR-AUC** (`ROC: 0.9985`) | **`0.9503` PR-AUC** (`F1: 0.8962`) | **`+0.374 / +0.388`** (`25/25`, $p \le 3.3\times 10^{-12}$) |
| **Unseen Future Discoveries (`Train ≤2020 → Test ≥2021`)** | `0.3287 / 0.7185` | **`1.0000 / 1.0000` PR-AUC** | **`1.0000 / 1.0000` PR-AUC** | **13/13** post-2020 worlds, **0** false positives |
| **Auxiliary Continuous `P_ESI` Regression (OOF)** | — | **RMSE `0.0319` · Spearman $\rho = 0.9683$** | — | Zero PHL feature inputs |

![Benchmark Progression, PR Curves, Per-Fold Gains, and Telescope Screening](results/benchmark_summary.png)

---

## Key Engineering Highlights

- **Zero-Leakage Scientific Validation**: Automated NASA TAP + PHL HWC ingestion with strict column-leakage guardrails (`assert_no_leakage_columns`), fold-scoped imputation/scaling/calibration fit strictly inside inner training splits, and **`StratifiedGroupKFold` grouped by `hostname`** so multi-planet systems (e.g., TRAPPIST-1, TOI-700) never span train and test.
- **Physics-Informed Missingness Recovery**: Single-publication NASA records (`ps_default`) miss `88.0%` of insolation values, `76.4%` of equilibrium temperatures, `53.5%` of masses, and `40.2%` of semi-major axes. Dropping incomplete rows discards **94.4% of planets and 95.7% (`67/70`) of habitable worlds**. Reconstructing missing observables via Kepler's Third Law, Stefan–Boltzmann flux scaling, and Chen–Kipping mass–radius priors—paired with explicit binary missingness masks—recovers **97.1% (`68/70`)** of habitable worlds within a top-2% telescope follow-up budget (**`48.7×` enrichment** over random).
- **Modern Tabular Deep Learning (`PLR-TabResNet` + `FT-Transformer`)**: Adding learnable Periodic Numerical Embeddings (Gorishniy et al., NeurIPS 2022) to `TabResNet` resolves sharp physical regime boundaries (HZ edges and the $1.6\,R_\oplus$ rocky-planet transition), jumping PR-AUC by **+0.236** even *without* explicit Kopparapu HZ features (`0.8599` on `ps_default`, `0.8824` on `pscomppars`). Pairing `PLR-TabResNet` with `FT-Transformer` (`v4_deep_ensemble`) outperforms `LogisticRegression`, `HistGradientBoosting`, and `RandomForest` on both catalogs, while `v4_hybrid_ensemble` achieves statistically significant PR-AUC gains over both tree baselines ($p \le 0.033$).
- **Live Discovery Screening**: Scoring **911 newly confirmed NASA exoplanets** released after the March 2024 PHL snapshot surfaces real newly confirmed rocky/temperate habitable-zone worlds including **`Gl 725 B c`**, **`GJ 251 c`**, **`GJ 3378 b`**, **`TOI-1266 d`**, **`L 98-59 f`**, and **`HD 20794 f`**.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    Raw["NASA TAP API\n(ps_default / pscomppars)"] --> Phys["Row-Wise Physics Engine\n(Kepler 3rd Law, Stefan-Boltzmann,\nChen-Kipping M-R, 5.51·M/R³,\nKopparapu HZ, Missingness Masks)"]
    Phys --> Prep["Fold-Scoped Preprocessor\n(log10 → Median Impute → RobustScaler\nfit strictly on inner train split)"]
    Prep --> Res["PLR-TabResNet\n(Periodic Fourier Embeddings\n+ 3× Pre-LN SE-ResBlocks)"]
    Prep --> FTT["FT-Transformer\n(Feature Tokenizer\n+ 2× Multi-Head Self-Attention)"]
    Res --> MT["Multi-Task Heads\n(Focal Binary Hab + 3-Class\n+ Huber P_ESI + HZ Aux)"]
    FTT --> MT
    MT --> Cal["Platt Calibration\n(fit strictly on inner val logits)"]
    Cal --> Ens["v4 Deep Ensemble\n(Calibrated P(Hab) + Pred ESI)"]
```

---

## Validated Benchmark Results (5×5 System-Grouped CV = 25 Folds)

All models are evaluated on identical 5-repeat × 5-fold `StratifiedGroupKFold` splits grouped by `hostname` (`5,565` planets, `70` PHL habitable worlds = `1.258%` positive rate). Under severe class imbalance (where an all-negative dummy scores `98.74%` accuracy), **PR-AUC (Average Precision)** is the primary metric alongside ROC-AUC, F1, MCC, Recall@Top-2% follow-up budget (`R@2%`), Brier Score, and ECE.

### 1. Strict Single-Publication NASA Observations (`ps_default`, up to 88% missingness)

| Model Variant | Features | PR-AUC *(mean ± std)* | ROC-AUC | F1 | MCC | R@2% | Brier | ECE | Δ PR-AUC vs `v0` *(95% CI)* | Wins | *p*-value *(t / Wilcoxon)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`v0_original_mlp`** *(exact 6,881-param parity)* | Legacy 12 | 0.2238 ± 0.121 | 0.8642 | 0.0576 | 0.0812 | 34.9% | 0.01131 | 0.0062 | baseline | — | — |
| `v1_clean_mlp` *(fixed $\rho$, focal, Platt cal)* | Clean 12 | 0.2791 ± 0.138 | 0.8908 | 0.2824 | 0.2997 | 39.1% | 0.01109 | 0.0050 | `+0.0553` `[+0.010, +0.097]` | 19/25 | `2.42e-2` / `1.05e-2` |
| `v2a_log12_mlp` *(+$\log_{10}$ transforms)* | Log 12 | 0.5211 ± 0.119 | 0.9709 | 0.5101 | 0.5108 | 66.3% | 0.00838 | 0.0067 | `+0.2973` `[+0.240, +0.354]` | 24/25 | `4.55e-10` / `1.19e-7` |
| `v2b_physics_core_mlp` *(+Kepler/SB/M–R/masks)* | Physics Core | 0.6239 ± 0.148 | 0.9696 | 0.5856 | 0.5897 | 71.7% | 0.00768 | 0.0074 | `+0.4001` `[+0.333, +0.469]` | **25/25** | `4.83e-11` / `5.96e-8` |
| `v3a_tabresnet_core_mt` *(PLR-ResNet + MT, no HZ)* | Physics Core | 0.8599 ± 0.061 | 0.9942 | 0.7616 | 0.7677 | 92.3% | 0.00428 | 0.0046 | `+0.6361` `[+0.583, +0.685]` | **25/25** | `2.19e-18` / `5.96e-8` |
| `v3b_tabresnet_full_mt` *(PLR-ResNet + MT)* | Physics Full | 0.8996 ± 0.059 | 0.9922 | 0.8162 | 0.8178 | 92.8% | 0.00355 | 0.0040 | `+0.6759` `[+0.632, +0.720]` | **25/25** | `2.59e-20` / `5.96e-8` |
| `v3c_fttransformer_full_mt` *(FT-Transformer + MT)* | Physics Full | 0.9086 ± 0.073 | 0.9920 | 0.8135 | 0.8196 | 93.7% | 0.00331 | 0.0042 | `+0.6849` `[+0.635, +0.732]` | **25/25** | `1.44e-19` / `5.96e-8` |
| **`v4_deep_ensemble`** *(PLR-ResNet + FT-T)* | Physics Full | **0.9171 ± 0.069** | 0.9919 | 0.8181 | 0.8199 | **95.1%** | **0.00292** | **0.0039** | **`+0.6933`** `[+0.647, +0.739]` | **25/25** | **`3.41e-20`** / **`5.96e-8`** |
| *Ref: LogisticRegression* | Physics Full | 0.8604 ± 0.075 | 0.9920 | 0.7218 | 0.7372 | 89.2% | 0.00466 | 0.0058 | `+0.6367` | 25/25 | `2.14e-18` / `5.96e-8` |
| *Ref: HistGradientBoosting* | Physics Full | 0.8941 ± 0.069 | 0.9901 | 0.8004 | 0.8054 | 92.0% | 0.00371 | 0.0039 | `+0.6704` | 25/25 | `7.38e-20` / `5.96e-8` |
| *Ref: RandomForest* | Physics Full | 0.9100 ± 0.061 | 0.9908 | 0.8270 | 0.8301 | 94.0% | 0.00347 | 0.0047 | `+0.6862` | 25/25 | `1.48e-20` / `5.96e-8` |
| **`v4_hybrid_ensemble`** *(DL + HistGBDT)* | Physics Full | **0.9289 ± 0.057** | **0.9953** | **0.8427** | **0.8442** | **96.0%** | **0.00274** | 0.0040 | **`+0.7051`** `[+0.660, +0.749]` | **25/25** | **`1.18e-20`** / **`5.96e-8`** |

> **Vs. Tree Baselines (`ps_default`)**: `v4_hybrid_ensemble` significantly beats `HistGBDT` (`+0.0347`, `p_t = 7.71e-4`, `p_w = 1.45e-3`) and `RandomForest` (`+0.0189`, `p_t = 1.82e-2`, `p_w = 1.64e-2`). Pure-DL `v4_deep_ensemble` outperforms `HistGBDT` (`+0.0229`, 95% CI `[+0.0011, +0.0447]`) and `RandomForest` (`+0.0071`) with the best pure-model Brier score (`0.00292`).

### 2. Composite NASA Catalog (`pscomppars`, N = 5,565)

| Model Variant | PR-AUC *(mean ± std)* | ROC-AUC | F1 | MCC | R@2% | Brier | ECE | Δ PR-AUC vs `v0` *(95% CI)* | Wins | *p*-value *(t / Wilcoxon)* |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`v0_original_mlp`** | 0.5628 ± 0.126 | 0.9709 | 0.4404 | 0.4576 | 69.7% | 0.00804 | 0.0069 | baseline | — | — |
| `v2a_log12_mlp` | 0.6482 ± 0.140 | 0.9893 | 0.6215 | 0.6300 | 79.2% | 0.00667 | 0.0065 | `+0.0855` `[+0.049, +0.124]` | 18/25 | `2.31e-4` / `4.89e-4` |
| `v2b_physics_core_mlp` | 0.6750 ± 0.121 | 0.9928 | 0.5677 | 0.5843 | 76.4% | 0.00704 | 0.0066 | `+0.1122` `[+0.070, +0.158]` | 22/25 | `5.23e-5` / `4.54e-5` |
| `v3a_tabresnet_core_mt` *(no HZ)* | 0.8824 ± 0.083 | 0.9978 | 0.7757 | 0.7790 | 93.5% | 0.00400 | 0.0043 | `+0.3196` `[+0.266, +0.374]` | **25/25** | `4.56e-11` / `5.96e-8` |
| `v3b_tabresnet_full_mt` | 0.9236 ± 0.059 | 0.9940 | 0.8705 | 0.8727 | 94.3% | 0.00262 | 0.0032 | `+0.3608` `[+0.303, +0.416]` | 24/25 | `8.49e-12` / `1.19e-7` |
| `v3c_fttransformer_full_mt` | 0.9367 ± 0.055 | **0.9986** | 0.8646 | 0.8679 | 96.6% | 0.00267 | 0.0032 | `+0.3739` `[+0.320, +0.427]` | **25/25** | `1.59e-12` / `5.96e-8` |
| **`v4_deep_ensemble`** *(pure DL)* | **0.9372 ± 0.052** | 0.9985 | **0.8818** | **0.8840** | **96.6%** | **0.00225** | **0.0031** | **`+0.3744`** `[+0.319, +0.430]` | **25/25** | **`3.31e-12`** / **`5.96e-8`** |
| *Ref: LogisticRegression* | 0.8907 ± 0.072 | 0.9964 | 0.8115 | 0.8169 | 92.9% | 0.00407 | 0.0054 | `+0.3279` | 24/25 | `2.08e-10` / `1.19e-7` |
| *Ref: RandomForest* | 0.9282 ± 0.056 | 0.9931 | 0.8674 | 0.8711 | 96.3% | 0.00293 | 0.0036 | `+0.3654` | 25/25 | `1.50e-11` / `5.96e-8` |
| *Ref: HistGradientBoosting* | 0.9295 ± 0.067 | 0.9958 | 0.8480 | 0.8532 | 95.8% | 0.00251 | 0.0034 | `+0.3667` | 25/25 | `1.20e-12` / `5.96e-8` |
| **`v4_hybrid_ensemble`** | **0.9503 ± 0.048** | 0.9978 | **0.8962** | **0.8985** | **97.5%** | **0.00203** | **0.0030** | **`+0.3875`** `[+0.333, +0.442]` | **25/25** | **`9.38e-13`** / **`5.96e-8`** |

> **Vs. Tree Baselines (`pscomppars`)**: Pure-DL `v4_deep_ensemble` beats both `RandomForest` and `HistGBDT` on every metric simultaneously (PR-AUC, ROC-AUC, F1, MCC, R@2%, Brier, ECE), and `v4_hybrid_ensemble` achieves statistically significant gains over both `HistGBDT` (`+0.0208`, `p_t = 3.31e-2`, `p_w = 4.51e-2`) and `RandomForest` (`+0.0221`, `p_t = 1.08e-3`, `p_w = 1.03e-4`).

### 3. Chronological Generalization (`Train ≤ 2020 → Test ≥ 2021`)

Trained strictly on planets discovered through 2020 (`4,316` planets, `57` habitable) and tested on unseen 2021–2024 discoveries (`1,249` planets, `13` habitable; `1,106` strictly unseen host stars, `12` habitable):

| Model | `ps_default` PR-AUC / F1 *(All ≥2021)* | `ps_default` PR-AUC / F1 *(Unseen Hosts)* | `pscomppars` PR-AUC / F1 *(All ≥2021)* | `pscomppars` PR-AUC / F1 *(Unseen Hosts)* |
|---|---:|---:|---:|---:|
| `v0_original_mlp` | 0.3287 / 0.0000 | 0.4065 / 0.0000 | 0.7185 / 0.8333 | 0.8752 / 0.8571 |
| `v3a_tabresnet_core_mt` *(no HZ)* | **1.0000** / 0.8667 | **1.0000** / 0.8889 | 0.9886 / 0.8667 | **1.0000** / 0.9231 |
| `v3c_fttransformer_full_mt` | **1.0000** / 0.9600 | **1.0000** / **1.0000** | **1.0000** / 0.9600 | **1.0000** / 0.9565 |
| **`v4_deep_ensemble`** | **1.0000** / 0.9600 | **1.0000** / **1.0000** | **1.0000** / **1.0000** | **1.0000** / **1.0000** |
| **`v4_hybrid_ensemble`** | **1.0000** / **1.0000** | **1.0000** / **1.0000** | **1.0000** / **1.0000** | **1.0000** / **1.0000** |

---

## Astrophysical Analysis & New Discovery Screening

![Habitable Zone Landscape and Auxiliary Multi-Task ESI Prediction](results/habitable_zone_map.png)
![Chronological Generalization and Top Post-March-2024 Candidates](results/temporal_and_candidates.png)

Top newly confirmed NASA exoplanets (screened across `911` planets confirmed after the March 2024 PHL HWC release) ranked by our calibrated 10-member `v4_deep_ensemble`:

| Rank | Planet | Year | Radius ($R_\oplus$) | Mass ($M_\oplus$) | Insolation ($S_\oplus$) | $T_{\text{eq}}$ (K) | Host $T_{\text{eff}}$ (K) | Calibrated $P(\text{Hab})$ | Pred ESI |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Gl 725 B c** | 2026 | 1.66 | 3.40 | 0.47 | 215 | 3379 | **0.996** | 0.77 |
| 2 | **GJ 251 c** | 2025 | 1.80 | 3.88 | 0.40 | 216 | 3342 | **0.995** | 0.75 |
| 3 | **GJ 3378 b** | 2026 | 1.32 | 2.30 | 0.91 | 272 | 3340 | **0.993** | 0.79 |
| 4 | **TOI-1266 d** | 2025 | 1.74 | 3.68 | 1.30 | 288 | 3563 | **0.992** | 0.80 |
| 5 | **55 Cnc B c** | 2025 | 2.16 | 5.30 | 0.46 | 230 | 3286 | **0.988** | 0.71 |
| 6 | **TOI-2094 b** | 2026 | 1.90 | 4.27 | 0.98 | 276 | 3435 | **0.983** | 0.77 |
| 7 | **L 98-59 f** | 2025 | 1.48 | 2.80 | 1.10 | 285 | 3415 | **0.980** | 0.83 |
| 8 | **TOI-7166 b** | 2025 | 2.01 | 4.70 | 1.07 | 249 | 3099 | **0.969** | 0.76 |
| 9 | **GJ 3998 d** | 2025 | 2.34 | 6.07 | 1.20 | 292 | 3726 | **0.962** | 0.73 |
| 10 | **GJ 887 d** | 2026 | 2.34 | 6.10 | 0.81 | 241 | 3688 | **0.957** | 0.70 |
| 11 | **HD 20794 f** | 2025 | 2.28 | 5.82 | 0.37 | 215 | 5368 | **0.948** | 0.68 |

---

## Evolution from `v0` Prototype to `v4` Framework

This repository originally began as a university coursework notebook ([notebooks/earth-like-exoplanets-ml.ipynb](notebooks/earth-like-exoplanets-ml.ipynb)) exploring Earth-similarity scoring with a Keras MLP. Refactoring it into `exohab/` addressed six core methodological limitations identified during audit:

1. **Independent Astrophysical Ground Truth**: Replaced the synthetic unnormalized L1 distance threshold (which suffered from scale dominance by `pl_orbper`/`st_teff` and an inverted `<=` percentile cutoff) with peer-reviewed **PHL Habitable Worlds Catalog** labels.
2. **Physical Unit Consistency**: Corrected bulk planetary density from $M / (\frac{4}{3}\pi R^3)$ in Earth units to $\rho = 5.51 \cdot (M/M_\oplus)/(R/R_\oplus)^3\ \text{g/cm}^3$ (resolving a $23.08\times$ scaling discrepancy).
3. **Complete Catalog Retention**: Replaced `dropna()` (which discarded `94.4%` of single-paper records and `67/70` habitable worlds) with physics-based reconstruction and explicit missingness indicators.
4. **Leak-Free System-Grouped Validation**: Enforced one-row-per-planet deduplication, `hostname`-grouped CV splits, inner-fold preprocessing/calibration, and best-checkpoint weight restoration.
5. **Imbalance-Aware Architectures & Calibration**: Upgraded the plain MLP to multi-task `PLR-TabResNet` + `FT-Transformer` with focal loss and Platt scaling, evaluated on PR-AUC, Recall@Top-2%, MCC, Brier, and ECE.
6. **Reproducibility & CI**: Added automated NASA/PHL TAP fetching, deterministic seeding, CLI entry points, 15 unit/integration tests, and GitHub Actions CI.

---

## Repository Structure

```text
deeplearningexoplanets/
├── .github/workflows/ci.yml              # GitHub Actions CI (pytest on Python 3.12)
├── pyproject.toml                        # Package metadata, dependencies & CLI scripts
├── requirements.txt                      # Pip requirements
├── exohab/
│   ├── data.py                           # Automated NASA TAP + PHL HWC fetcher & matcher
│   ├── features.py                       # Physics engine, Kopparapu HZ & fold-scoped scaler
│   ├── models.py                         # OriginalNotebookMLP, PLR-TabResNet, FTTransformer, PlattCalibrator
│   ├── metrics.py                        # PR-AUC, ROC-AUC, MCC, Recall@K, ECE, paired significance tests
│   ├── train.py                          # Leak-free inner train/val split, focal+multi-task trainer
│   ├── evaluate.py                       # Parallel 5×5 system-grouped CV, temporal holdout & screening CLI
│   └── plots.py                          # Reproduces all figures in results/
├── tests/
│   └── test_exohab.py                    # 15 unit & integration tests (physics, leakage, models, metrics)
├── results/                              # JSON benchmark reports, OOF predictions, ranked candidates & plots
└── notebooks/
    └── earth-like-exoplanets-ml.ipynb    # Original v0 exploratory notebook (archived for reference)
```

---

## Quickstart

### 1. Setup & Unit Tests
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

### 2. Fetch & Audit Live NASA + PHL Catalogs
```bash
.venv/bin/exohab-fetch --data-dir data
```

### 3. Run Full 5×5 System-Grouped CV, Chronological Holdout & Candidate Screening
```bash
.venv/bin/exohab-eval \
  --data-dir data \
  --results-dir results \
  --repeats 5 --splits 5 --workers 5 \
  --screen-recent
```

### 4. Regenerate All Diagnostic Figures
```bash
.venv/bin/exohab-plots --results-dir results --data-dir data
```

---

## Author

**Tyler Malka** — [github.com/EviLore](https://github.com/EviLore)

© 2025–2026 Tyler Malka.
