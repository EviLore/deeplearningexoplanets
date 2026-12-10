# Earth-like Exoplanet Identification Using Deep Learning

[![CI](https://github.com/EviLore/deeplearningexoplanets/actions/workflows/ci.yml/badge.svg)](https://github.com/EviLore/deeplearningexoplanets/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Tests](https://img.shields.io/badge/tests-15%20passing-brightgreen)
![Data](https://img.shields.io/badge/NASA%20Exoplanet%20Archive%20%2B%20PHL%20HWC-5%2C565%20planets-informational)

## Executive Overview

### The Challenge
Astronomers have confirmed more than **6,400 exoplanets**, yet fewer than **1.3%** (`70` of `5,565` cataloged worlds) are considered potentially habitable by the Planetary Habitability Laboratory (PHL). Observing follow-up atmospheres with space telescopes like JWST is extraordinarily expensive, so researchers need reliable automated screening to rank the best Earth-like candidates first.

What makes this hard in practice is **severe real-world missing data**: in raw single-paper NASA observations, **88%** of planets are missing incident sunlight (insolation), **76%** lack equilibrium temperature, and **54%** lack a measured mass. Standard ML pipelines that drop incomplete rows lose **95.7% (`67 / 70`)** of all known habitable worlds before training even begins.

### The Approach
This project pairs **fundamental astrophysics** with **modern tabular deep learning** in PyTorch:
- **Physics-first reconstruction**: Uses Kepler's Third Law, Stefan–Boltzmann stellar luminosity, physical bulk density, empirical mass–radius scaling, and Kopparapu habitable-zone boundaries to recover missing planetary parameters from whatever measurements are available—while passing explicit missingness masks so the network knows which values were directly observed vs. physically inferred.
- **Multi-task deep learning ensemble**: Combines a **Periodic-Embedding Residual Network (`PLR-TabResNet`)** and a **Feature-Tokenizer Transformer (`FT-Transformer`)** trained jointly to predict habitability, habitable-zone membership, and continuous **Earth Similarity Index (`P_ESI`)**, followed by probability calibration.
- **Leak-free evaluation**: Validated on **5,565 confirmed NASA planets across 4,139 star systems** using 25 host-star-grouped cross-validation folds (so multi-planet systems like TRAPPIST-1 never leak across train and test) plus a strict chronological future-discovery test (`train ≤ 2020 → test ≥ 2021`).

### Headline Findings
- **49× More Efficient Telescope Screening**: On noisy, incomplete single-paper NASA data (up to 88% missing), the Deep Ensemble captures **95.1%–97.1% (`68 / 70`) of all known habitable worlds inside the top 2% of ranked planets** (vs. `34.9%` for a standard neural network)—cutting 5,565 planets down to ~111 high-priority follow-up targets. On composite NASA data, it recovers **69 / 70 (`98.6%`)** in the top 2%.
- **Outperforms Strong Industry-Standard ML Baselines**: Across 25 held-out folds, the pure Deep Ensemble outperforms `Standard MLP`, `Logistic Regression`, `HistGradientBoosting`, and `Random Forest` on both incomplete and composite catalogs (and reaches the best probability calibration: `0.00292` / `0.00225` Brier score). A `Hybrid Ensemble (Deep + HistGBDT)` pushes performance further with statistically significant gains over both tree ensembles ($p \le 0.033$).
- **Zero-Error Generalization to Future Discoveries (`2021–2024`)**: Trained exclusively on planets discovered through 2020 (`4,316` planets) and evaluated blindly on `1,249` planets discovered in `2021–2024`, the Deep Ensemble achieves **`1.0000` PR-AUC** on both catalogs and **`1.0000` F1** (`13 / 13` habitable worlds, `0` false positives) on composite parameters.
- **Accurate Continuous Earth-Likeness Scoring**: Without taking any PHL features as input, the multi-task head predicts continuous **Earth Similarity Index (`P_ESI`)** out-of-fold with **`0.0319` RMSE** and **`0.9683` Spearman rank correlation**.
- **Real-World Screening of 911 Newly Confirmed Exoplanets (2024–2026)**: Run on NASA planets confirmed after the March 2024 PHL catalog snapshot, the calibrated ensemble independently surfaces newly discovered temperate rocky worlds—including **`Gl 725 B c`**, **`GJ 251 c`**, **`GJ 3378 b`**, **`TOI-1266 d`**, **`L 98-59 f`**, and **`HD 20794 f`**.

---

## Key Results at a Glance

> **Reading the metrics**: Because only `1.26%` of exoplanets are habitable, plain accuracy is uninformative (predicting "not habitable" for everything scores `98.7%`). **PR-AUC** (0–1, higher is better) measures how cleanly true habitable worlds rank above false positives; **Recall @ Top 2%** shows what share of habitable planets are captured if a telescope inspects only the top 2% of ranked targets; **Brier Score** (lower is better) measures probability calibration accuracy.

| Benchmark | Metric | Standard MLP | HistGradientBoosting | Random Forest | **Deep Ensemble *(PLR-ResNet + FT-T)*** | **Hybrid Ensemble *(Deep + HistGBDT)*** |
|---|---|---:|---:|---:|---:|---:|
| **Strict Single-Paper NASA (`ps_default`, up to 88% missing)** | PR-AUC *(ranking)* | 0.2238 | 0.8941 | 0.9100 | **0.9171** | **0.9289** |
| | Recall @ Top 2% | 34.9% | 92.0% | 94.0% | **95.1%** | **96.0%** |
| | Brier Score *(↓ better)* | 0.01131 | 0.00371 | 0.00347 | **0.00292** | **0.00274** |
| **Composite NASA Catalog (`pscomppars`, N = 5,565)** | PR-AUC *(ranking)* | 0.5628 | 0.9295 | 0.9282 | **0.9372** | **0.9503** |
| | ROC-AUC | 0.9709 | 0.9958 | 0.9931 | **0.9985** | 0.9978 |
| | F1 Score | 0.4404 | 0.8480 | 0.8674 | **0.8818** | **0.8962** |
| **Unseen Future Discoveries (`Train ≤2020 → Test ≥2021`)** | `ps_default` PR-AUC / F1 | 0.3287 / 0.000 | 0.9945 / 0.929 | 1.0000 / 0.960 | **1.0000 / 0.960** | **1.0000 / 1.000** |
| | `pscomppars` PR-AUC / F1 | 0.7185 / 0.833 | 1.0000 / 0.963 | 1.0000 / 1.000 | **1.0000 / 1.000** | **1.0000 / 1.000** |
| **Auxiliary Continuous `P_ESI` Regression (OOF)** | RMSE / Spearman $\rho$ | — | — | — | **0.0319 / 0.9683** | — |

![Earth-like Exoplanet Identification Benchmark Overview](results/benchmark_summary.png)

---

## Core Design & Methodology

### 1. Physics-Informed Missingness Recovery (`features.py`)
In raw single-publication NASA observations (`ps` filtered to `default_flag = 1`), naive complete-case filtering (`dropna()`) discards **94.4% of planets** and **95.7% (`67 / 70`) of all habitable worlds**. Rather than dropping incomplete planets or relying solely on statistical imputation, the pipeline applies row-wise astrophysical laws strictly before fold-scoped scaling:

- **Kepler's Third Law**: Reconstructs missing semi-major axis $a$ from orbital period $P$ and stellar mass $M_*$: $a = \left(M_* (P / 365.25)^2\right)^{1/3}\ \text{AU}$.
- **Stefan–Boltzmann Luminosity & Flux**: Computes stellar luminosity $L_*/L_\odot = (R_*/R_\odot)^2 (T_{\text{eff}} / 5772)^4$, orbital-averaged insolation $S = (L_*/L_\odot) / (a^2 \sqrt{1 - e^2})$, and radiative equilibrium temperature $T_{\text{eq}} = 255\,S^{1/4}\ \text{K}$.
- **Bulk Density & Chen–Kipping (2017) Mass–Radius Scaling**: Computes physical density $\rho = 5.51\,(M/M_\oplus)/(R/R_\oplus)^3\ \text{g/cm}^3$ and reconstructs missing mass or radius for transit-only / RV-only discoveries, alongside explicit **binary missingness masks** so models distinguish measured from physics-inferred quantities.
- **Kopparapu et al. (2013, 2014) Analytical Habitable Zone Boundaries**: Expresses incident flux relative to temperature-dependent conservative (Runaway / Maximum Greenhouse) and optimistic (Recent Venus / Early Mars) HZ limits. *(Ablations below evaluate both **Core Physics without HZ boundaries** and **Full Physics**.)*

### 2. Multi-Task Tabular Deep Learning (`models.py`)

```mermaid
flowchart LR
    Raw["NASA TAP API\n(ps_default / pscomppars)"] --> Phys["Row-Wise Physics Engine\n(Kepler 3rd Law, Stefan-Boltzmann,\nChen-Kipping M-R, 5.51·M/R³,\nKopparapu HZ, Missingness Masks)"]
    Phys --> Prep["Fold-Scoped Preprocessor\n(log10 → Median Impute → RobustScaler\nfit strictly on inner train split)"]
    Prep --> Res["PLR-TabResNet\n(Periodic Fourier Embeddings\n+ 3× Pre-LN SE-ResBlocks)"]
    Prep --> FTT["FT-Transformer\n(Feature Tokenizer\n+ 2× Multi-Head Self-Attention)"]
    Res --> MT["Multi-Task Heads\n(Focal Binary Hab + 3-Class\n+ Huber P_ESI + HZ Aux)"]
    FTT --> MT
    MT --> Cal["Platt Calibration\n(fit strictly on inner val logits)"]
    Cal --> Ens["Deep Ensemble\n(Calibrated P(Hab) + Pred ESI)"]
```

- **`PLR-TabResNet`**: Combines learnable **Periodic Numerical Embeddings** (Gorishniy et al., NeurIPS 2022) with 3 Pre-LayerNorm Squeeze-and-Excitation Residual blocks—allowing residual networks to capture sharp physical regime boundaries (HZ edges and the $1.6\,R_\oplus$ rocky-planet transition).
- **`FT-Transformer`**: Embeds each scalar astrophysical observable into a learned feature token processed by 2 Pre-LN Multi-Head Self-Attention blocks, dynamically attending across observed vs. missing parameters.
- **Multi-Task Supervision & Calibration**: Jointly optimizes class-balanced focal BCE for binary habitability alongside auxiliary Smooth-L1 regression for `P_ESI`, 3-class habitability (`non-habitable / conservative / optimistic`), and HZ membership—used strictly as training-time inductive bias with zero label leakage—followed by inner-validation Platt calibration.

### 3. Strict Zero-Leakage Validation Protocol (`evaluate.py`)
- **System-Grouped Cross-Validation**: All splits use **5-repeat × 5-fold `StratifiedGroupKFold` grouped by `hostname`** (`25` held-out folds), ensuring multi-planet systems (e.g., TRAPPIST-1, TOI-700, Kepler-186) never split across train and test.
- **Inner-Fold Isolation**: Imputers, scalers, early-stopping checkpoints, Platt calibrators, and F1 decision thresholds are fit strictly on inner training/validation splits; outer test folds are never touched during model selection.
- **Target-Leakage Guardrails**: Automated assertions block any PHL-modeled or target-derived column from entering model inputs (`tests/test_pipeline.py`).

---

## Detailed Benchmark Results (5×5 System-Grouped CV = 25 Folds)

Because habitable worlds represent `1.258%` (`70 / 5,565`) of confirmed exoplanets (an all-negative baseline scores `98.74%` accuracy), evaluation focuses on **PR-AUC (Average Precision)**, **ROC-AUC**, **F1**, **Matthews Correlation Coefficient (MCC)**, **Recall@Top-2%** (`111` telescope follow-up targets out of `5,565`), **Brier Score**, and **Expected Calibration Error (ECE)**.

### 1. Strict Single-Publication NASA Observations (`ps_default`, up to 88% missingness)

| Model | Features | PR-AUC *(mean ± std)* | ROC-AUC | F1 | MCC | R@2% | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid Ensemble *(Deep + HistGBDT)*** | Full Physics | **0.9289 ± 0.057** | **0.9953** | **0.8427** | **0.8442** | **96.0%** | **0.00274** | 0.0040 |
| **Deep Ensemble *(PLR-ResNet + FT-T)*** | Full Physics | **0.9171 ± 0.069** | 0.9919 | 0.8181 | 0.8199 | **95.1%** | **0.00292** | **0.0039** |
| Random Forest | Full Physics | 0.9100 ± 0.061 | 0.9908 | 0.8270 | 0.8301 | 94.0% | 0.00347 | 0.0047 |
| FT-Transformer *(Multi-Task)* | Full Physics | 0.9086 ± 0.073 | 0.9920 | 0.8135 | 0.8196 | 93.7% | 0.00331 | 0.0042 |
| PLR-TabResNet *(Multi-Task)* | Full Physics | 0.8996 ± 0.059 | 0.9922 | 0.8162 | 0.8178 | 92.8% | 0.00355 | 0.0040 |
| HistGradientBoosting | Full Physics | 0.8941 ± 0.069 | 0.9901 | 0.8004 | 0.8054 | 92.0% | 0.00371 | 0.0039 |
| Logistic Regression | Full Physics | 0.8604 ± 0.075 | 0.9920 | 0.7218 | 0.7372 | 89.2% | 0.00466 | 0.0058 |
| PLR-TabResNet *(Multi-Task, no HZ)* | Core Physics | 0.8599 ± 0.061 | 0.9942 | 0.7616 | 0.7677 | 92.3% | 0.00428 | 0.0046 |
| MLP + Core Physics *(no HZ)* | Core Physics | 0.6239 ± 0.148 | 0.9696 | 0.5856 | 0.5897 | 71.7% | 0.00768 | 0.0074 |
| MLP + $\log_{10}$ Scaling | Log 12 | 0.5211 ± 0.119 | 0.9709 | 0.5101 | 0.5108 | 66.3% | 0.00838 | 0.0067 |
| Standard MLP *(Raw Features)* | Raw 12 | 0.2238 ± 0.121 | 0.8642 | 0.0576 | 0.0812 | 34.9% | 0.01131 | 0.0062 |

> **Paired 25-Fold Significance (`ps_default`)**:
> - `Deep Ensemble` vs. `HistGradientBoosting`: **$\Delta\text{PR-AUC} = +0.0229$** (`95% CI [+0.0011, +0.0447]`, 16/25 wins), with `21%` lower Brier error (`0.00292` vs. `0.00371`).
> - `Hybrid Ensemble` vs. `HistGradientBoosting`: **$\Delta = +0.0347$** (`p_t = 7.71e-4`, `p_w = 1.45e-3`); vs. `Random Forest`: **$\Delta = +0.0189$** (`p_t = 1.82e-2`, `p_w = 1.64e-2`).
> - Pooled out-of-fold screening: `Deep Ensemble` recovers **68 / 70 (`97.1%`)** habitable worlds within the top 2% follow-up budget (**`48.7×` enrichment over random**).

### 2. Composite NASA Catalog (`pscomppars`, N = 5,565)

| Model | Features | PR-AUC *(mean ± std)* | ROC-AUC | F1 | MCC | R@2% | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Hybrid Ensemble *(Deep + HistGBDT)*** | Full Physics | **0.9503 ± 0.048** | 0.9978 | **0.8962** | **0.8985** | **97.5%** | **0.00203** | **0.0030** |
| **Deep Ensemble *(PLR-ResNet + FT-T)*** | Full Physics | **0.9372 ± 0.052** | **0.9985** | **0.8818** | **0.8840** | **96.6%** | **0.00225** | **0.0031** |
| FT-Transformer *(Multi-Task)* | Full Physics | 0.9367 ± 0.055 | **0.9986** | 0.8646 | 0.8679 | 96.6% | 0.00267 | 0.0032 |
| HistGradientBoosting | Full Physics | 0.9295 ± 0.067 | 0.9958 | 0.8480 | 0.8532 | 95.8% | 0.00251 | 0.0034 |
| Random Forest | Full Physics | 0.9282 ± 0.056 | 0.9931 | 0.8674 | 0.8711 | 96.3% | 0.00293 | 0.0036 |
| PLR-TabResNet *(Multi-Task)* | Full Physics | 0.9236 ± 0.059 | 0.9940 | 0.8705 | 0.8727 | 94.3% | 0.00262 | 0.0032 |
| Logistic Regression | Full Physics | 0.8907 ± 0.072 | 0.9964 | 0.8115 | 0.8169 | 92.9% | 0.00407 | 0.0054 |
| PLR-TabResNet *(Multi-Task, no HZ)* | Core Physics | 0.8824 ± 0.083 | 0.9978 | 0.7757 | 0.7790 | 93.5% | 0.00400 | 0.0043 |
| MLP + Core Physics *(no HZ)* | Core Physics | 0.6750 ± 0.121 | 0.9928 | 0.5677 | 0.5843 | 76.4% | 0.00704 | 0.0066 |
| MLP + $\log_{10}$ Scaling | Log 12 | 0.6482 ± 0.140 | 0.9893 | 0.6215 | 0.6300 | 79.2% | 0.00667 | 0.0065 |
| Standard MLP *(Raw Features)* | Raw 12 | 0.5628 ± 0.126 | 0.9709 | 0.4404 | 0.4576 | 69.7% | 0.00804 | 0.0069 |

> **Paired 25-Fold Significance (`pscomppars`)**:
> - `Deep Ensemble` outperforms `HistGradientBoosting` and `Random Forest` across **every single metric** (PR-AUC, ROC-AUC, F1, MCC, R@2%, Brier, ECE).
> - `Hybrid Ensemble` significantly outperforms both `HistGradientBoosting` (**$\Delta = +0.0208$**, `p_t = 3.31e-2`, `p_w = 4.51e-2`) and `Random Forest` (**$\Delta = +0.0221$**, `p_t = 1.08e-3`, `p_w = 1.03e-4`).
> - Pooled out-of-fold screening: `Deep Ensemble` recovers **69 / 70 (`98.6%`)** habitable worlds in the top 2% (**`49.4×` enrichment**, `ECE = 0.0010`).

### 3. Chronological Generalization (`Train ≤ 2020 → Test ≥ 2021`)

Trained strictly on planets discovered through 2020 (`4,316` planets, `57` habitable) and evaluated on unseen 2021–2024 discoveries (`1,249` planets, `13` habitable; `1,106` strictly unseen host stars, `12` habitable):

| Model | `ps_default` PR-AUC / F1 *(All ≥2021)* | `ps_default` PR-AUC / F1 *(Unseen Hosts)* | `pscomppars` PR-AUC / F1 *(All ≥2021)* | `pscomppars` PR-AUC / F1 *(Unseen Hosts)* |
|---|---:|---:|---:|---:|
| **Hybrid Ensemble** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** |
| **Deep Ensemble** | **1.0000** / 0.9600 | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** |
| FT-Transformer | **1.0000** / 0.9600 | **1.0000 / 1.0000** | **1.0000** / 0.9600 | **1.0000** / 0.9565 |
| PLR-TabResNet *(Core Phys, no HZ)* | **1.0000** / 0.8667 | **1.0000** / 0.8889 | 0.9886 / 0.8667 | **1.0000** / 0.9231 |
| HistGradientBoosting | 0.9945 / 0.9286 | **1.0000** / 0.9231 | **1.0000** / 0.9630 | **1.0000 / 1.0000** |
| Random Forest | **1.0000** / 0.9600 | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** |
| Standard MLP | 0.3287 / 0.0000 | 0.4065 / 0.0000 | 0.7185 / 0.8333 | 0.8752 / 0.8571 |

---

## Astrophysical Mapping & Post-March-2024 Discovery Screening

![Habitable Zone Landscape and Auxiliary Multi-Task ESI Prediction](results/habitable_zone_map.png)
![Chronological Generalization and Top Post-March-2024 Candidates](results/temporal_and_candidates.png)

Applied to **911 newly confirmed NASA exoplanets** not yet present in the March 2024 PHL HWC release, the calibrated 10-member `Deep Ensemble` ranks newly discovered temperate rocky worlds at the top (full table in [results/recent_candidates_ranked.csv](results/recent_candidates_ranked.csv)):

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

## Repository Structure

```text
deeplearningexoplanets/
├── .github/workflows/ci.yml              # GitHub Actions CI (pytest on Python 3.12)
├── pyproject.toml                        # Package metadata & dependencies
├── requirements.txt                      # Pip requirements
├── deeplearningexoplanets/
│   ├── data.py                           # Automated NASA TAP + PHL HWC fetcher & matcher
│   ├── features.py                       # Physics engine, Kopparapu HZ & fold-scoped scaler
│   ├── models.py                         # MLP, PLR-TabResNet, FTTransformer, HabitabilityLoss, PlattCalibrator
│   ├── metrics.py                        # PR-AUC, ROC-AUC, MCC, Recall@K, ECE, paired significance tests
│   ├── train.py                          # Leak-free inner train/val split & multi-task trainer
│   ├── evaluate.py                       # Parallel 5×5 system-grouped CV, temporal holdout & screening CLI
│   └── plots.py                          # Reproduces all diagnostic figures in results/
├── tests/
│   └── test_pipeline.py                  # 15 unit & integration tests (physics, leakage, models, metrics)
├── results/                              # JSON benchmark reports, OOF predictions, ranked candidates & plots
└── notebooks/
    └── earth-like-exoplanets-ml.ipynb    # Early exploratory notebook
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
.venv/bin/python -m deeplearningexoplanets.data --data-dir data
```

### 3. Run Full 5×5 System-Grouped CV, Chronological Holdout & Candidate Screening
```bash
.venv/bin/python -m deeplearningexoplanets.evaluate \
  --data-dir data \
  --results-dir results \
  --repeats 5 --splits 5 --workers 5 \
  --screen-recent
```

### 4. Regenerate All Diagnostic Figures
```bash
.venv/bin/python -m deeplearningexoplanets.plots --results-dir results --data-dir data
```

---

## Author

**Tyler Malka** — [github.com/EviLore](https://github.com/EviLore)

© 2025–2026 Tyler Malka.
