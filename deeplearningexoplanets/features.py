"""Astrophysical feature engineering and strictly leak-free fold preprocessing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

from deeplearningexoplanets.data import FORBIDDEN_LEAKAGE_PREFIXES, ORIGINAL_RAW_FEATURES

# Solar & Earth reference constants
EARTH_DENSITY_GCM3 = 5.51
SUN_TEFF_K = 5772.0
EARTH_EQT_K = 255.0
DAYS_PER_YEAR = 365.25

FeatureTier = Literal["raw_legacy", "clean_12", "log_12", "physics_core", "physics_full"]


def legacy_buggy_density(mass_earth: np.ndarray, rad_earth: np.ndarray) -> np.ndarray:
    """Reproduce the original notebook's density formula (missing 5.51 * 4pi/3 unit factor)."""
    mass = np.asarray(mass_earth, dtype=np.float64)
    rad = np.asarray(rad_earth, dtype=np.float64)
    out = np.full_like(mass, np.nan, dtype=np.float64)
    valid = np.isfinite(mass) & np.isfinite(rad) & (rad > 0) & (mass > 0)
    vol = (4.0 / 3.0) * math.pi * np.power(rad[valid], 3)
    dens = mass[valid] / vol
    dens = np.where(dens < 1e30, dens, np.nan)
    out[valid] = dens
    return out


def physical_planetary_density(mass_earth: np.ndarray, rad_earth: np.ndarray) -> np.ndarray:
    """Compute bulk planetary density in g/cm^3 from Earth-unit mass and radius.

    rho = 5.51 * (M / M_earth) / (R / R_earth)^3
    """
    mass = np.asarray(mass_earth, dtype=np.float64)
    rad = np.asarray(rad_earth, dtype=np.float64)
    out = np.full_like(mass, np.nan, dtype=np.float64)
    valid = np.isfinite(mass) & np.isfinite(rad) & (rad > 0) & (mass > 0)
    dens = EARTH_DENSITY_GCM3 * mass[valid] / np.power(rad[valid], 3)
    # Physical sanity clip for extreme erroneous measurements (e.g., > 500 g/cm^3)
    dens = np.where((dens > 0) & (dens < 1e4), dens, np.nan)
    out[valid] = dens
    return out


def chen_kipping_radius_from_mass(mass_earth: np.ndarray) -> np.ndarray:
    """Empirical mass-radius relation (Chen & Kipping 2017, ApJ 834, 17).

    Pure astrophysical scaling law used to reconstruct missing radii when mass is observed:
      - Terran (M < 2.04 M_earth): R = 1.008 * M^0.279
      - Neptunian (2.04 <= M < 131.6): R = 0.808 * M^0.589
      - Jovian (M >= 131.6): R = 17.74 * M^-0.044
    """
    m = np.asarray(mass_earth, dtype=np.float64)
    out = np.full_like(m, np.nan, dtype=np.float64)
    valid = np.isfinite(m) & (m > 0)
    mv = m[valid]
    r = np.where(
        mv < 2.04,
        1.008 * np.power(mv, 0.279),
        np.where(
            mv < 131.6,
            0.808 * np.power(mv, 0.589),
            17.74 * np.power(mv, -0.044),
        ),
    )
    out[valid] = np.clip(r, 0.1, 30.0)
    return out


def chen_kipping_mass_from_radius(rad_earth: np.ndarray) -> np.ndarray:
    """Inverse Chen & Kipping (2017) scaling law for missing mass from observed radius."""
    r = np.asarray(rad_earth, dtype=np.float64)
    out = np.full_like(r, np.nan, dtype=np.float64)
    valid = np.isfinite(r) & (r > 0)
    rv = r[valid]
    # Breakpoint at R ~ 1.23 R_earth (M ~ 2.04 M_earth) and R ~ 14.3 R_earth
    m = np.where(
        rv < 1.23,
        np.power(rv / 1.008, 1.0 / 0.279),
        np.where(
            rv < 14.3,
            np.power(rv / 0.808, 1.0 / 0.589),
            317.8,  # ~1 Jupiter mass fallback for giant planets
        ),
    )
    out[valid] = np.clip(m, 1e-3, 1e4)
    return out


def kopparapu_hz_fluxes(st_teff: np.ndarray) -> dict[str, np.ndarray]:
    """Kopparapu et al. (2013, 2014) analytical habitable zone effective insolation boundaries.

    Returns effective stellar flux S_eff (in Earth flux units S_earth) for:
      - recent_venus (inner optimistic HZ)
      - runaway_greenhouse (inner conservative HZ, 1 M_earth)
      - max_greenhouse (outer conservative HZ)
      - early_mars (outer optimistic HZ)

    Valid for 2600 K <= T_eff <= 7200 K; clamped smoothly outside range.
    """
    teff = np.asarray(st_teff, dtype=np.float64)
    out_rv = np.full_like(teff, np.nan, dtype=np.float64)
    out_rg = np.full_like(teff, np.nan, dtype=np.float64)
    out_mg = np.full_like(teff, np.nan, dtype=np.float64)
    out_em = np.full_like(teff, np.nan, dtype=np.float64)

    valid = np.isfinite(teff) & (teff > 1000.0)
    t_clamped = np.clip(teff[valid], 2600.0, 7200.0)
    ts = t_clamped - 5780.0

    def poly(s0: float, a: float, b: float, c: float, d: float) -> np.ndarray:
        return s0 + a * ts + b * (ts**2) + c * (ts**3) + d * (ts**4)

    out_rv[valid] = poly(1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15)
    out_rg[valid] = poly(1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15)
    out_mg[valid] = poly(0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)
    out_em[valid] = poly(0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16)

    return {
        "hz_recent_venus": out_rv,
        "hz_runaway_gh": out_rg,
        "hz_max_gh": out_mg,
        "hz_early_mars": out_em,
    }


def _safe_log10(arr: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    out = np.full_like(a, np.nan, dtype=np.float64)
    valid = np.isfinite(a) & (a > 0)
    out[valid] = np.log10(np.maximum(a[valid], floor))
    return out


def _coalesce(*arrays: np.ndarray) -> np.ndarray:
    """Return elementwise first finite value across arrays."""
    res = np.asarray(arrays[0], dtype=np.float64).copy()
    for arr in arrays[1:]:
        a = np.asarray(arr, dtype=np.float64)
        mask = ~np.isfinite(res) & np.isfinite(a)
        res[mask] = a[mask]
    return res


def assert_no_leakage_columns(columns: list[str]) -> None:
    """Guardrail ensuring no PHL target or modeled habitability column enters X."""
    for col in columns:
        upper = col.upper()
        for prefix in FORBIDDEN_LEAKAGE_PREFIXES:
            if upper.startswith(prefix):
                raise ValueError(f"Target leakage detected: column {col!r} is forbidden in features.")
        if upper.startswith("Y_"):
            raise ValueError(f"Target leakage detected: column {col!r} is a label.")


def extract_feature_frame(df: pd.DataFrame, tier: FeatureTier) -> pd.DataFrame:
    """Construct raw/engineered feature DataFrame for the requested ablation tier.

    All computations here are strictly row-wise physical transformations (no dataset-wide
    statistics), so calling this before CV splitting cannot leak across folds.
    """
    assert_no_leakage_columns(ORIGINAL_RAW_FEATURES)
    work = pd.DataFrame(index=df.index)

    def col_num(name: str) -> np.ndarray:
        if name not in df.columns:
            return np.full(len(df), np.nan, dtype=np.float64)
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)

    pl_rade = col_num("pl_rade")
    pl_bmasse = col_num("pl_bmasse")
    pl_orbper = col_num("pl_orbper")
    pl_eqt = col_num("pl_eqt")
    pl_orbeccen = col_num("pl_orbeccen")
    pl_insol = col_num("pl_insol")
    st_teff = col_num("st_teff")
    st_rad = col_num("st_rad")
    st_mass = col_num("st_mass")
    st_met = col_num("st_met")
    pl_orbsmax = col_num("pl_orbsmax")

    if tier == "raw_legacy":
        for name in ORIGINAL_RAW_FEATURES:
            work[name] = col_num(name)
        work["pl_density"] = legacy_buggy_density(pl_bmasse, pl_rade)
        return work

    pl_dens_phys = physical_planetary_density(pl_bmasse, pl_rade)
    if "pl_dens" in df.columns:
        pl_dens_nasa = col_num("pl_dens")
        pl_dens_clean = _coalesce(pl_dens_nasa, pl_dens_phys)
    else:
        pl_dens_clean = pl_dens_phys

    if tier == "clean_12":
        for name in ORIGINAL_RAW_FEATURES:
            work[name] = col_num(name)
        work["pl_density"] = pl_dens_clean
        return work

    if tier == "log_12":
        work["log_pl_rade"] = _safe_log10(pl_rade)
        work["log_pl_bmasse"] = _safe_log10(pl_bmasse)
        work["log_pl_orbper"] = _safe_log10(pl_orbper)
        work["log_pl_eqt"] = _safe_log10(pl_eqt)
        work["pl_orbeccen"] = np.clip(pl_orbeccen, 0.0, 1.0)
        work["log_pl_insol"] = _safe_log10(pl_insol)
        work["log_st_teff"] = _safe_log10(st_teff)
        work["log_st_rad"] = _safe_log10(st_rad)
        work["log_st_mass"] = _safe_log10(st_mass)
        work["st_met"] = st_met
        work["log_pl_orbsmax"] = _safe_log10(pl_orbsmax)
        work["log_pl_density"] = _safe_log10(pl_dens_clean)
        return work

    # --- Physics-Informed Reconstructions (pure row-wise astrophysics, zero label leakage) ---
    st_logg = col_num("st_logg")
    st_lum_log10 = col_num("st_lum")
    sy_dist = col_num("sy_dist")
    sy_pnum = col_num("sy_pnum")
    sy_snum = col_num("sy_snum")

    # 1. Stellar radius fallback from st_mass & st_logg if missing (g/g_sun = M/R^2, log g_sun = 4.438)
    valid_mg = np.isfinite(st_mass) & (st_mass > 0) & np.isfinite(st_logg)
    st_rad_from_logg = np.full_like(st_rad, np.nan)
    st_rad_from_logg[valid_mg] = np.sqrt(
        st_mass[valid_mg] / np.power(10.0, st_logg[valid_mg] - 4.438)
    )
    # Main-sequence mass-radius fallback (R ~ M^0.8 for low-mass/solar stars)
    st_rad_from_mass = np.where(
        np.isfinite(st_mass) & (st_mass > 0), np.power(np.maximum(st_mass, 1e-3), 0.8), np.nan
    )
    st_rad_rec = _coalesce(st_rad, st_rad_from_logg, st_rad_from_mass)

    # 2. Stellar luminosity (L / L_sun): Stefan-Boltzmann (R^2 * (T/5772)^4) or 10^st_lum or M^3.5
    lum_sb = np.where(
        np.isfinite(st_rad_rec) & (st_rad_rec > 0) & np.isfinite(st_teff) & (st_teff > 0),
        np.power(st_rad_rec, 2) * np.power(st_teff / SUN_TEFF_K, 4),
        np.nan,
    )
    lum_cat = np.where(np.isfinite(st_lum_log10), np.power(10.0, np.clip(st_lum_log10, -6.0, 6.0)), np.nan)
    lum_ms = np.where(
        np.isfinite(st_mass) & (st_mass > 0),
        np.where(st_mass < 0.43, 0.23 * np.power(st_mass, 2.3), np.power(st_mass, 3.8)),
        np.nan,
    )
    st_lum_rec = _coalesce(lum_sb, lum_cat, lum_ms)

    # 3. Semi-major axis reconstruction via Kepler's 3rd law: a = (M_* * (P / 365.25)^2)^(1/3)
    st_mass_rec = _coalesce(
        st_mass,
        np.where(np.isfinite(st_rad_rec) & (st_rad_rec > 0), np.power(st_rad_rec, 1.25), np.nan),
    )
    valid_kep = np.isfinite(pl_orbper) & (pl_orbper > 0) & np.isfinite(st_mass_rec) & (st_mass_rec > 0)
    a_kepler = np.full_like(pl_orbsmax, np.nan)
    a_kepler[valid_kep] = np.cbrt(
        st_mass_rec[valid_kep] * np.power(pl_orbper[valid_kep] / DAYS_PER_YEAR, 2)
    )
    a_rec = _coalesce(pl_orbsmax, a_kepler)

    # 4. Eccentricity cleaned (default 0.0 for orbital-averaged flux when missing, tracked via mask)
    ecc_clean = np.clip(pl_orbeccen, 0.0, 0.99)
    ecc_for_flux = np.where(np.isfinite(ecc_clean), ecc_clean, 0.0)

    # 5. Insolation flux reconstruction: S = (L / L_sun) / (a^2 * sqrt(1 - e^2))
    valid_insol_phys = np.isfinite(st_lum_rec) & (st_lum_rec > 0) & np.isfinite(a_rec) & (a_rec > 0)
    insol_phys = np.full_like(pl_insol, np.nan)
    insol_phys[valid_insol_phys] = st_lum_rec[valid_insol_phys] / (
        np.power(a_rec[valid_insol_phys], 2) * np.sqrt(1.0 - np.power(ecc_for_flux[valid_insol_phys], 2))
    )
    insol_rec = _coalesce(pl_insol, insol_phys)

    # 6. Equilibrium temperature reconstruction: T_eq = 255 * S^(1/4) (A_B = 0.30 Earth-like)
    eqt_phys = np.where(
        np.isfinite(insol_rec) & (insol_rec > 0),
        EARTH_EQT_K * np.power(insol_rec, 0.25),
        np.nan,
    )
    eqt_rec = _coalesce(pl_eqt, eqt_phys)

    # 7. Mass-Radius empirical reconstruction (Chen & Kipping 2017)
    rade_rec = _coalesce(pl_rade, chen_kipping_radius_from_mass(pl_bmasse))
    mass_rec = _coalesce(pl_bmasse, chen_kipping_mass_from_radius(pl_rade))
    dens_rec = _coalesce(pl_dens_clean, physical_planetary_density(mass_rec, rade_rec))

    # 8. Surface gravity g/g_earth = M/R^2 and escape velocity v_esc/v_earth = sqrt(M/R)
    valid_mr = np.isfinite(mass_rec) & (mass_rec > 0) & np.isfinite(rade_rec) & (rade_rec > 0)
    surf_grav = np.full_like(mass_rec, np.nan)
    esc_vel = np.full_like(mass_rec, np.nan)
    surf_grav[valid_mr] = mass_rec[valid_mr] / np.power(rade_rec[valid_mr], 2)
    esc_vel[valid_mr] = np.sqrt(mass_rec[valid_mr] / rade_rec[valid_mr])

    # 9. Assemble core physics features (log-transformed heavy-tailed quantities)
    work["log_pl_rade"] = _safe_log10(rade_rec)
    work["log_pl_bmasse"] = _safe_log10(mass_rec)
    work["log_pl_density"] = _safe_log10(dens_rec)
    work["log_pl_orbper"] = _safe_log10(pl_orbper)
    work["log_pl_orbsmax"] = _safe_log10(a_rec)
    work["pl_orbeccen"] = ecc_clean
    work["log_pl_insol"] = _safe_log10(insol_rec)
    work["log_pl_eqt"] = _safe_log10(eqt_rec)
    work["log_surf_grav"] = _safe_log10(surf_grav)
    work["log_esc_vel"] = _safe_log10(esc_vel)

    work["log_st_teff"] = _safe_log10(st_teff)
    work["log_st_rad"] = _safe_log10(st_rad_rec)
    work["log_st_mass"] = _safe_log10(st_mass_rec)
    work["log_st_lum"] = _safe_log10(st_lum_rec)
    work["st_met"] = st_met
    work["st_logg"] = st_logg
    work["log_sy_dist"] = _safe_log10(sy_dist)
    work["sy_pnum"] = sy_pnum
    work["sy_snum"] = sy_snum

    # Log-deviations from Earth reference (symmetric distance cues in log space)
    work["abs_log_rade_earth"] = np.abs(work["log_pl_rade"])
    work["abs_log_mass_earth"] = np.abs(work["log_pl_bmasse"])
    work["abs_log_insol_earth"] = np.abs(work["log_pl_insol"])
    work["abs_log_eqt_earth"] = np.abs(_safe_log10(eqt_rec / EARTH_EQT_K))
    work["abs_log_dens_earth"] = np.abs(_safe_log10(dens_rec / EARTH_DENSITY_GCM3))

    # Discovery method & mass provenance binary indicators (observational bias awareness)
    disc = df["discoverymethod"].fillna("").astype(str) if "discoverymethod" in df.columns else pd.Series("", index=df.index)
    work["is_transit"] = (disc == "Transit").astype(np.float64)
    work["is_rv"] = (disc == "Radial Velocity").astype(np.float64)
    mprov = df["pl_bmassprov"].fillna("").astype(str) if "pl_bmassprov" in df.columns else pd.Series("", index=df.index)
    work["is_msini"] = mprov.str.contains("Msini", case=False).astype(np.float64)
    work["is_mr_relation"] = mprov.str.contains("M-R", case=False).astype(np.float64)

    # Explicit binary missingness indicators (lets neural nets distinguish measured vs reconstructed)
    work["miss_pl_rade"] = np.isnan(pl_rade).astype(np.float64)
    work["miss_pl_bmasse"] = np.isnan(pl_bmasse).astype(np.float64)
    work["miss_pl_insol"] = np.isnan(pl_insol).astype(np.float64)
    work["miss_pl_eqt"] = np.isnan(pl_eqt).astype(np.float64)
    work["miss_pl_orbeccen"] = np.isnan(pl_orbeccen).astype(np.float64)
    work["miss_pl_orbsmax"] = np.isnan(pl_orbsmax).astype(np.float64)
    work["miss_st_teff"] = np.isnan(st_teff).astype(np.float64)

    if tier == "physics_core":
        assert_no_leakage_columns(list(work.columns))
        return work

    # --- Tier: physics_full (+ Kopparapu et al. 2013/2014 Analytical HZ Boundaries) ---
    hz = kopparapu_hz_fluxes(st_teff)
    s_rv = hz["hz_recent_venus"]
    s_rg = hz["hz_runaway_gh"]
    s_mg = hz["hz_max_gh"]
    s_em = hz["hz_early_mars"]

    # Log-flux position relative to HZ boundaries (0 inside, >0 too hot, <0 too cold)
    log_s = _safe_log10(insol_rec)
    log_s_rv = _safe_log10(s_rv)
    log_s_rg = _safe_log10(s_rg)
    log_s_mg = _safe_log10(s_mg)
    log_s_em = _safe_log10(s_em)

    # Normalized HZ coordinate: 0 at outer edge (Early Mars), 1 at inner edge (Recent Venus)
    hz_opt_span = np.maximum(log_s_rv - log_s_em, 1e-3)
    hz_con_span = np.maximum(log_s_rg - log_s_mg, 1e-3)
    hz_opt_coord = (log_s - log_s_em) / hz_opt_span
    hz_con_coord = (log_s - log_s_mg) / hz_con_span

    work["hz_opt_coord"] = np.clip(hz_opt_coord, -10.0, 10.0)
    work["hz_con_coord"] = np.clip(hz_con_coord, -10.0, 10.0)
    work["hz_opt_dist_outside"] = np.maximum(0.0, np.maximum(log_s - log_s_rv, log_s_em - log_s))
    work["hz_con_dist_outside"] = np.maximum(0.0, np.maximum(log_s - log_s_rg, log_s_mg - log_s))
    work["hz_in_opt_phys"] = ((log_s >= log_s_em) & (log_s <= log_s_rv)).astype(np.float64)
    work["hz_in_con_phys"] = ((log_s >= log_s_mg) & (log_s <= log_s_rg)).astype(np.float64)

    # Physical rocky-regime smooth indicators (Rogers 2015 / Fulton radius valley ~1.6-2.5 R_earth)
    work["log_rade_over_1p6"] = _safe_log10(rade_rec / 1.6)
    work["log_mass_over_5"] = _safe_log10(mass_rec / 5.0)

    # Analytical Schulze-Makuch (2011) ESI proxy computed purely from NASA observables
    # ESI_i = (1 - |x - x0| / (x + x0))^w
    def _esi_comp(val: np.ndarray, ref: float, weight: float) -> np.ndarray:
        out = np.full_like(val, np.nan, dtype=np.float64)
        ok = np.isfinite(val) & (val > 0)
        v = val[ok]
        out[ok] = np.power(np.clip(1.0 - np.abs(v - ref) / (v + ref), 1e-6, 1.0), weight)
        return out

    esi_r = _esi_comp(rade_rec, 1.0, 0.57)
    esi_d = _esi_comp(dens_rec, EARTH_DENSITY_GCM3, 1.07)
    esi_v = _esi_comp(esc_vel, 1.0, 0.70)
    esi_t = _esi_comp(eqt_rec, EARTH_EQT_K, 5.58)
    work["phys_esi_interior"] = np.sqrt(esi_r * esi_d)
    work["phys_esi_surface"] = np.sqrt(esi_v * esi_t)
    work["phys_esi_global"] = np.sqrt(work["phys_esi_interior"] * work["phys_esi_surface"])

    assert_no_leakage_columns(list(work.columns))
    return work


@dataclass
class FoldPreprocessor:
    """Strictly fold-scoped imputer + scaler with zero train/test leakage."""

    tier: FeatureTier = "physics_full"
    scaler_type: Literal["standard", "robust"] = "robust"
    imputer_strategy: Literal["mean", "median"] = "median"
    clip_value: float | None = 10.0
    feature_names_: list[str] = field(default_factory=list, init=False)
    imputer_: SimpleImputer | None = field(default=None, init=False)
    scaler_: StandardScaler | RobustScaler | None = field(default=None, init=False)

    def fit(self, df_train: pd.DataFrame) -> "FoldPreprocessor":
        feat_df = extract_feature_frame(df_train, self.tier)
        self.feature_names_ = list(feat_df.columns)
        arr = feat_df.to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)

        self.imputer_ = SimpleImputer(strategy=self.imputer_strategy)
        arr_imp = self.imputer_.fit_transform(arr)

        if self.scaler_type == "standard":
            self.scaler_ = StandardScaler()
        else:
            self.scaler_ = RobustScaler()
        self.scaler_.fit(arr_imp)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.imputer_ is None or self.scaler_ is None:
            raise RuntimeError("FoldPreprocessor must be fit before calling transform.")
        feat_df = extract_feature_frame(df, self.tier)[self.feature_names_]
        arr = feat_df.to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        arr_imp = self.imputer_.transform(arr)
        arr_scaled = self.scaler_.transform(arr_imp)
        if self.clip_value is not None:
            arr_scaled = np.clip(arr_scaled, -self.clip_value, self.clip_value)
        return arr_scaled.astype(np.float32)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        return self.fit(df_train).transform(df_train)
