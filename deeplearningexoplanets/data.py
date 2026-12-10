"""Data fetching, caching, and leak-free cross-matching for NASA Exoplanet Archive and PHL HWC."""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
PHL_HWC_URL = "https://www.hpcf.upr.edu/~abel/phl/hwc/data/hwc.csv"

# The 11 raw NASA columns used in the original notebook (12th is derived pl_density)
ORIGINAL_RAW_FEATURES: list[str] = [
    "pl_rade",
    "pl_bmasse",
    "pl_orbper",
    "pl_eqt",
    "pl_orbeccen",
    "pl_insol",
    "st_teff",
    "st_rad",
    "st_mass",
    "st_met",
    "pl_orbsmax",
]

# Columns queried from NASA Exoplanet Archive (pscomppars and ps)
NASA_QUERY_COLUMNS: list[str] = [
    "pl_name",
    "hostname",
    "discoverymethod",
    "disc_year",
    "sy_snum",
    "sy_pnum",
    "pl_controv_flag",
    "pl_orbper",
    "pl_orbpererr1",
    "pl_orbpererr2",
    "pl_orbperlim",
    "pl_orbsmax",
    "pl_orbsmaxerr1",
    "pl_orbsmaxerr2",
    "pl_orbsmaxlim",
    "pl_rade",
    "pl_radeerr1",
    "pl_radeerr2",
    "pl_radelim",
    "pl_bmasse",
    "pl_bmasseerr1",
    "pl_bmasseerr2",
    "pl_bmasselim",
    "pl_bmassprov",
    "pl_orbeccen",
    "pl_orbeccenerr1",
    "pl_orbeccenerr2",
    "pl_orbeccenlim",
    "pl_insol",
    "pl_insolerr1",
    "pl_insolerr2",
    "pl_insollim",
    "pl_eqt",
    "pl_eqterr1",
    "pl_eqterr2",
    "pl_eqtlim",
    "st_teff",
    "st_tefferr1",
    "st_tefferr2",
    "st_rad",
    "st_raderr1",
    "st_raderr2",
    "st_mass",
    "st_masserr1",
    "st_masserr2",
    "st_met",
    "st_meterr1",
    "st_meterr2",
    "st_logg",
    "st_lum",
    "sy_dist",
    "sy_vmag",
    "sy_gaiamag",
]

# Strictly target/auxiliary columns retained from PHL HWC (NEVER used as input features)
PHL_LABEL_COLUMNS: list[str] = [
    "P_NAME",
    "P_HABITABLE",
    "P_HABZONE_OPT",
    "P_HABZONE_CON",
    "P_ESI",
    "P_TYPE",
    "P_TYPE_TEMP",
]

# Forbidden leakage columns if anyone inspects raw PHL
FORBIDDEN_LEAKAGE_PREFIXES = ("P_HAB", "P_ESI", "P_TEMP_SURF", "S_HZ_", "P_TYPE")


def normalize_planet_name(name: str) -> str:
    """Canonicalize planet names for deterministic NASA <-> PHL matching."""
    if not isinstance(name, str):
        return ""
    return " ".join(name.strip().split()).lower()


def _download_text(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "deeplearningexoplanets/0.2.0 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def fetch_nasa_table(
    table: str = "pscomppars",
    where: Optional[str] = None,
    extra_cols: Optional[list[str]] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> pd.DataFrame:
    """Fetch a table from the NASA Exoplanet Archive TAP API with local CSV caching."""
    if cache_path is not None and cache_path.exists() and not force:
        return pd.read_csv(cache_path)

    cols = list(NASA_QUERY_COLUMNS)
    if extra_cols:
        for c in extra_cols:
            if c not in cols:
                cols.append(c)

    query = f"select {','.join(cols)} from {table}"
    if where:
        query += f" where {where}"

    params = urllib.parse.urlencode({"query": query, "format": "csv"})
    url = f"{NASA_TAP_URL}?{params}"
    text = _download_text(url)
    df = pd.read_csv(io.StringIO(text))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
    return df


def fetch_phl_hwc(cache_path: Optional[Path] = None, force: bool = False) -> pd.DataFrame:
    """Fetch the official PHL Habitable Worlds Catalog CSV with local caching."""
    if cache_path is not None and cache_path.exists() and not force:
        return pd.read_csv(cache_path, low_memory=False)

    text = _download_text(PHL_HWC_URL)
    df = pd.read_csv(io.StringIO(text), low_memory=False)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
    return df


def build_crossmatched_dataset(
    data_dir: Path,
    nasa_source: str = "pscomppars",
    force_download: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build cross-matched labeled catalog and unlabeled recent-discoveries catalog.

    Parameters
    ----------
    data_dir:
        Root directory for caching raw and processed CSV files.
    nasa_source:
        Either ``"pscomppars"`` (composite one-row-per-planet) or
        ``"ps_default"`` (``ps`` table filtered to ``default_flag = 1``,
        strictly single-publication observations without composite fills).
    force_download:
        Re-download raw catalogs even if cached.

    Returns
    -------
    labeled_df:
        NASA observables joined with PHL HWC ground-truth labels (``P_HABITABLE`` etc.).
    unlabeled_recent_df:
        Confirmed NASA planets not yet present in the PHL HWC snapshot (e.g. post-March 2024).
    """
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if nasa_source == "pscomppars":
        nasa_df = fetch_nasa_table(
            table="pscomppars",
            extra_cols=["pl_dens"],
            cache_path=raw_dir / "nasa_pscomppars.csv",
            force=force_download,
        )
    elif nasa_source == "ps_default":
        nasa_df = fetch_nasa_table(
            table="ps",
            where="default_flag=1",
            extra_cols=["default_flag"],
            cache_path=raw_dir / "nasa_ps_default.csv",
            force=force_download,
        )
    else:
        raise ValueError(f"Unsupported nasa_source: {nasa_source!r}")

    phl_df = fetch_phl_hwc(cache_path=raw_dir / "phl_hwc.csv", force=force_download)

    nasa_df = nasa_df.copy()
    phl_labels = phl_df[PHL_LABEL_COLUMNS].copy()

    nasa_df["_key"] = nasa_df["pl_name"].map(normalize_planet_name)
    phl_labels["_key"] = phl_labels["P_NAME"].map(normalize_planet_name)

    # Ensure strictly 1 row per planet
    nasa_df = nasa_df.drop_duplicates(subset=["_key"], keep="first")
    phl_labels = phl_labels.drop_duplicates(subset=["_key"], keep="first")

    merged = nasa_df.merge(phl_labels, on="_key", how="left")
    merged = merged.drop(columns=["_key"])

    # Clean label types
    labeled_mask = merged["P_HABITABLE"].notna()
    labeled_df = merged.loc[labeled_mask].copy().reset_index(drop=True)
    unlabeled_df = merged.loc[~labeled_mask].copy().reset_index(drop=True)

    labeled_df["y_habitable_3class"] = labeled_df["P_HABITABLE"].astype(int)
    labeled_df["y_habitable"] = (labeled_df["y_habitable_3class"] > 0).astype(int)
    labeled_df["y_habzone_opt"] = labeled_df["P_HABZONE_OPT"].fillna(0).astype(int)
    labeled_df["y_habzone_con"] = labeled_df["P_HABZONE_CON"].fillna(0).astype(int)
    labeled_df["y_esi"] = pd.to_numeric(labeled_df["P_ESI"], errors="coerce")

    return labeled_df, unlabeled_df


def summarize_dataset(df: pd.DataFrame, name: str) -> dict:
    """Compute a concise audit summary for a cross-matched exoplanet DataFrame."""
    complete_11 = int(df[ORIGINAL_RAW_FEATURES].notna().all(axis=1).sum())
    hab_mask = df["y_habitable"] == 1
    complete_11_hab = int(df.loc[hab_mask, ORIGINAL_RAW_FEATURES].notna().all(axis=1).sum())
    miss_rates = {
        col: round(float(df[col].isna().mean()), 4)
        for col in ORIGINAL_RAW_FEATURES
    }
    return {
        "name": name,
        "n_planets": int(len(df)),
        "n_host_stars": int(df["hostname"].nunique()),
        "n_habitable_total": int(hab_mask.sum()),
        "n_habitable_conservative": int((df["y_habitable_3class"] == 1).sum()),
        "n_habitable_optimistic": int((df["y_habitable_3class"] == 2).sum()),
        "positive_rate": round(float(hab_mask.mean()), 5),
        "n_complete_original_11": complete_11,
        "n_complete_original_11_habitable": complete_11_hab,
        "n_pre_2021": int((df["disc_year"] <= 2020).sum()),
        "n_pre_2021_habitable": int(((df["disc_year"] <= 2020) & hab_mask).sum()),
        "n_post_2020": int((df["disc_year"] >= 2021).sum()),
        "n_post_2020_habitable": int(((df["disc_year"] >= 2021) & hab_mask).sum()),
        "missing_rates_original_11": miss_rates,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fetch and audit NASA + PHL exoplanet catalogs.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    summaries = {}
    for src in ("pscomppars", "ps_default"):
        labeled, unlabeled = build_crossmatched_dataset(args.data_dir, nasa_source=src, force_download=args.force)
        s = summarize_dataset(labeled, src)
        s["n_unlabeled_recent"] = int(len(unlabeled))
        summaries[src] = s
        print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
