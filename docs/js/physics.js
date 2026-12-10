/**
 * Exact JavaScript port of deeplearningexoplanets/features.py
 * plus astronomical coordinate transforms & Planck blackbody colors.
 */

export const EARTH_DENSITY_GCM3 = 5.51;
export const SUN_TEFF_K = 5772.0;
export const EARTH_EQT_K = 255.0;
export const DAYS_PER_YEAR = 365.25;
export const PC_TO_LY = 3.26156;

const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
const isFin = (v) => typeof v === 'number' && Number.isFinite(v);

function safeLog10(val, floor = 1e-6) {
  if (!isFin(val) || val <= 0) return NaN;
  return Math.log10(Math.max(val, floor));
}

function coalesce(...vals) {
  for (const v of vals) {
    if (isFin(v)) return v;
  }
  return NaN;
}

export function legacyBuggyDensity(massEarth, radEarth) {
  if (!isFin(massEarth) || !isFin(radEarth) || radEarth <= 0 || massEarth <= 0) return NaN;
  const vol = (4.0 / 3.0) * Math.PI * Math.pow(radEarth, 3);
  const dens = massEarth / vol;
  return dens < 1e30 ? dens : NaN;
}

export function physicalPlanetaryDensity(massEarth, radEarth) {
  if (!isFin(massEarth) || !isFin(radEarth) || radEarth <= 0 || massEarth <= 0) return NaN;
  const dens = (EARTH_DENSITY_GCM3 * massEarth) / Math.pow(radEarth, 3);
  return dens > 0 && dens < 1e4 ? dens : NaN;
}

export function chenKippingRadiusFromMass(massEarth) {
  if (!isFin(massEarth) || massEarth <= 0) return NaN;
  let r;
  if (massEarth < 2.04) {
    r = 1.008 * Math.pow(massEarth, 0.279);
  } else if (massEarth < 131.6) {
    r = 0.808 * Math.pow(massEarth, 0.589);
  } else {
    r = 17.74 * Math.pow(massEarth, -0.044);
  }
  return clamp(r, 0.1, 30.0);
}

export function chenKippingMassFromRadius(radEarth) {
  if (!isFin(radEarth) || radEarth <= 0) return NaN;
  let m;
  if (radEarth < 1.23) {
    m = Math.pow(radEarth / 1.008, 1.0 / 0.279);
  } else if (radEarth < 14.3) {
    m = Math.pow(radEarth / 0.808, 1.0 / 0.589);
  } else {
    m = 317.8;
  }
  return clamp(m, 1e-3, 1e4);
}

/**
 * Kopparapu et al. (2013, 2014) analytical habitable zone effective insolation boundaries (S_earth).
 */
export function kopparapuHzFluxes(stTeff) {
  if (!isFin(stTeff) || stTeff <= 1000.0) {
    return {
      hz_recent_venus: NaN,
      hz_runaway_gh: NaN,
      hz_max_gh: NaN,
      hz_early_mars: NaN,
    };
  }
  const tc = clamp(stTeff, 2600.0, 7200.0);
  const ts = tc - 5780.0;
  const poly = (s0, a, b, c, d) =>
    s0 + a * ts + b * ts * ts + c * ts * ts * ts + d * ts * ts * ts * ts;
  return {
    hz_recent_venus: poly(1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15),
    hz_runaway_gh: poly(1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
    hz_max_gh: poly(0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16),
    hz_early_mars: poly(0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16),
  };
}

/**
 * Compute Kopparapu HZ inner/outer radii in AU for 3D orbital visualization.
 */
export function kopparapuHzAu(stTeff, stRad, stMass) {
  const teff = isFin(stTeff) && stTeff > 1000 ? stTeff : SUN_TEFF_K;
  let rad = isFin(stRad) && stRad > 0 ? stRad : NaN;
  if (!isFin(rad) && isFin(stMass) && stMass > 0) {
    rad = Math.pow(Math.max(stMass, 1e-3), 0.8);
  }
  if (!isFin(rad)) rad = 1.0;

  const lum = rad * rad * Math.pow(teff / SUN_TEFF_K, 4);
  const hz = kopparapuHzFluxes(teff);
  return {
    lum,
    optInnerAu: Math.sqrt(lum / hz.hz_recent_venus),
    conInnerAu: Math.sqrt(lum / hz.hz_runaway_gh),
    conOuterAu: Math.sqrt(lum / hz.hz_max_gh),
    optOuterAu: Math.sqrt(lum / hz.hz_early_mars),
    fluxes: hz,
  };
}

function num(row, key) {
  const v = row[key];
  if (v === null || v === undefined || v === '') return NaN;
  const n = Number(v);
  return Number.isFinite(n) ? n : NaN;
}

/**
 * Exact JS port of extract_feature_frame(df, "raw_legacy") -> 12 features.
 */
export function extractRawLegacy(row, featureNames) {
  const pl_rade = num(row, 'pl_rade');
  const pl_bmasse = num(row, 'pl_bmasse');
  const map = {
    pl_rade,
    pl_bmasse,
    pl_orbper: num(row, 'pl_orbper'),
    pl_eqt: num(row, 'pl_eqt'),
    pl_orbeccen: num(row, 'pl_orbeccen'),
    pl_insol: num(row, 'pl_insol'),
    st_teff: num(row, 'st_teff'),
    st_rad: num(row, 'st_rad'),
    st_mass: num(row, 'st_mass'),
    st_met: num(row, 'st_met'),
    pl_orbsmax: num(row, 'pl_orbsmax'),
    pl_density: legacyBuggyDensity(pl_bmasse, pl_rade),
  };

  const xRaw = new Float32Array(featureNames.length);
  const xMissing = new Float32Array(featureNames.length);
  for (let i = 0; i < featureNames.length; i++) {
    const val = map[featureNames[i]];
    if (isFin(val)) {
      xRaw[i] = val;
      xMissing[i] = 0.0;
    } else {
      xRaw[i] = 0.0;
      xMissing[i] = 1.0;
    }
  }
  return { xRaw, xMissing };
}

/**
 * Exact JS port of extract_feature_frame(df, "physics_full") -> 46 features + derived telemetry.
 */
export function extractPhysicsFull(row, featureNames) {
  const pl_rade = num(row, 'pl_rade');
  const pl_bmasse = num(row, 'pl_bmasse');
  const pl_orbper = num(row, 'pl_orbper');
  const pl_eqt = num(row, 'pl_eqt');
  const pl_orbeccen = num(row, 'pl_orbeccen');
  const pl_insol = num(row, 'pl_insol');
  const st_teff = num(row, 'st_teff');
  const st_rad = num(row, 'st_rad');
  const st_mass = num(row, 'st_mass');
  const st_met = num(row, 'st_met');
  const pl_orbsmax = num(row, 'pl_orbsmax');
  const st_logg = num(row, 'st_logg');
  const st_lum_log10 = num(row, 'st_lum');
  const sy_dist = num(row, 'sy_dist');
  const sy_pnum = num(row, 'sy_pnum');
  const sy_snum = num(row, 'sy_snum');

  const pl_dens_phys = physicalPlanetaryDensity(pl_bmasse, pl_rade);
  const pl_dens_clean = isFin(num(row, 'pl_dens'))
    ? coalesce(num(row, 'pl_dens'), pl_dens_phys)
    : pl_dens_phys;

  // 1. Stellar radius fallback
  const st_rad_from_logg =
    isFin(st_mass) && st_mass > 0 && isFin(st_logg)
      ? Math.sqrt(st_mass / Math.pow(10.0, st_logg - 4.438))
      : NaN;
  const st_rad_from_mass =
    isFin(st_mass) && st_mass > 0 ? Math.pow(Math.max(st_mass, 1e-3), 0.8) : NaN;
  const st_rad_rec = coalesce(st_rad, st_rad_from_logg, st_rad_from_mass);

  // 2. Stellar luminosity
  const lum_sb =
    isFin(st_rad_rec) && st_rad_rec > 0 && isFin(st_teff) && st_teff > 0
      ? Math.pow(st_rad_rec, 2) * Math.pow(st_teff / SUN_TEFF_K, 4)
      : NaN;
  const lum_cat = isFin(st_lum_log10)
    ? Math.pow(10.0, clamp(st_lum_log10, -6.0, 6.0))
    : NaN;
  const lum_ms =
    isFin(st_mass) && st_mass > 0
      ? st_mass < 0.43
        ? 0.23 * Math.pow(st_mass, 2.3)
        : Math.pow(st_mass, 3.8)
      : NaN;
  const st_lum_rec = coalesce(lum_sb, lum_cat, lum_ms);

  // 3. Semi-major axis via Kepler's 3rd law
  const st_mass_rec = coalesce(
    st_mass,
    isFin(st_rad_rec) && st_rad_rec > 0 ? Math.pow(st_rad_rec, 1.25) : NaN
  );
  const a_kepler =
    isFin(pl_orbper) && pl_orbper > 0 && isFin(st_mass_rec) && st_mass_rec > 0
      ? Math.cbrt(st_mass_rec * Math.pow(pl_orbper / DAYS_PER_YEAR, 2))
      : NaN;
  const a_rec = coalesce(pl_orbsmax, a_kepler);

  // 4. Eccentricity
  const ecc_clean = isFin(pl_orbeccen) ? clamp(pl_orbeccen, 0.0, 0.99) : NaN;
  const ecc_for_flux = isFin(ecc_clean) ? ecc_clean : 0.0;

  // 5. Insolation flux
  const insol_phys =
    isFin(st_lum_rec) && st_lum_rec > 0 && isFin(a_rec) && a_rec > 0
      ? st_lum_rec / (Math.pow(a_rec, 2) * Math.sqrt(1.0 - Math.pow(ecc_for_flux, 2)))
      : NaN;
  const insol_rec = coalesce(pl_insol, insol_phys);

  // 6. Equilibrium temperature
  const eqt_phys =
    isFin(insol_rec) && insol_rec > 0 ? EARTH_EQT_K * Math.pow(insol_rec, 0.25) : NaN;
  const eqt_rec = coalesce(pl_eqt, eqt_phys);

  // 7. Mass-Radius empirical reconstruction
  const rade_rec = coalesce(pl_rade, chenKippingRadiusFromMass(pl_bmasse));
  const mass_rec = coalesce(pl_bmasse, chenKippingMassFromRadius(pl_rade));
  const dens_rec = coalesce(pl_dens_clean, physicalPlanetaryDensity(mass_rec, rade_rec));

  // 8. Surface gravity & escape velocity
  const valid_mr = isFin(mass_rec) && mass_rec > 0 && isFin(rade_rec) && rade_rec > 0;
  const surf_grav = valid_mr ? mass_rec / Math.pow(rade_rec, 2) : NaN;
  const esc_vel = valid_mr ? Math.sqrt(mass_rec / rade_rec) : NaN;

  // 9. Kopparapu HZ features
  const hz = kopparapuHzFluxes(st_teff);
  const log_s = safeLog10(insol_rec);
  const log_s_rv = safeLog10(hz.hz_recent_venus);
  const log_s_rg = safeLog10(hz.hz_runaway_gh);
  const log_s_mg = safeLog10(hz.hz_max_gh);
  const log_s_em = safeLog10(hz.hz_early_mars);

  const hz_opt_span = isFin(log_s_rv) && isFin(log_s_em) ? Math.max(log_s_rv - log_s_em, 1e-3) : NaN;
  const hz_con_span = isFin(log_s_rg) && isFin(log_s_mg) ? Math.max(log_s_rg - log_s_mg, 1e-3) : NaN;
  const hz_opt_coord =
    isFin(log_s) && isFin(log_s_em) && isFin(hz_opt_span)
      ? clamp((log_s - log_s_em) / hz_opt_span, -10.0, 10.0)
      : NaN;
  const hz_con_coord =
    isFin(log_s) && isFin(log_s_mg) && isFin(hz_con_span)
      ? clamp((log_s - log_s_mg) / hz_con_span, -10.0, 10.0)
      : NaN;

  const hz_opt_dist_outside =
    isFin(log_s) && isFin(log_s_rv) && isFin(log_s_em)
      ? Math.max(0.0, Math.max(log_s - log_s_rv, log_s_em - log_s))
      : NaN;
  const hz_con_dist_outside =
    isFin(log_s) && isFin(log_s_rg) && isFin(log_s_mg)
      ? Math.max(0.0, Math.max(log_s - log_s_rg, log_s_mg - log_s))
      : NaN;

  const hz_in_opt_phys =
    isFin(log_s) && isFin(log_s_em) && isFin(log_s_rv) && log_s >= log_s_em && log_s <= log_s_rv
      ? 1.0
      : 0.0;
  const hz_in_con_phys =
    isFin(log_s) && isFin(log_s_mg) && isFin(log_s_rg) && log_s >= log_s_mg && log_s <= log_s_rg
      ? 1.0
      : 0.0;

  // Analytical Schulze-Makuch ESI proxy
  const esiComp = (val, ref, weight) => {
    if (!isFin(val) || val <= 0) return NaN;
    return Math.pow(clamp(1.0 - Math.abs(val - ref) / (val + ref), 1e-6, 1.0), weight);
  };
  const esi_r = esiComp(rade_rec, 1.0, 0.57);
  const esi_d = esiComp(dens_rec, EARTH_DENSITY_GCM3, 1.07);
  const esi_v = esiComp(esc_vel, 1.0, 0.70);
  const esi_t = esiComp(eqt_rec, EARTH_EQT_K, 5.58);
  const phys_esi_interior = isFin(esi_r) && isFin(esi_d) ? Math.sqrt(esi_r * esi_d) : NaN;
  const phys_esi_surface = isFin(esi_v) && isFin(esi_t) ? Math.sqrt(esi_v * esi_t) : NaN;
  const phys_esi_global =
    isFin(phys_esi_interior) && isFin(phys_esi_surface)
      ? Math.sqrt(phys_esi_interior * phys_esi_surface)
      : NaN;

  const disc = String(row.discoverymethod || '');
  const mprov = String(row.pl_bmassprov || '').toLowerCase();

  const log_pl_rade = safeLog10(rade_rec);
  const log_pl_bmasse = safeLog10(mass_rec);
  const log_pl_insol = safeLog10(insol_rec);

  const map = {
    log_pl_rade,
    log_pl_bmasse,
    log_pl_density: safeLog10(dens_rec),
    log_pl_orbper: safeLog10(pl_orbper),
    log_pl_orbsmax: safeLog10(a_rec),
    pl_orbeccen: ecc_clean,
    log_pl_insol,
    log_pl_eqt: safeLog10(eqt_rec),
    log_surf_grav: safeLog10(surf_grav),
    log_esc_vel: safeLog10(esc_vel),
    log_st_teff: safeLog10(st_teff),
    log_st_rad: safeLog10(st_rad_rec),
    log_st_mass: safeLog10(st_mass_rec),
    log_st_lum: safeLog10(st_lum_rec),
    st_met,
    st_logg,
    log_sy_dist: safeLog10(sy_dist),
    sy_pnum,
    sy_snum,
    abs_log_rade_earth: isFin(log_pl_rade) ? Math.abs(log_pl_rade) : NaN,
    abs_log_mass_earth: isFin(log_pl_bmasse) ? Math.abs(log_pl_bmasse) : NaN,
    abs_log_insol_earth: isFin(log_pl_insol) ? Math.abs(log_pl_insol) : NaN,
    abs_log_eqt_earth: isFin(eqt_rec) ? Math.abs(safeLog10(eqt_rec / EARTH_EQT_K)) : NaN,
    abs_log_dens_earth: isFin(dens_rec) ? Math.abs(safeLog10(dens_rec / EARTH_DENSITY_GCM3)) : NaN,
    is_transit: disc === 'Transit' ? 1.0 : 0.0,
    is_rv: disc === 'Radial Velocity' ? 1.0 : 0.0,
    is_msini: mprov.includes('msini') ? 1.0 : 0.0,
    is_mr_relation: mprov.includes('m-r') ? 1.0 : 0.0,
    miss_pl_rade: isFin(pl_rade) ? 0.0 : 1.0,
    miss_pl_bmasse: isFin(pl_bmasse) ? 0.0 : 1.0,
    miss_pl_insol: isFin(pl_insol) ? 0.0 : 1.0,
    miss_pl_eqt: isFin(pl_eqt) ? 0.0 : 1.0,
    miss_pl_orbeccen: isFin(pl_orbeccen) ? 0.0 : 1.0,
    miss_pl_orbsmax: isFin(pl_orbsmax) ? 0.0 : 1.0,
    miss_st_teff: isFin(st_teff) ? 0.0 : 1.0,
    hz_opt_coord,
    hz_con_coord,
    hz_opt_dist_outside,
    hz_con_dist_outside,
    hz_in_opt_phys,
    hz_in_con_phys,
    log_rade_over_1p6: safeLog10(rade_rec / 1.6),
    log_mass_over_5: safeLog10(mass_rec / 5.0),
    phys_esi_interior,
    phys_esi_surface,
    phys_esi_global,
  };

  const xRaw = new Float32Array(featureNames.length);
  const xMissing = new Float32Array(featureNames.length);
  for (let i = 0; i < featureNames.length; i++) {
    const val = map[featureNames[i]];
    if (isFin(val)) {
      xRaw[i] = val;
      xMissing[i] = 0.0;
    } else {
      xRaw[i] = 0.0;
      xMissing[i] = 1.0;
    }
  }

  let hzZoneLabel = 'Outside HZ';
  if (hz_in_con_phys > 0.5) hzZoneLabel = 'Conservative HZ';
  else if (hz_in_opt_phys > 0.5) hzZoneLabel = 'Optimistic HZ';
  else if (isFin(insol_rec) && isFin(hz.hz_recent_venus) && insol_rec > hz.hz_recent_venus) {
    hzZoneLabel = 'Too Hot (Inner)';
  } else if (isFin(insol_rec) && isFin(hz.hz_early_mars) && insol_rec < hz.hz_early_mars) {
    hzZoneLabel = 'Too Cold (Outer)';
  }

  return {
    xRaw,
    xMissing,
    derived: {
      rade_rec,
      mass_rec,
      dens_rec,
      a_rec,
      insol_rec,
      eqt_rec,
      st_lum_rec,
      surf_grav,
      esc_vel,
      hzZoneLabel,
      hz_in_con: hz_in_con_phys > 0.5,
      hz_in_opt: hz_in_opt_phys > 0.5,
      reconstructed: {
        rade: !isFin(pl_rade) && isFin(rade_rec),
        mass: !isFin(pl_bmasse) && isFin(mass_rec),
        a: !isFin(pl_orbsmax) && isFin(a_rec),
        insol: !isFin(pl_insol) && isFin(insol_rec),
        eqt: !isFin(pl_eqt) && isFin(eqt_rec),
      },
    },
  };
}

/**
 * Convert Equatorial J2000 (ra, dec) in degrees + distance (parsecs)
 * into 3D Galactic Cartesian coordinates (Y = Galactic North, XZ = Milky Way plane).
 * Uses smooth log-radial compression so both 1.3 pc Proxima Cen and 2000 pc Kepler stars look great.
 */
export function equatorialToGalacticXYZ(raDeg, decDeg, distPc) {
  const ra = ((isFin(raDeg) ? raDeg : 0) * Math.PI) / 180.0;
  const dec = ((isFin(decDeg) ? decDeg : 0) * Math.PI) / 180.0;

  // Unit vector in ICRS / J2000 equatorial coordinates
  const cosDec = Math.cos(dec);
  const xe = cosDec * Math.cos(ra);
  const ye = cosDec * Math.sin(ra);
  const ze = Math.sin(dec);

  // Standard IAU J2000 Equatorial -> Galactic rotation matrix
  const xg = -0.0548755604 * xe - 0.8734370902 * ye - 0.4838350155 * ze;
  const yg = 0.4941094279 * xe - 0.4448296300 * ye + 0.7469822445 * ze;
  const zg = -0.8676661490 * xe - 0.1980763734 * ye + 0.4559837762 * ze;

  const d = isFin(distPc) && distPc > 0 ? distPc : 320.0;
  // Map distance [1 pc .. 8000 pc] -> scene radius [3.2 .. 46] via log10(1 + d/3)
  const r = 13.8 * Math.log10(1.0 + d / 2.2);

  // Three.js Y-up: Galactic North (zg) -> Y, Galactic Center (xg) -> X, yg -> Z
  return [xg * r, zg * r, yg * r];
}

/**
 * Map physical parameters (insol S_earth, radius R_earth, stellar T_eff K)
 * into normalized 3D Physics Feature Space ([-38, 38]).
 * X: log10(insol) (reversed: hot on left, cold on right — matches standard astrophysics HZ plots!)
 * Y: log10(radius) (sub-Earth bottom -> gas giants top)
 * Z: st_teff (M-dwarfs front -> F/A stars back)
 */
export function physicsToSpaceXYZ(insol, rade, teff) {
  const s = isFin(insol) && insol > 0 ? insol : 10.0;
  const r = isFin(rade) && rade > 0 ? rade : 2.2;
  const t = isFin(teff) && teff > 0 ? teff : 5400.0;

  // X: log10(S) in [-2.5, 4.5] -> reversed to [36, -36] (hot left, cool right)
  const logS = clamp(Math.log10(s), -2.5, 4.5);
  const x = ((1.0 - (logS - -2.5) / 7.0) * 2.0 - 1.0) * 36.0;

  // Y: log10(R) in [-0.55, 1.45] (~0.28 R_e to 28 R_e) -> [-26, 26]
  const logR = clamp(Math.log10(r), -0.55, 1.45);
  const y = (((logR - -0.55) / 2.0) * 2.0 - 1.0) * 26.0;

  // Z: st_teff in [2500, 7500] -> [-28, 28]
  const tc = clamp(t, 2500.0, 7500.0);
  const z = (((tc - 2500.0) / 5000.0) * 2.0 - 1.0) * 28.0;

  return [x, y, z];
}

/**
 * Physically motivated Planck blackbody RGB (0..1) from stellar effective temperature (K).
 */
export function blackbodyRGB(teffK) {
  const temp = clamp(isFin(teffK) ? teffK : SUN_TEFF_K, 2200, 12000) / 100.0;
  let r, g, b;

  if (temp <= 66) {
    r = 255;
    g = 99.4708025861 * Math.log(temp) - 161.1195681661;
    b = temp <= 19 ? 0 : 138.5177312231 * Math.log(temp - 10) - 305.0447927307;
  } else {
    r = 329.698727446 * Math.pow(temp - 60, -0.1332047592);
    g = 288.1221695283 * Math.pow(temp - 60, -0.0755148492);
    b = 255;
  }

  return [
    clamp(r / 255, 0.08, 1.0),
    clamp(g / 255, 0.08, 1.0),
    clamp(b / 255, 0.08, 1.0),
  ];
}

export function spectralClass(teffK) {
  if (!isFin(teffK)) return '—';
  if (teffK < 3700) return 'M-dwarf';
  if (teffK < 5200) return 'K-dwarf';
  if (teffK < 6000) return 'G-star';
  if (teffK < 7500) return 'F-star';
  return 'A/B-star';
}

export function planetClassLabel(rade, eqt) {
  if (!isFin(rade)) return 'Exoplanet';
  const temp = isFin(eqt) ? eqt : 300;
  if (rade > 6.0) return temp > 900 ? 'Hot Jupiter' : 'Gas Giant';
  if (rade > 3.5) return temp > 700 ? 'Hot Neptune' : 'Ice / Gas Giant';
  if (rade > 1.8) return temp > 500 ? 'Warm Sub-Neptune' : 'Sub-Neptune';
  if (rade > 1.25) return temp >= 190 && temp <= 330 ? 'Temperate Super-Earth' : 'Super-Earth';
  if (rade >= 0.7) return temp >= 190 && temp <= 330 ? 'Temperate Earth-size' : 'Terrestrial';
  return 'Sub-Earth';
}
