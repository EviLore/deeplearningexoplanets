/**
 * Main application controller connecting:
 *  - 6,476-planet NASA + PHL catalog
 *  - Three.js Universe & Procedural Star System Engine
 *  - Client-side PyTorch ONNX Deep Ensemble & Baseline MLP
 */

import { OnnxInferenceEngine } from './inference.js';
import { PC_TO_LY, planetClassLabel, spectralClass } from './physics.js';
import { ExoplanetScene } from './scene.js';

const CURATED_WORLDS = [
  { name: 'TRAPPIST-1 e', tag: 'TRAPPIST-1 e', recent: false },
  { name: 'Proxima Cen b', tag: 'Proxima Cen b', recent: false },
  { name: 'Kepler-442 b', tag: 'Kepler-442 b', recent: false },
  { name: 'TOI-700 d', tag: 'TOI-700 d', recent: false },
  { name: 'GJ 251 c', tag: 'GJ 251 c ★25', recent: true },
  { name: 'Gl 725 B c', tag: 'Gl 725 B c ★26', recent: true },
  { name: 'TOI-1266 d', tag: 'TOI-1266 d ★25', recent: true },
];

const LAB_PRESETS = [
  {
    id: 'earth',
    label: 'Earth',
    row: {
      label: 'Earth (Reference)',
      pl_rade: 1.0,
      pl_bmasse: 1.0,
      pl_insol: 1.0,
      pl_eqt: 255,
      pl_orbper: 365.25,
      pl_orbsmax: 1.0,
      pl_orbeccen: 0.017,
      st_teff: 5772,
      st_rad: 1.0,
      st_mass: 1.0,
      st_met: 0.0,
      st_logg: 4.44,
      sy_dist: 10.0,
      sy_pnum: 8,
      sy_snum: 1,
      discoverymethod: 'Transit',
      pl_bmassprov: 'Mass',
    },
  },
  {
    id: 'trappist1e',
    label: 'TRAPPIST-1 e',
    row: {
      label: 'TRAPPIST-1 e',
      pl_rade: 0.92,
      pl_bmasse: 0.692,
      pl_insol: 0.646,
      pl_eqt: 251,
      pl_orbper: 6.101,
      pl_orbsmax: 0.0293,
      pl_orbeccen: 0.005,
      st_teff: 2566,
      st_rad: 0.119,
      st_mass: 0.09,
      st_met: 0.04,
      st_logg: 5.24,
      sy_dist: 12.43,
      sy_pnum: 7,
      sy_snum: 1,
      discoverymethod: 'Transit',
      pl_bmassprov: 'Mass',
    },
  },
  {
    id: 'gj251c',
    label: 'GJ 251 c',
    row: {
      label: 'GJ 251 c (2025)',
      pl_rade: 1.8,
      pl_bmasse: 3.88,
      pl_insol: 0.404,
      pl_eqt: 216,
      pl_orbper: 53.65,
      pl_orbsmax: 0.196,
      pl_orbeccen: 0.0,
      st_teff: 3342,
      st_rad: 0.36,
      st_mass: 0.36,
      st_met: -0.05,
      st_logg: 4.88,
      sy_dist: 5.58,
      sy_pnum: 2,
      sy_snum: 1,
      discoverymethod: 'Radial Velocity',
      pl_bmassprov: 'Msini',
    },
  },
  {
    id: 'mars',
    label: 'Mars',
    row: {
      label: 'Mars (Cold Boundary)',
      pl_rade: 0.532,
      pl_bmasse: 0.107,
      pl_insol: 0.431,
      pl_eqt: 210,
      pl_orbper: 687.0,
      pl_orbsmax: 1.524,
      pl_orbeccen: 0.093,
      st_teff: 5772,
      st_rad: 1.0,
      st_mass: 1.0,
      st_met: 0.0,
      st_logg: 4.44,
      sy_dist: 10.0,
      sy_pnum: 8,
      sy_snum: 1,
      discoverymethod: 'Transit',
      pl_bmassprov: 'Mass',
    },
  },
  {
    id: 'superearth',
    label: 'Sub-Neptune',
    row: {
      label: 'Warm Sub-Neptune',
      pl_rade: 2.65,
      pl_bmasse: 8.4,
      pl_insol: 1.45,
      pl_eqt: 295,
      pl_orbper: 42.0,
      pl_orbsmax: 0.18,
      pl_orbeccen: 0.04,
      st_teff: 4450,
      st_rad: 0.65,
      st_mass: 0.68,
      st_met: 0.0,
      st_logg: 4.64,
      sy_dist: 35.0,
      sy_pnum: 2,
      sy_snum: 1,
      discoverymethod: 'Transit',
      pl_bmassprov: 'Mass',
    },
  },
  {
    id: 'hotjupiter',
    label: 'Hot Jupiter',
    row: {
      label: 'Hot Jupiter',
      pl_rade: 13.8,
      pl_bmasse: 340.0,
      pl_insol: 820.0,
      pl_eqt: 1420,
      pl_orbper: 3.52,
      pl_orbsmax: 0.047,
      pl_orbeccen: 0.01,
      st_teff: 6050,
      st_rad: 1.15,
      st_mass: 1.12,
      st_met: 0.12,
      st_logg: 4.36,
      sy_dist: 48.0,
      sy_pnum: 1,
      sy_snum: 1,
      discoverymethod: 'Transit',
      pl_bmassprov: 'Mass',
    },
  },
];

// Log & linear slider specs for Planet Lab
const SLIDER_SPECS = [
  { key: 'pl_rade', label: 'Planet Radius', unit: 'R⊕', min: 0.35, max: 18.0, log: true, droppable: true, fmt: (v) => v.toFixed(2) },
  { key: 'pl_bmasse', label: 'Planet Mass', unit: 'M⊕', min: 0.05, max: 600.0, log: true, droppable: true, fmt: (v) => (v < 10 ? v.toFixed(2) : v.toFixed(1)) },
  { key: 'pl_insol', label: 'Insolation Flux', unit: 'S⊕', min: 0.04, max: 1200.0, log: true, droppable: true, fmt: (v) => (v < 10 ? v.toFixed(2) : v.toFixed(0)) },
  { key: 'pl_eqt', label: 'Equilibrium Temp', unit: 'K', min: 110, max: 1800, log: false, droppable: true, fmt: (v) => Math.round(v) },
  { key: 'pl_orbper', label: 'Orbital Period', unit: 'd', min: 0.8, max: 1200, log: true, droppable: false, fmt: (v) => (v < 10 ? v.toFixed(2) : v.toFixed(1)) },
  { key: 'pl_orbsmax', label: 'Semi-Major Axis', unit: 'AU', min: 0.01, max: 3.5, log: true, droppable: true, fmt: (v) => (v < 0.1 ? v.toFixed(4) : v.toFixed(3)) },
  { key: 'pl_orbeccen', label: 'Eccentricity', unit: '', min: 0.0, max: 0.7, log: false, droppable: true, fmt: (v) => v.toFixed(3) },
  { key: 'st_teff', label: 'Host Star Temp', unit: 'K', min: 2500, max: 7200, log: false, droppable: false, fmt: (v) => Math.round(v) },
  { key: 'st_rad', label: 'Host Star Radius', unit: 'R☉', min: 0.1, max: 2.5, log: true, droppable: false, fmt: (v) => v.toFixed(2) },
  { key: 'st_mass', label: 'Host Star Mass', unit: 'M☉', min: 0.08, max: 2.2, log: true, droppable: false, fmt: (v) => v.toFixed(2) },
];

const state = {
  catalogData: null,
  planets: [],
  planetIndexByName: new Map(),
  mode: 'galactic', // 'galactic' | 'physics' | 'system' | 'lab'
  lastUniverseMode: 'galactic',
  catalog: 'ps_default',
  model: 'deep_ensemble',
  filter: 'all',
  selectedIdx: -1,
  labRow: { ...LAB_PRESETS[0].row },
  labDropped: new Set(),
  labInferQueued: false,
  labInferRunning: false,
};

const el = {
  canvas: document.getElementById('gl-canvas'),
  labelsLayer: document.getElementById('labels-layer'),
  tooltip: document.getElementById('hover-tooltip'),
  loadingScreen: document.getElementById('loading-screen'),
  loadingSub: document.getElementById('loading-sub'),
  controlDock: document.getElementById('control-dock'),
  systemNav: document.getElementById('system-nav'),
  btnBackUniverse: document.getElementById('btn-back-universe'),
  camToggle: document.getElementById('cam-toggle'),
  inspectorDrawer: document.getElementById('inspector-drawer'),
  labDrawer: document.getElementById('lab-drawer'),
  searchInput: document.getElementById('search-input'),
  searchResults: document.getElementById('search-results'),
  quickChips: document.getElementById('quick-chips'),
  regimeNote: document.getElementById('regime-note'),
  kpiPrauc: document.getElementById('kpi-prauc'),
  kpiR2: document.getElementById('kpi-r2'),
  kpiHits: document.getElementById('kpi-hits'),
  kpiHitBar: document.getElementById('kpi-hit-bar'),
  kpiCaption: document.getElementById('kpi-caption'),
  onnxStatusPill: document.getElementById('onnx-status-pill'),
  labPresets: document.getElementById('lab-presets'),
  labSliders: document.getElementById('lab-sliders'),
  labEnsProb: document.getElementById('lab-ens-prob'),
  labEnsSub: document.getElementById('lab-ens-sub'),
  labHzBadge: document.getElementById('lab-hz-badge'),
  labMlpProb: document.getElementById('lab-mlp-prob'),
  labLatency: document.getElementById('lab-latency'),
  labReconBox: document.getElementById('lab-recon-box'),
  btnDropSparse: document.getElementById('btn-drop-sparse'),
  btnRestoreAll: document.getElementById('btn-restore-all'),
  legendBar: document.getElementById('legend-bar'),
};

const engine = new OnnxInferenceEngine();
let scene = null;

function fmtPct(p, digits = 1) {
  if (p === null || p === undefined || !Number.isFinite(p)) return '—';
  return `${(p * 100).toFixed(digits)}%`;
}

function fmtNum(v, digits = 2, suffix = '') {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return `${Number(v).toFixed(digits)}${suffix}`;
}

function getProb(p, catalog = state.catalog, model = state.model) {
  if (catalog === 'ps_default') {
    if (model === 'hybrid_ensemble') return p.ph_d ?? p.pe_d ?? 0;
    if (model === 'baseline_mlp') return p.pm_d ?? 0;
    return p.pe_d ?? 0;
  }
  if (model === 'hybrid_ensemble') return p.ph_c ?? p.pe_c ?? 0;
  if (model === 'baseline_mlp') return p.pm_c ?? 0;
  return p.pe_c ?? 0;
}

function statusMeta(st) {
  if (st === 1) return { label: 'Conservative Habitable (PHL)', cls: 'con' };
  if (st === 2) return { label: 'Optimistic Habitable (PHL)', cls: 'opt' };
  if (st === 3) return { label: 'Post-March-2024 NASA Discovery', cls: 'cand' };
  return { label: 'Non-Habitable (PHL)', cls: 'non' };
}

function refreshUniverseVisuals() {
  if (!scene || !state.catalogData) return;
  const stats = scene.updateVisuals({
    catalog: state.catalog,
    model: state.model,
    filter: state.filter,
    selectedIdx: state.selectedIdx,
  });

  const kpi = state.catalogData.meta.benchmarks[state.catalog][state.model];
  const isMlp = state.model === 'baseline_mlp';

  el.regimeNote.textContent = state.catalog === 'ps_default' ? '≤88% missing' : 'composite fill';
  el.regimeNote.style.color = state.catalog === 'ps_default' ? 'var(--amber)' : 'var(--cyan)';

  el.kpiPrauc.textContent = kpi.pr_auc.toFixed(4);
  el.kpiPrauc.className = `kpi-val ${isMlp ? 'warn' : 'good'}`;

  el.kpiR2.textContent = `${(kpi.recall_2pct * 100).toFixed(1)}%`;
  el.kpiR2.className = `kpi-val ${isMlp ? 'warn' : 'good'}`;

  if (stats) {
    el.kpiHits.textContent = `${stats.hitsInTop2}/${stats.totalHab}`;
    el.kpiHits.className = `kpi-val ${stats.missedInTop2 > 10 ? 'warn' : 'good'}`;
    el.kpiHitBar.style.width = `${((stats.hitsInTop2 / stats.totalHab) * 100).toFixed(1)}%`;

    const modelName =
      state.model === 'deep_ensemble'
        ? 'Deep Ensemble'
        : state.model === 'hybrid_ensemble'
          ? 'Hybrid Ensemble'
          : 'Standard MLP';
    const catDesc = state.catalog === 'ps_default' ? 'sparse single-paper telemetry' : 'composite NASA catalog';

    if (stats.missedInTop2 <= 3) {
      el.kpiCaption.textContent = `${modelName} recovers ${stats.hitsInTop2} of ${stats.totalHab} habitable worlds in the top 2% telescope queue on ${catDesc}.`;
    } else {
      el.kpiCaption.textContent = `${modelName} misses ${stats.missedInTop2} habitable worlds (coral rings) in the top 2% queue on ${catDesc}.`;
    }
  }
}

function switchTopMode(mode) {
  state.mode = mode;
  document.querySelectorAll('.mode-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });

  if (mode === 'galactic' || mode === 'physics') {
    state.lastUniverseMode = mode;
    el.controlDock.classList.remove('hidden');
    el.systemNav.classList.add('hidden');
    el.inspectorDrawer.classList.add('hidden');
    el.labDrawer.classList.add('hidden');
    el.legendBar.style.display = 'flex';
    scene.setMode(mode);
  } else if (mode === 'lab') {
    el.controlDock.classList.add('hidden');
    el.inspectorDrawer.classList.add('hidden');
    el.systemNav.classList.remove('hidden');
    el.labDrawer.classList.remove('hidden');
    el.legendBar.style.display = 'none';
    setCamButtons('closeup');
    enterPlanetLab();
  }
}

function setCamButtons(view) {
  el.camToggle.querySelectorAll('.cam-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.cam === view);
  });
}

function inspectPlanet(idx) {
  if (idx < 0 || idx >= state.planets.length) return;
  state.selectedIdx = idx;
  state.mode = 'system';
  const p = state.planets[idx];

  document.querySelectorAll('.mode-tab').forEach((b) => b.classList.remove('active'));
  el.tooltip.classList.add('hidden');
  el.controlDock.classList.add('hidden');
  el.labDrawer.classList.add('hidden');
  el.systemNav.classList.remove('hidden');
  el.inspectorDrawer.classList.remove('hidden');
  el.legendBar.style.display = 'none';

  const probEns = getProb(p, state.catalog, 'deep_ensemble');
  const probMlp = getProb(p, state.catalog, 'baseline_mlp');
  scene.inspectPlanetSystem(p, state.planets, probEns, 'orbit');
  setCamButtons('orbit');

  renderInspector(p, probEns, probMlp);
}

function renderInspector(p, probEns, probMlp) {
  const sm = statusMeta(p.st);
  const distLy = p.d ? `${(p.d * PC_TO_LY).toFixed(1)} ly (${p.d.toFixed(1)} pc)` : 'Distance unknown';
  const subParts = [p.h, spectralClass(p.te), p.c, distLy].filter(Boolean).join(' · ');
  const pClass = planetClassLabel(p.r, p.t ?? p.tr);
  const insolVal = p.s ?? p.sr;
  const eqtVal = p.t ?? p.tr;

  const siblings = state.planets
    .map((x, idx) => ({ x, idx }))
    .filter((o) => o.x.h === p.h)
    .sort((a, b) => (a.x.a ?? a.x.op ?? 999) - (b.x.a ?? b.x.op ?? 999));

  const siblingHtml =
    siblings.length > 1
      ? `
    <div>
      <div class="section-label"><span>Host Star System (${siblings.length} Planets)</span></div>
      <div class="quick-chips">
        ${siblings
          .map(
            ({ x, idx }) => `
          <button class="quick-chip ${x.n === p.n ? 'recent' : ''}" data-sib-idx="${idx}" style="${
            x.n === p.n ? 'border-color:#38bdf8;background:rgba(56,189,248,0.2);color:#fff;' : ''
          }">${x.n}</button>`
          )
          .join('')}
      </div>
    </div>`
      : '';

  const esiText =
    p.esi !== null && p.esi !== undefined
      ? `Pred ${p.pesi?.toFixed(3) ?? '—'} · PHL ${p.esi.toFixed(3)}`
      : `Predicted ${p.pesi?.toFixed(3) ?? '—'}`;

  el.inspectorDrawer.innerHTML = `
    <div class="drawer-header">
      <div>
        <div class="drawer-title">${p.n}</div>
        <div class="drawer-sub">${pClass} · Discovered ${p.y ?? '—'} (${p.m || 'NASA'})</div>
        <div class="drawer-sub">${subParts}</div>
        <span class="status-badge ${sm.cls}">${sm.label}</span>
      </div>
      <button class="icon-close" id="btn-close-inspector" title="Back to Universe">×</button>
    </div>

    <div class="prob-panel">
      <div>
        <div class="prob-row-head">
          <span class="prob-lbl">Deep Ensemble P(Habitable)</span>
          <span class="prob-num" style="color:${probEns >= 0.5 ? 'var(--emerald)' : 'var(--text)'}">
            ${fmtPct(probEns, 1)}${p.std !== null ? ` <span class="prob-sub">±${(p.std * 100).toFixed(1)}%</span>` : ''}
          </span>
        </div>
        <div class="meter"><div class="meter-fill ens" style="width:${(probEns * 100).toFixed(1)}%"></div></div>
        <div class="member-split">
          <span>PLR-TabResNet: ${fmtPct(p.pr, 1)}</span>
          <span>FT-Transformer: ${fmtPct(p.pf, 1)}</span>
        </div>
      </div>

      <div>
        <div class="prob-row-head">
          <span class="prob-lbl">Standard MLP Baseline (${state.catalog === 'ps_default' ? 'Sparse' : 'Composite'})</span>
          <span class="prob-num sm" style="color:var(--coral)">${fmtPct(probMlp, 1)}</span>
        </div>
        <div class="meter"><div class="meter-fill mlp" style="width:${(probMlp * 100).toFixed(1)}%"></div></div>
      </div>

      <div>
        <div class="prob-row-head">
          <span class="prob-lbl">Earth Similarity Index (ESI)</span>
          <span class="prob-num sm" style="color:var(--cyan)">${esiText}</span>
        </div>
        <div class="meter"><div class="meter-fill esi" style="width:${((p.pesi ?? p.esi ?? 0) * 100).toFixed(1)}%"></div></div>
      </div>
    </div>

    <div>
      <div class="section-label"><span>NASA Physical Telemetry</span></div>
      <div class="telem-grid">
        <div class="telem-tile"><div class="telem-k">Radius</div><div class="telem-v">${fmtNum(p.r, 2, ' R⊕')}</div></div>
        <div class="telem-tile"><div class="telem-k">Mass</div><div class="telem-v">${fmtNum(p.ms, 2, ' M⊕')}</div></div>
        <div class="telem-tile"><div class="telem-k">Insolation${p.s === null && p.sr !== null ? ' (est)' : ''}</div><div class="telem-v">${fmtNum(insolVal, 2, ' S⊕')}</div></div>
        <div class="telem-tile"><div class="telem-k">Eq. Temp${p.t === null && p.tr !== null ? ' (est)' : ''}</div><div class="telem-v">${eqtVal ? `${Math.round(eqtVal)} K` : '—'}</div></div>
        <div class="telem-tile"><div class="telem-k">Orbital Period</div><div class="telem-v">${fmtNum(p.op, 1, ' d')}</div></div>
        <div class="telem-tile"><div class="telem-k">Semi-Major Axis</div><div class="telem-v">${p.a ? `${p.a.toFixed(3)} AU` : '—'}</div></div>
        <div class="telem-tile"><div class="telem-k">Host Star Teff</div><div class="telem-v">${p.te ? `${Math.round(p.te)} K` : '—'}</div></div>
        <div class="telem-tile"><div class="telem-k">Sparse Missing</div><div class="telem-v">${p.st === 3 ? 'Recent NASA' : `${p.md} / 11 cols`}</div></div>
      </div>
    </div>

    ${siblingHtml}

    <button class="cta-btn" id="btn-open-in-lab">Open in Planet Lab (Live PyTorch ONNX) →</button>
  `;

  el.inspectorDrawer.querySelector('#btn-close-inspector').addEventListener('click', () => {
    switchTopMode(state.lastUniverseMode);
  });

  el.inspectorDrawer.querySelectorAll('[data-sib-idx]').forEach((btn) => {
    btn.addEventListener('click', () => inspectPlanet(Number(btn.dataset.sibIdx)));
  });

  el.inspectorDrawer.querySelector('#btn-open-in-lab').addEventListener('click', () => {
    loadPlanetIntoLab(p);
  });
}

function loadPlanetIntoLab(p) {
  state.labDropped.clear();
  const row = {
    label: p.n,
    pl_rade: p.r ?? 1.0,
    pl_bmasse: p.ms ?? 1.0,
    pl_insol: p.s ?? p.sr ?? 1.0,
    pl_eqt: p.t ?? p.tr ?? 255,
    pl_orbper: p.op ?? 365.25,
    pl_orbsmax: p.a ?? 1.0,
    pl_orbeccen: p.e ?? 0.0,
    st_teff: p.te ?? 5772,
    st_rad: p.srad ?? 1.0,
    st_mass: p.sm ?? 1.0,
    st_met: 0.0,
    st_logg: 4.44,
    sy_dist: p.d ?? 15.0,
    sy_pnum: p.np ?? 1,
    sy_snum: 1,
    discoverymethod: p.m || 'Transit',
    pl_bmassprov: p.m === 'Radial Velocity' ? 'Msini' : 'Mass',
  };
  if (p.ms === null || p.ms === undefined) state.labDropped.add('pl_bmasse');
  if (p.s === null || p.s === undefined) state.labDropped.add('pl_insol');
  if (p.t === null || p.t === undefined) state.labDropped.add('pl_eqt');
  if (p.e === null || p.e === undefined) state.labDropped.add('pl_orbeccen');

  state.labRow = row;
  syncLabSlidersFromState();
  switchTopMode('lab');
}

/* ==================== Planet Lab (ONNX WASM) ==================== */

function sliderToVal(spec, t) {
  if (spec.log) {
    const lmin = Math.log10(spec.min);
    const lmax = Math.log10(spec.max);
    return Math.pow(10, lmin + t * (lmax - lmin));
  }
  return spec.min + t * (spec.max - spec.min);
}

function valToSlider(spec, val) {
  const clamped = Math.min(Math.max(val, spec.min), spec.max);
  if (spec.log) {
    const lmin = Math.log10(spec.min);
    const lmax = Math.log10(spec.max);
    return (Math.log10(clamped) - lmin) / (lmax - lmin);
  }
  return (clamped - spec.min) / (spec.max - spec.min);
}

function buildLabUI() {
  // Preset chips
  el.labPresets.innerHTML = LAB_PRESETS.map(
    (pr) => `<button class="quick-chip" data-preset="${pr.id}">${pr.label}</button>`
  ).join('');
  el.labPresets.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const preset = LAB_PRESETS.find((x) => x.id === btn.dataset.preset);
      if (!preset) return;
      state.labRow = { ...preset.row };
      state.labDropped.clear();
      syncLabSlidersFromState();
      scene.updateLabPreview(getEffectiveLabRow(), null, true);
      scheduleLabInference();
    });
  });

  // Sliders
  el.labSliders.innerHTML = SLIDER_SPECS.map(
    (s) => `
    <div class="slider-row" data-srow="${s.key}">
      <div class="slider-head">
        <span class="slider-name">${s.label}</span>
        <div class="slider-right">
          <span class="slider-val" data-sval="${s.key}">—</span>
          ${
            s.droppable
              ? `<button class="miss-toggle" data-drop="${s.key}" title="Toggle whether this NASA measurement is missing">Measured</button>`
              : ''
          }
        </div>
      </div>
      <input type="range" min="0" max="1" step="0.002" data-sinput="${s.key}" />
    </div>`
  ).join('');

  SLIDER_SPECS.forEach((spec) => {
    const input = el.labSliders.querySelector(`[data-sinput="${spec.key}"]`);
    input.addEventListener('input', () => {
      const val = sliderToVal(spec, Number(input.value));
      state.labRow[spec.key] = val;
      updateSingleSliderLabel(spec);
      scheduleLabInference();
    });

    const dropBtn = el.labSliders.querySelector(`[data-drop="${spec.key}"]`);
    if (dropBtn) {
      dropBtn.addEventListener('click', () => {
        if (state.labDropped.has(spec.key)) state.labDropped.delete(spec.key);
        else state.labDropped.add(spec.key);
        syncLabSlidersFromState();
        scheduleLabInference();
      });
    }
  });

  el.btnDropSparse.addEventListener('click', () => {
    state.labDropped.add('pl_bmasse');
    state.labDropped.add('pl_insol');
    state.labDropped.add('pl_eqt');
    state.labDropped.add('pl_orbsmax');
    state.labDropped.add('pl_orbeccen');
    syncLabSlidersFromState();
    scheduleLabInference();
  });

  el.btnRestoreAll.addEventListener('click', () => {
    state.labDropped.clear();
    syncLabSlidersFromState();
    scheduleLabInference();
  });

  syncLabSlidersFromState();
}

function updateSingleSliderLabel(spec, derived = null) {
  const rowEl = el.labSliders.querySelector(`[data-srow="${spec.key}"]`);
  const valEl = el.labSliders.querySelector(`[data-sval="${spec.key}"]`);
  const inputEl = el.labSliders.querySelector(`[data-sinput="${spec.key}"]`);
  const dropBtn = el.labSliders.querySelector(`[data-drop="${spec.key}"]`);
  const dropped = state.labDropped.has(spec.key);

  rowEl.classList.toggle('is-missing', dropped);
  inputEl.disabled = dropped;
  if (dropBtn) {
    dropBtn.textContent = dropped ? 'Missing' : 'Measured';
    dropBtn.classList.toggle('dropped', dropped);
  }

  if (dropped) {
    let reconVal = null;
    if (derived) {
      if (spec.key === 'pl_rade') reconVal = derived.rade_rec;
      if (spec.key === 'pl_bmasse') reconVal = derived.mass_rec;
      if (spec.key === 'pl_insol') reconVal = derived.insol_rec;
      if (spec.key === 'pl_eqt') reconVal = derived.eqt_rec;
      if (spec.key === 'pl_orbsmax') reconVal = derived.a_rec;
    }
    valEl.classList.add('reconstructed');
    valEl.textContent =
      reconVal !== null && Number.isFinite(reconVal)
        ? `NaN → ${spec.fmt(reconVal)} ${spec.unit}`.trim()
        : 'Missing (NaN)';
  } else {
    valEl.classList.remove('reconstructed');
    const v = state.labRow[spec.key];
    valEl.textContent = `${spec.fmt(v)} ${spec.unit}`.trim();
  }
}

function syncLabSlidersFromState(derived = null) {
  SLIDER_SPECS.forEach((spec) => {
    const input = el.labSliders.querySelector(`[data-sinput="${spec.key}"]`);
    input.value = String(valToSlider(spec, state.labRow[spec.key]));
    updateSingleSliderLabel(spec, derived);
  });
}

function getEffectiveLabRow() {
  const row = { ...state.labRow };
  for (const k of state.labDropped) {
    row[k] = null;
  }
  return row;
}

async function enterPlanetLab() {
  const effRow = getEffectiveLabRow();
  scene.updateLabPreview(effRow, null, true);

  try {
    await engine.init((status, msg) => {
      el.onnxStatusPill.className = `onnx-status ${status === 'ready' ? '' : status}`;
      el.onnxStatusPill.textContent = status === 'ready' ? 'ONNX WASM Ready' : msg;
    });
    scheduleLabInference();
  } catch (err) {
    el.onnxStatusPill.className = 'onnx-status error';
    el.onnxStatusPill.textContent = 'ONNX Load Error';
  }
}

function scheduleLabInference() {
  if (state.mode !== 'lab') return;
  if (state.labInferRunning) {
    state.labInferQueued = true;
    return;
  }
  runLabInferenceLoop();
}

async function runLabInferenceLoop() {
  state.labInferRunning = true;
  do {
    state.labInferQueued = false;
    const effRow = getEffectiveLabRow();
    try {
      const res = await engine.predict(effRow);
      renderLabInference(res, effRow);
    } catch (err) {
      console.error('ONNX inference error:', err);
    }
  } while (state.labInferQueued && state.mode === 'lab');
  state.labInferRunning = false;
}

function renderLabInference(res, effRow) {
  const d = res.deep;
  const m = res.mlp;

  el.labEnsProb.textContent = fmtPct(d.prob, 1);
  el.labEnsProb.style.color = d.prob >= 0.5 ? 'var(--emerald)' : d.prob >= 0.15 ? 'var(--amber)' : 'var(--text-muted)';
  el.labEnsSub.textContent = `±${(d.std * 100).toFixed(1)}% · ResNet ${fmtPct(d.resnet, 0)} · FT-T ${fmtPct(d.ftt, 0)} · ESI ${d.esi.toFixed(2)}`;

  el.labMlpProb.textContent = fmtPct(m.prob, 1);
  el.labMlpProb.style.color = m.prob >= 0.5 ? 'var(--emerald)' : 'var(--coral)';
  el.labLatency.textContent = `WASM · ${res.latencyMs.toFixed(1)} ms`;

  const hzLbl = res.derived.hzZoneLabel;
  el.labHzBadge.textContent = hzLbl;
  el.labHzBadge.className = `status-badge ${
    res.derived.hz_in_con ? 'con' : res.derived.hz_in_opt ? 'opt' : 'non'
  }`;

  // Update missing labels with reconstructed physics values
  SLIDER_SPECS.forEach((spec) => updateSingleSliderLabel(spec, res.derived));

  // Show physics reconstruction summary when measurements are dropped
  const reconNotes = [];
  if (res.derived.reconstructed.rade) reconNotes.push(`Radius → ${res.derived.rade_rec.toFixed(2)} R⊕ (Chen–Kipping)`);
  if (res.derived.reconstructed.mass) reconNotes.push(`Mass → ${res.derived.mass_rec.toFixed(2)} M⊕ (Chen–Kipping)`);
  if (res.derived.reconstructed.a) reconNotes.push(`a → ${res.derived.a_rec.toFixed(3)} AU (Kepler 3rd)`);
  if (res.derived.reconstructed.insol) reconNotes.push(`Insol → ${res.derived.insol_rec.toFixed(2)} S⊕ (Stefan–Boltzmann)`);
  if (res.derived.reconstructed.eqt) reconNotes.push(`EqT → ${Math.round(res.derived.eqt_rec)} K (Albedo 0.30)`);

  if (reconNotes.length > 0) {
    el.labReconBox.classList.remove('hidden');
    el.labReconBox.innerHTML = `<strong>Physics Reconstructed Live:</strong> ${reconNotes.join(' · ')}`;
  } else {
    el.labReconBox.classList.add('hidden');
  }

  scene.updateLabPreview(effRow, res, false);
}

/* ==================== Search & Tooltip ==================== */

function renderTooltip(idx, x, y) {
  if (idx === -1) {
    el.tooltip.classList.add('hidden');
    return;
  }
  const p = state.planets[idx];
  const prob = getProb(p);
  const sm = statusMeta(p.st);
  const insol = p.s ?? p.sr;
  const distLy = p.d ? `${(p.d * PC_TO_LY).toFixed(0)} ly` : '—';

  el.tooltip.innerHTML = `
    <div class="tt-name">
      <span>${p.n}</span>
      <span style="font-family:var(--font-mono);color:${prob >= 0.5 ? 'var(--emerald)' : 'var(--cyan)'}">${fmtPct(prob, 1)}</span>
    </div>
    <div class="tt-sub">${sm.label} · ${distLy}</div>
    <div class="tt-grid">
      <span class="tt-k">Radius</span><span class="tt-v">${fmtNum(p.r, 2, ' R⊕')}</span>
      <span class="tt-k">Insolation</span><span class="tt-v">${fmtNum(insol, 2, ' S⊕')}</span>
      <span class="tt-k">Star Teff</span><span class="tt-v">${p.te ? `${Math.round(p.te)} K` : '—'}</span>
      <span class="tt-k">Pred ESI</span><span class="tt-v">${fmtNum(p.pesi ?? p.esi, 3)}</span>
    </div>
  `;
  el.tooltip.classList.remove('hidden');
  positionTooltip(x, y);
}

function positionTooltip(x, y) {
  const pad = 16;
  const w = el.tooltip.offsetWidth || 210;
  const h = el.tooltip.offsetHeight || 110;
  const tx = x + pad + w > window.innerWidth ? x - w - pad : x + pad;
  const ty = y + pad + h > window.innerHeight ? y - h - pad : y + pad;
  el.tooltip.style.left = `${tx}px`;
  el.tooltip.style.top = `${ty}px`;
}

function setupSearch() {
  el.searchInput.addEventListener('input', () => {
    const q = el.searchInput.value.trim().toLowerCase();
    if (!q) {
      el.searchResults.classList.add('hidden');
      return;
    }
    const matches = [];
    for (let i = 0; i < state.planets.length; i++) {
      const p = state.planets[i];
      if (p.n.toLowerCase().includes(q) || p.h.toLowerCase().includes(q)) {
        matches.push({ p, idx: i });
        if (matches.length >= 12) break;
      }
    }
    if (!matches.length) {
      el.searchResults.innerHTML = `<div class="search-item"><span class="search-item-meta">No matching exoplanets</span></div>`;
    } else {
      el.searchResults.innerHTML = matches
        .map(
          ({ p, idx }) => `
        <div class="search-item" data-pick-idx="${idx}">
          <span class="search-item-name">${p.n}</span>
          <span class="search-item-meta">${fmtPct(getProb(p), 1)} · ${p.y ?? ''}</span>
        </div>`
        )
        .join('');
      el.searchResults.querySelectorAll('[data-pick-idx]').forEach((item) => {
        item.addEventListener('click', () => {
          el.searchResults.classList.add('hidden');
          el.searchInput.value = '';
          inspectPlanet(Number(item.dataset.pickIdx));
        });
      });
    }
    el.searchResults.classList.remove('hidden');
  });

  document.addEventListener('click', (e) => {
    if (!e.target.closest('.search-wrap')) {
      el.searchResults.classList.add('hidden');
    }
  });
}

function bindUI() {
  // Top mode tabs
  document.querySelectorAll('.mode-tab').forEach((btn) => {
    btn.addEventListener('click', () => switchTopMode(btn.dataset.mode));
  });

  // Catalog toggle
  document.querySelectorAll('#catalog-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.catalog = btn.dataset.catalog;
      document.querySelectorAll('#catalog-group .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
      refreshUniverseVisuals();
    });
  });

  // Model toggle
  document.querySelectorAll('#model-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.model = btn.dataset.model;
      document.querySelectorAll('#model-group .seg-btn').forEach((b) => {
        b.classList.remove('active', 'active-mlp');
        if (b === btn) b.classList.add(state.model === 'baseline_mlp' ? 'active-mlp' : 'active');
      });
      refreshUniverseVisuals();
    });
  });

  // Filter toggle
  document.querySelectorAll('#filter-group .filter-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.filter = btn.dataset.filter;
      document.querySelectorAll('#filter-group .filter-chip').forEach((b) => b.classList.toggle('active', b === btn));
      refreshUniverseVisuals();
    });
  });

  // Back to universe
  el.btnBackUniverse.addEventListener('click', () => {
    switchTopMode(state.lastUniverseMode);
  });

  // System / Lab camera toggle
  el.camToggle.querySelectorAll('.cam-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const view = btn.dataset.cam;
      setCamButtons(view);
      scene.setSystemCameraView(view, false);
    });
  });

  // Curated quick-jump chips
  el.quickChips.innerHTML = CURATED_WORLDS.map(
    (w) => `<button class="quick-chip ${w.recent ? 'recent' : ''}" data-world="${w.name}">${w.tag}</button>`
  ).join('');
  el.quickChips.querySelectorAll('[data-world]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = state.planetIndexByName.get(btn.dataset.world.toLowerCase());
      if (idx !== undefined) inspectPlanet(idx);
    });
  });

  // Keyboard shortcut: Escape exits inspector/lab back to Universe
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && (state.mode === 'system' || state.mode === 'lab')) {
      switchTopMode(state.lastUniverseMode);
    }
  });

  setupSearch();
  buildLabUI();
}

async function init() {
  try {
    el.loadingSub.textContent = 'Fetching 6,476 NASA exoplanets & out-of-fold predictions…';
    const resp = await fetch('./data/planets.json');
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading planets.json`);
    const data = await resp.json();

    state.catalogData = data;
    state.planets = data.planets;
    data.planets.forEach((p, idx) => state.planetIndexByName.set(p.n.toLowerCase(), idx));

    document.getElementById('catalog-count-pill').textContent = `${data.meta.n_total.toLocaleString()} NASA Worlds`;

    scene = new ExoplanetScene(el.canvas, el.labelsLayer, {
      onHover: (idx, x, y) => renderTooltip(idx, x, y),
      onHoverMove: (x, y) => positionTooltip(x, y),
      onSelect: (idx) => inspectPlanet(idx),
    });

    scene.loadCatalog(state.planets);
    bindUI();
    refreshUniverseVisuals();

    el.loadingScreen.classList.add('done');

    // Warm up ONNX engine quietly in the background after 3D universe renders
    setTimeout(() => {
      engine.init((status, msg) => {
        el.onnxStatusPill.className = `onnx-status ${status === 'ready' ? '' : status}`;
        el.onnxStatusPill.textContent = status === 'ready' ? 'ONNX WASM Ready' : msg;
      }).catch(() => {});
    }, 1200);
  } catch (err) {
    console.error(err);
    el.loadingSub.textContent = `Error: ${err.message}`;
    el.loadingSub.style.color = '#fb7185';
  }
}

init();
