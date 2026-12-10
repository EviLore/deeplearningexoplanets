/**
 * Unified Three.js WebGL Engine:
 *  - Universe Mode: 6,476 NASA exoplanets morphing smoothly between 3D Galactic Coordinates
 *    and 3D Physics Feature Space (with Kopparapu Habitable Zone manifold).
 *  - Star System / Planet Lab Mode: Procedural GLSL Host Star + Kopparapu HZ orbital rings +
 *    multi-planet Keplerian orbits + real-time 3D procedural exoplanet shader.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  blackbodyRGB,
  equatorialToGalacticXYZ,
  kopparapuHzAu,
  kopparapuHzFluxes,
  physicsToSpaceXYZ,
} from './physics.js';
import {
  CORONA_FRAG,
  CORONA_VERT,
  PLANET_FRAG,
  PLANET_VERT,
  STAR_FRAG,
  STAR_VERT,
  UNIVERSE_FRAG,
  UNIVERSE_VERT,
} from './shaders.js';

const COLOR_NONHAB_DIM = new THREE.Color('#476285');
const COLOR_NONHAB_MID = new THREE.Color('#6b8ab3');
const COLOR_CONSERVATIVE = new THREE.Color('#10b981');
const COLOR_OPTIMISTIC = new THREE.Color('#f59e0b');
const COLOR_CANDIDATE = new THREE.Color('#38bdf8');
const COLOR_MISSED = new THREE.Color('#fb7185');
const COLOR_FP_QUEUE = new THREE.Color('#a78bfa');

function hashSeed(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 1000) / 100.0;
}

export class ExoplanetScene {
  constructor(canvas, labelsLayer, callbacks = {}) {
    this.canvas = canvas;
    this.labelsLayer = labelsLayer;
    this.callbacks = callbacks;

    this.mode = 'galactic'; // 'galactic' | 'physics' | 'system' | 'lab'
    this.systemCameraView = 'orbit'; // 'orbit' | 'closeup'
    this.planets = [];
    this.galCoords = null;
    this.physCoords = null;

    this.morphCurrent = 0.0;
    this.morphTarget = 0.0;

    this.hoveredIdx = -1;
    this.selectedIdx = -1;
    this.visibleMask = null;
    this.currentProbs = null;
    this.top2Set = new Set();

    // Camera transition lerp state
    this.camAnim = null;
    this.pointer = new THREE.Vector2(-99, -99);
    this.pointerPx = { x: 0, y: 0 };
    this.pointerDownPos = { x: 0, y: 0 };
    this.isPointerOverCanvas = false;

    // Orbital animation state
    this.systemPlanets = [];
    this.focusedOrbitIdx = 0;
    this.labPlanetParams = null;

    this._initRenderer();
    this._initAmbientStarfield();
    this._initGalacticGuides();
    this._initPhysicsGuides();
    this._initSystemGroup();
    this._bindEvents();

    this.clock = new THREE.Clock();
    this._animate();
  }

  _initRenderer() {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#04070d');
    this.scene.fog = new THREE.FogExp2('#04070d', 0.0022);

    const w = this.canvas.clientWidth || window.innerWidth;
    const h = this.canvas.clientHeight || window.innerHeight;
    this.camera = new THREE.PerspectiveCamera(48, w / h, 0.05, 900);
    this.camera.position.set(32, 24, 52);

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.rotateSpeed = 0.65;
    this.controls.zoomSpeed = 0.9;
    this.controls.minDistance = 2.2;
    this.controls.maxDistance = 185;

    this.universeGroup = new THREE.Group();
    this.scene.add(this.universeGroup);
  }

  _initAmbientStarfield() {
    const count = 2000;
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    const palette = [
      new THREE.Color('#b8d4ff'),
      new THREE.Color('#e2ebff'),
      new THREE.Color('#fff1dc'),
      new THREE.Color('#ffd3a8'),
    ];
    for (let i = 0; i < count; i++) {
      const u = Math.random();
      const v = Math.random();
      const theta = u * 2.0 * Math.PI;
      const phi = Math.acos(2.0 * v - 1.0);
      const r = 210 + Math.random() * 180;
      pos[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      pos[i * 3 + 1] = r * Math.cos(phi);
      pos[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta);

      const c = palette[Math.floor(Math.random() * palette.length)];
      const dim = 0.25 + Math.random() * 0.45;
      col[i * 3] = c.r * dim;
      col[i * 3 + 1] = c.g * dim;
      col[i * 3 + 2] = c.b * dim;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const mat = new THREE.PointsMaterial({
      size: 1.15,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
    });
    this.ambientStars = new THREE.Points(geo, mat);
    this.scene.add(this.ambientStars);
  }

  _initGalacticGuides() {
    this.galacticGuides = new THREE.Group();
    this.galacticMaterials = [];
    this.galacticLabels = [];

    const ringSpecs = [
      { pc: 10, label: '10 pc (33 ly)' },
      { pc: 50, label: '50 pc' },
      { pc: 250, label: '250 pc' },
      { pc: 1000, label: '1,000 pc' },
    ];

    for (const spec of ringSpecs) {
      const r = 13.8 * Math.log10(1.0 + spec.pc / 2.2);
      const pts = [];
      const segs = 96;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: '#294263',
        transparent: true,
        opacity: 0.34,
        depthWrite: false,
      });
      this.galacticMaterials.push({ mat, baseOpacity: 0.34 });
      this.galacticGuides.add(new THREE.Line(geo, mat));
      this.galacticLabels.push({
        text: spec.label,
        pos: new THREE.Vector3(r + 0.8, 0.2, 0),
        kind: 'guide',
      });
    }

    // Crosshairs on Galactic plane
    const maxR = 13.8 * Math.log10(1.0 + 1000 / 2.2);
    const spokePts = [
      new THREE.Vector3(-maxR, 0, 0),
      new THREE.Vector3(maxR, 0, 0),
      new THREE.Vector3(0, 0, -maxR),
      new THREE.Vector3(0, 0, maxR),
    ];
    const spokeGeo = new THREE.BufferGeometry().setFromPoints(spokePts);
    const spokeMat = new THREE.LineBasicMaterial({
      color: '#1e334f',
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });
    this.galacticMaterials.push({ mat: spokeMat, baseOpacity: 0.28 });
    this.galacticGuides.add(new THREE.LineSegments(spokeGeo, spokeMat));

    // Sol origin beacon
    const solGeo = new THREE.SphereGeometry(0.42, 20, 20);
    const solMat = new THREE.MeshBasicMaterial({
      color: '#fde68a',
      transparent: true,
      opacity: 0.95,
    });
    this.galacticMaterials.push({ mat: solMat, baseOpacity: 0.95 });
    const solMesh = new THREE.Mesh(solGeo, solMat);
    this.galacticGuides.add(solMesh);

    const solHaloGeo = new THREE.SphereGeometry(0.95, 20, 20);
    const solHaloMat = new THREE.MeshBasicMaterial({
      color: '#f59e0b',
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    this.galacticMaterials.push({ mat: solHaloMat, baseOpacity: 0.22 });
    this.galacticGuides.add(new THREE.Mesh(solHaloGeo, solHaloMat));

    this.galacticLabels.push({
      text: 'Sol (Earth)',
      pos: new THREE.Vector3(0, 1.35, 0),
      kind: 'sol',
    });

    this.universeGroup.add(this.galacticGuides);
  }

  _initPhysicsGuides() {
    this.physicsGuides = new THREE.Group();
    this.physicsMaterials = [];
    this.physicsLabels = [];

    // Subtle 3D bounding grid in Physics Space: X [-36,36], Y [-26,26], Z [-28,28]
    const boxEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(72, 52, 56));
    const boxMat = new THREE.LineBasicMaterial({
      color: '#253954',
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
    });
    this.physicsMaterials.push({ mat: boxMat, baseOpacity: 0.35 });
    this.physicsGuides.add(new THREE.LineSegments(boxEdges, boxMat));

    // Floor grid lines on Y = -26
    const gridPts = [];
    for (let x = -36; x <= 36; x += 12) {
      gridPts.push(new THREE.Vector3(x, -26, -28), new THREE.Vector3(x, -26, 28));
    }
    for (let z = -28; z <= 28; z += 14) {
      gridPts.push(new THREE.Vector3(-36, -26, z), new THREE.Vector3(36, -26, z));
    }
    const gridGeo = new THREE.BufferGeometry().setFromPoints(gridPts);
    const gridMat = new THREE.LineBasicMaterial({
      color: '#1c2d45',
      transparent: true,
      opacity: 0.0,
      depthWrite: false,
    });
    this.physicsMaterials.push({ mat: gridMat, baseOpacity: 0.25 });
    this.physicsGuides.add(new THREE.LineSegments(gridGeo, gridMat));

    // Build curved 3D Kopparapu Habitable Zone Manifolds!
    // Spans st_teff in [2600, 7200] (Z) and rocky/super-Earth radii [0.5, 2.5 R_earth] (Y)
    const buildHzVolume = (innerKey, outerKey, rMin, rMax, colorHex, fillOpacity, edgeOpacity) => {
      const steps = 28;
      const yBot = physicsToSpaceXYZ(1.0, rMin, 5772)[1];
      const yTop = physicsToSpaceXYZ(1.0, rMax, 5772)[1];

      const positions = [];
      const indices = [];
      const edgePts = [];

      for (let i = 0; i <= steps; i++) {
        const teff = 2600 + (i / steps) * (7200 - 2600);
        const hz = kopparapuHzFluxes(teff);
        const [xIn, , z] = physicsToSpaceXYZ(hz[innerKey], 1.0, teff);
        const [xOut] = physicsToSpaceXYZ(hz[outerKey], 1.0, teff);

        // 4 corners per slice: 0=(in,bot), 1=(out,bot), 2=(out,top), 3=(in,top)
        positions.push(xIn, yBot, z, xOut, yBot, z, xOut, yTop, z, xIn, yTop, z);

        if (i < steps) {
          const a = i * 4;
          const b = (i + 1) * 4;
          // Four longitudinal faces (bottom, top, inner, outer)
          const quads = [
            [a + 0, a + 1, b + 1, b + 0],
            [a + 3, a + 2, b + 2, b + 3],
            [a + 0, a + 3, b + 3, b + 0],
            [a + 1, a + 2, b + 2, b + 1],
          ];
          for (const [q0, q1, q2, q3] of quads) {
            indices.push(q0, q1, q2, q0, q2, q3);
          }

          // Longitudinal wireframe edges
          for (let c = 0; c < 4; c++) {
            edgePts.push(
              new THREE.Vector3(positions[(a + c) * 3], positions[(a + c) * 3 + 1], positions[(a + c) * 3 + 2]),
              new THREE.Vector3(positions[(b + c) * 3], positions[(b + c) * 3 + 1], positions[(b + c) * 3 + 2])
            );
          }
        }
        // End caps & mid-ribs
        if (i === 0 || i === steps || i % 7 === 0) {
          const a = i * 4;
          const loop = [0, 1, 1, 2, 2, 3, 3, 0];
          for (let k = 0; k < loop.length; k += 2) {
            const c1 = a + loop[k];
            const c2 = a + loop[k + 1];
            edgePts.push(
              new THREE.Vector3(positions[c1 * 3], positions[c1 * 3 + 1], positions[c1 * 3 + 2]),
              new THREE.Vector3(positions[c2 * 3], positions[c2 * 3 + 1], positions[c2 * 3 + 2])
            );
          }
        }
      }

      const meshGeo = new THREE.BufferGeometry();
      meshGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      meshGeo.setIndex(indices);
      meshGeo.computeVertexNormals();

      const meshMat = new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.0,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      this.physicsMaterials.push({ mat: meshMat, baseOpacity: fillOpacity });
      this.physicsGuides.add(new THREE.Mesh(meshGeo, meshMat));

      const lineGeo = new THREE.BufferGeometry().setFromPoints(edgePts);
      const lineMat = new THREE.LineBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
      });
      this.physicsMaterials.push({ mat: lineMat, baseOpacity: edgeOpacity });
      this.physicsGuides.add(new THREE.LineSegments(lineGeo, lineMat));
    };

    // Optimistic HZ outer envelope (amber) & Conservative HZ inner core (emerald)
    buildHzVolume('hz_recent_venus', 'hz_early_mars', 0.45, 2.5, '#f59e0b', 0.045, 0.24);
    buildHzVolume('hz_runaway_gh', 'hz_max_gh', 0.5, 1.8, '#10b981', 0.095, 0.48);

    // Axis labels
    this.physicsLabels.push(
      { text: '← Higher Insolation (S⊕) · Cooler →', pos: new THREE.Vector3(0, -28.5, 29.5), kind: 'axis' },
      { text: 'Planet Radius (R⊕) ↑', pos: new THREE.Vector3(-39.5, 4, 28), kind: 'axis' },
      { text: 'Host Star Temp (2.5k–7.5k K)', pos: new THREE.Vector3(38.5, -27.5, 0), kind: 'axis' },
      { text: 'Kopparapu Habitable Zone', pos: new THREE.Vector3(11.5, 4.0, -2.0), kind: 'hz' },
      { text: '1000 S⊕', pos: new THREE.Vector3(-21, -27.5, 28), kind: 'tick' },
      { text: '1 S⊕ (Earth)', pos: new THREE.Vector3(10.3, -27.5, 28), kind: 'tick' },
      { text: '0.1 S⊕', pos: new THREE.Vector3(20.6, -27.5, 28), kind: 'tick' },
      { text: '1 R⊕', pos: new THREE.Vector3(-37.5, -11.7, 28), kind: 'tick' },
      { text: '10 R⊕', pos: new THREE.Vector3(-37.5, 14.3, 28), kind: 'tick' }
    );

    this.physicsGuides.visible = false;
    this.universeGroup.add(this.physicsGuides);
  }

  _initSystemGroup() {
    this.systemGroup = new THREE.Group();
    this.systemGroup.visible = false;
    this.scene.add(this.systemGroup);

    // Host Star mesh with boiling granulation shader
    this.starUniforms = {
      uTime: { value: 0 },
      uStarColor: { value: new THREE.Color('#fff2d6') },
    };
    const starGeo = new THREE.SphereGeometry(2.1, 48, 48);
    const starMat = new THREE.ShaderMaterial({
      uniforms: this.starUniforms,
      vertexShader: STAR_VERT,
      fragmentShader: STAR_FRAG,
    });
    this.starMesh = new THREE.Mesh(starGeo, starMat);
    this.systemGroup.add(this.starMesh);

    // Additive Fresnel Corona shell around the Host Star
    this.coronaUniforms = {
      uColor: { value: new THREE.Color('#ffcf86') },
      uIntensity: { value: 1.35 },
    };
    const coronaGeo = new THREE.SphereGeometry(3.2, 48, 48);
    const coronaMat = new THREE.ShaderMaterial({
      uniforms: this.coronaUniforms,
      vertexShader: CORONA_VERT,
      fragmentShader: CORONA_FRAG,
      transparent: true,
      blending: THREE.AdditiveBlending,
      side: THREE.BackSide,
      depthWrite: false,
    });
    this.coronaMesh = new THREE.Mesh(coronaGeo, coronaMat);
    this.systemGroup.add(this.coronaMesh);

    // Container for HZ rings + sibling orbits + planets (rebuilt per inspected system)
    this.orbitsContainer = new THREE.Group();
    this.systemGroup.add(this.orbitsContainer);
    this.systemLabels = [];
  }

  loadCatalog(planets) {
    this.planets = planets;
    const N = planets.length;

    const posGal = new Float32Array(N * 3);
    const posPhys = new Float32Array(N * 3);
    const colors = new Float32Array(N * 3);
    const sizes = new Float32Array(N);
    const alphas = new Float32Array(N);
    const rings = new Float32Array(N);

    for (let i = 0; i < N; i++) {
      const p = planets[i];
      const [gx, gy, gz] = equatorialToGalacticXYZ(p.ra, p.dec, p.d);
      posGal[i * 3] = gx;
      posGal[i * 3 + 1] = gy;
      posGal[i * 3 + 2] = gz;

      const insol = p.s ?? p.sr;
      const [px, py, pz] = physicsToSpaceXYZ(insol, p.r, p.te);
      posPhys[i * 3] = px;
      posPhys[i * 3 + 1] = py;
      posPhys[i * 3 + 2] = pz;

      colors[i * 3] = 0.4;
      colors[i * 3 + 1] = 0.55;
      colors[i * 3 + 2] = 0.78;
      sizes[i] = 2.0;
      alphas[i] = 0.65;
      rings[i] = 0.0;
    }

    this.galCoords = posGal;
    this.physCoords = posPhys;
    this.visibleMask = new Uint8Array(N).fill(1);
    this.currentProbs = new Float32Array(N);

    const geo = new THREE.BufferGeometry();
    // Standard position attr for frustum bounding sphere
    geo.setAttribute('position', new THREE.BufferAttribute(posGal, 3));
    geo.setAttribute('aPosGalactic', new THREE.BufferAttribute(posGal, 3));
    geo.setAttribute('aPosPhysics', new THREE.BufferAttribute(posPhys, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geo.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));
    geo.setAttribute('aRing', new THREE.BufferAttribute(rings, 1));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 90);

    this.universeUniforms = {
      uMorph: { value: 0.0 },
      uTime: { value: 0.0 },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
      uDimFactor: { value: 1.0 },
    };

    const mat = new THREE.ShaderMaterial({
      uniforms: this.universeUniforms,
      vertexShader: UNIVERSE_VERT,
      fragmentShader: UNIVERSE_FRAG,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    this.universePoints = new THREE.Points(geo, mat);
    this.universePoints.frustumCulled = false;
    this.universeGroup.add(this.universePoints);
  }

  _getProbFor(p, catalog, model) {
    if (catalog === 'ps_default') {
      if (model === 'hybrid_ensemble') return p.ph_d ?? p.pe_d ?? 0;
      if (model === 'baseline_mlp') return p.pm_d ?? 0;
      return p.pe_d ?? 0;
    } else {
      if (model === 'hybrid_ensemble') return p.ph_c ?? p.pe_c ?? 0;
      if (model === 'baseline_mlp') return p.pm_c ?? 0;
      return p.pe_c ?? 0;
    }
  }

  /**
   * Re-color, re-size, and filter all 6,476 points live without rebuilding geometry.
   * Returns live screening statistics for the KPI HUD.
   */
  updateVisuals({ catalog = 'ps_default', model = 'deep_ensemble', filter = 'all', selectedIdx = -1 }) {
    if (!this.universePoints) return null;
    this.selectedIdx = selectedIdx;

    const N = this.planets.length;
    const labeledIndices = [];
    for (let i = 0; i < N; i++) {
      const prob = this._getProbFor(this.planets[i], catalog, model);
      this.currentProbs[i] = prob;
      if (this.planets[i].st !== 3) {
        labeledIndices.push(i);
      }
    }

    // Compute exact Top 2% queue among the 5,565 labeled planets (k = ceil(0.02 * 5565) = 112)
    labeledIndices.sort((a, b) => this.currentProbs[b] - this.currentProbs[a]);
    const kTop2 = Math.max(1, Math.ceil(0.02 * labeledIndices.length));
    const top2Set = new Set(labeledIndices.slice(0, kTop2));
    this.top2Set = top2Set;

    let hitsInTop2 = 0;
    let totalHab = 0;
    let recentFlagged = 0;
    for (let i = 0; i < N; i++) {
      const st = this.planets[i].st;
      if (st === 1 || st === 2) {
        totalHab++;
        if (top2Set.has(i)) hitsInTop2++;
      } else if (st === 3 && this.currentProbs[i] >= 0.5) {
        recentFlagged++;
      }
    }

    const colAttr = this.universePoints.geometry.getAttribute('aColor');
    const sizeAttr = this.universePoints.geometry.getAttribute('aSize');
    const alphaAttr = this.universePoints.geometry.getAttribute('aAlpha');
    const ringAttr = this.universePoints.geometry.getAttribute('aRing');

    const tmpCol = new THREE.Color();

    for (let i = 0; i < N; i++) {
      const p = this.planets[i];
      const st = p.st;
      const prob = this.currentProbs[i];
      const inTop2 = top2Set.has(i);
      const isHab = st === 1 || st === 2;
      const isRecentHigh = st === 3 && prob >= 0.5;

      let size = 1.9;
      let alpha = 0.55;
      let ring = 0.0;
      let pickable = 1;

      if (filter === 'all') {
        if (st === 1) {
          tmpCol.copy(inTop2 ? COLOR_CONSERVATIVE : COLOR_MISSED);
          size = inTop2 ? 5.6 : 5.2;
          alpha = 0.98;
          ring = inTop2 ? 0.0 : 1.0;
        } else if (st === 2) {
          tmpCol.copy(inTop2 ? COLOR_OPTIMISTIC : COLOR_MISSED);
          size = inTop2 ? 5.2 : 4.8;
          alpha = 0.96;
          ring = inTop2 ? 0.0 : 1.0;
        } else if (isRecentHigh) {
          tmpCol.copy(COLOR_CANDIDATE);
          size = 5.4;
          alpha = 0.98;
          ring = 1.0;
        } else if (st === 3) {
          tmpCol.set('#466789');
          size = 1.85;
          alpha = 0.42;
        } else {
          // Subtle probability-driven luminance on background planets
          const boost = Math.min(1.0, prob * 2.5);
          tmpCol.copy(COLOR_NONHAB_DIM).lerp(COLOR_FP_QUEUE, boost * 0.75);
          size = 1.55 + boost * 2.2;
          alpha = 0.32 + boost * 0.45;
        }
      } else if (filter === 'top2') {
        if (isHab && inTop2) {
          tmpCol.copy(st === 1 ? COLOR_CONSERVATIVE : COLOR_OPTIMISTIC);
          size = 6.2;
          alpha = 1.0;
          ring = 0.0;
        } else if (isHab && !inTop2) {
          // Missed habitable world! Show prominently in coral with pulsing ring
          tmpCol.copy(COLOR_MISSED);
          size = 6.4;
          alpha = 0.98;
          ring = 1.0;
        } else if (!isHab && inTop2) {
          // False positive inside Top 2% screening queue
          tmpCol.copy(COLOR_FP_QUEUE);
          size = 4.0;
          alpha = 0.88;
        } else if (isRecentHigh) {
          tmpCol.copy(COLOR_CANDIDATE);
          size = 5.0;
          alpha = 0.85;
          ring = 1.0;
        } else {
          tmpCol.copy(COLOR_NONHAB_DIM);
          size = 1.1;
          alpha = 0.055;
          pickable = 0;
        }
      } else if (filter === 'habitable') {
        if (isHab) {
          tmpCol.copy(st === 1 ? COLOR_CONSERVATIVE : COLOR_OPTIMISTIC);
          size = 6.4;
          alpha = 1.0;
          ring = !inTop2 ? 1.0 : 0.0;
        } else {
          tmpCol.copy(COLOR_NONHAB_DIM);
          size = 1.05;
          alpha = 0.045;
          pickable = 0;
        }
      } else if (filter === 'recent') {
        if (st === 3) {
          if (prob >= 0.5) {
            tmpCol.copy(COLOR_CANDIDATE);
            size = 6.6;
            alpha = 1.0;
            ring = 1.0;
          } else {
            tmpCol.copy(COLOR_NONHAB_MID);
            size = 2.1;
            alpha = 0.48;
          }
        } else {
          tmpCol.copy(COLOR_NONHAB_DIM);
          size = 1.0;
          alpha = 0.035;
          pickable = 0;
        }
      }

      if (i === selectedIdx) {
        size = Math.max(size, 7.6);
        alpha = 1.0;
        ring = 1.0;
        pickable = 1;
      }

      colAttr.setXYZ(i, tmpCol.r, tmpCol.g, tmpCol.b);
      sizeAttr.setX(i, size);
      alphaAttr.setX(i, alpha);
      ringAttr.setX(i, ring);
      this.visibleMask[i] = pickable;
    }

    colAttr.needsUpdate = true;
    sizeAttr.needsUpdate = true;
    alphaAttr.needsUpdate = true;
    ringAttr.needsUpdate = true;

    return {
      kTop2,
      hitsInTop2,
      missedInTop2: totalHab - hitsInTop2,
      totalHab,
      recentFlagged,
    };
  }

  setMode(newMode) {
    this.mode = newMode;
    if (newMode === 'galactic') {
      this.universeGroup.visible = true;
      this.systemGroup.visible = false;
      this.morphTarget = 0.0;
      this.controls.minDistance = 6;
      this.controls.maxDistance = 170;
      this._flyCamera(new THREE.Vector3(32, 24, 52), new THREE.Vector3(0, 0, 0), 950);
    } else if (newMode === 'physics') {
      this.universeGroup.visible = true;
      this.systemGroup.visible = false;
      this.morphTarget = 1.0;
      this.controls.minDistance = 10;
      this.controls.maxDistance = 175;
      this._flyCamera(new THREE.Vector3(14, 18, 86), new THREE.Vector3(0, -2, 0), 950);
    } else if (newMode === 'system' || newMode === 'lab') {
      this.universeGroup.visible = false;
      this.systemGroup.visible = true;
      this.controls.minDistance = 2.4;
      this.controls.maxDistance = 95;
    }
  }

  /**
   * Build the live 3D procedural star system for an inspected catalog planet (with all its sibling planets!).
   */
  inspectPlanetSystem(planet, allPlanets, prob, view = 'orbit') {
    this.labPlanetParams = null;
    this.systemCameraView = view;
    this.setMode('system');

    const siblings = allPlanets
      .filter((p) => p.h === planet.h)
      .sort((a, b) => (a.a ?? a.op ?? 999) - (b.a ?? b.op ?? 999));

    const focusIdx = Math.max(
      0,
      siblings.findIndex((p) => p.n === planet.n)
    );

    const teff = planet.te ?? 5772;
    const stRad = planet.srad ?? 1.0;
    const stMass = planet.sm ?? 1.0;
    this._buildProceduralSystem({
      hostName: planet.h,
      teff,
      stRad,
      stMass,
      bodies: siblings.map((s) => ({
        name: s.n,
        rade: s.r ?? 1.2,
        eqt: s.t ?? s.tr ?? 280,
        a: s.a ?? 0.5,
        ecc: s.e ?? 0.0,
        orbper: s.op ?? 365,
        prob: s.n === planet.n ? prob : s.pe_c ?? 0.05,
        isFocused: s.n === planet.n,
      })),
      focusIdx,
    });

    this.setSystemCameraView(view, true);
  }

  /**
   * Render / live-update the procedural 3D planet & star for Planet Lab (ONNX interactive mode).
   */
  updateLabPreview(params, inferenceResult, firstEnter = false) {
    const teff = params.st_teff ?? 5772;
    const stRad = params.st_rad ?? 1.0;
    const stMass = params.st_mass ?? 1.0;
    const derived = inferenceResult?.derived || {};
    const rade = derived.rade_rec || params.pl_rade || 1.0;
    const eqt = derived.eqt_rec || params.pl_eqt || 255;
    const a = derived.a_rec || params.pl_orbsmax || 1.0;
    const ecc = Number.isFinite(params.pl_orbeccen) ? params.pl_orbeccen : 0.02;
    const orbper = params.pl_orbper || 365.25;
    const prob = inferenceResult?.deep?.prob ?? 0.5;

    if (firstEnter || this.mode !== 'lab' || !this.systemPlanets.length) {
      this.setMode('lab');
      this.systemCameraView = 'closeup';
      this._buildProceduralSystem({
        hostName: params.label || 'Simulated Host',
        teff,
        stRad,
        stMass,
        bodies: [
          {
            name: params.label || 'Simulated World',
            rade,
            eqt,
            a,
            ecc,
            orbper,
            prob,
            isFocused: true,
          },
        ],
        focusIdx: 0,
      });
      this.setSystemCameraView('closeup', true);
      return;
    }

    // Fast in-place 60fps shader & HZ update while dragging sliders!
    const [sr, sg, sb] = blackbodyRGB(teff);
    this.starUniforms.uStarColor.value.setRGB(sr, sg, sb);
    this.coronaUniforms.uColor.value.setRGB(sr, sg, sb);

    const focused = this.systemPlanets[0];
    if (focused) {
      const oldPos = focused.mesh.position.clone();
      focused.uniforms.uRadiusRe.value = rade;
      focused.uniforms.uTempK.value = eqt;
      focused.uniforms.uHabProb.value = prob;
      focused.uniforms.uStarColor.value.setRGB(sr, sg, sb);

      // Update visual radius smoothly
      const visR = this._planetVisualRadius(rade, true);
      focused.mesh.scale.setScalar(visR / focused.baseVisRadius);

      // Rebuild HZ rings & orbit smoothly if orbital distance changed noticeably
      const hz = kopparapuHzAu(teff, stRad, stMass);
      const scaleInfo = this._computeOrbitScale([a], hz);
      focused.orbitSemiMajor = scaleInfo.mapAu(a);
      focused.ecc = Math.min(Math.max(ecc, 0), 0.75);
      this._updateSingleOrbitGeometry(focused, hz, scaleInfo);
      this._stepSystemOrbits(0);

      // Keep camera locked cleanly on the planet if orbital distance shifted in Close-Up view
      if (this.systemCameraView === 'closeup') {
        const delta = focused.mesh.position.clone().sub(oldPos);
        if (delta.lengthSq() > 1e-6) {
          this.camera.position.add(delta);
          this.controls.target.add(delta);
          if (this.camAnim) {
            this.camAnim.startPos.add(delta);
            this.camAnim.endPos.add(delta);
            this.camAnim.startLook.add(delta);
            this.camAnim.endLook.add(delta);
          }
        }
      }
    }
  }

  _planetVisualRadius(rade, isFocused) {
    const r = Number.isFinite(rade) && rade > 0 ? rade : 1.0;
    // Perceptual log scale so 1 R_earth is crisp and 14 R_earth isn't absurdly oversized
    const scaled = 0.85 + 0.55 * Math.log2(1.0 + r * 1.4);
    return isFocused ? Math.min(Math.max(scaled, 0.78), 2.35) : Math.min(Math.max(scaled * 0.55, 0.32), 1.1);
  }

  _computeOrbitScale(auList, hz) {
    const vals = [...auList.filter((v) => Number.isFinite(v) && v > 0), hz.optInnerAu, hz.optOuterAu].filter(
      (v) => Number.isFinite(v) && v > 0
    );
    const minAu = Math.max(Math.min(...vals, 0.01), 0.003);
    const maxAu = Math.max(...vals, 0.05);
    const logMin = Math.log10(minAu * 0.6);
    const logMax = Math.log10(maxAu * 1.35);
    const span = Math.max(logMax - logMin, 0.6);

    const mapAu = (au) => {
      const safe = Math.max(au || 0.1, 0.002);
      const t = (Math.log10(safe) - logMin) / span;
      return 6.2 + Math.min(Math.max(t, 0.0), 1.25) * 20.0;
    };
    return { mapAu };
  }

  _clearOrbitsContainer() {
    while (this.orbitsContainer.children.length > 0) {
      const obj = this.orbitsContainer.children[0];
      this.orbitsContainer.remove(obj);
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    }
    this.systemPlanets = [];
    this.systemLabels = [];
    this.hzGroup = null;
  }

  _buildHzRingsGroup(hz, scaleInfo) {
    const grp = new THREE.Group();
    const rOptIn = scaleInfo.mapAu(hz.optInnerAu);
    const rConIn = scaleInfo.mapAu(hz.conInnerAu);
    const rConOut = scaleInfo.mapAu(hz.conOuterAu);
    const rOptOut = scaleInfo.mapAu(hz.optOuterAu);

    const makeRing = (rIn, rOut, color, opacity) => {
      if (rOut <= rIn + 0.05) return;
      const geo = new THREE.RingGeometry(rIn, rOut, 128);
      geo.rotateX(-Math.PI / 2);
      const mat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      grp.add(new THREE.Mesh(geo, mat));
    };

    const makeCircle = (r, color, opacity) => {
      const pts = [];
      for (let i = 0; i <= 128; i++) {
        const a = (i / 128) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
      grp.add(new THREE.Line(geo, mat));
    };

    // Optimistic outer amber wings + Conservative emerald core
    makeRing(rOptIn, rOptOut, '#f59e0b', 0.085);
    makeRing(rConIn, rConOut, '#10b981', 0.175);
    makeCircle(rConIn, '#10b981', 0.45);
    makeCircle(rConOut, '#10b981', 0.45);
    makeCircle(rOptIn, '#f59e0b', 0.25);
    makeCircle(rOptOut, '#f59e0b', 0.25);
    return grp;
  }

  _updateSingleOrbitGeometry(bodyEntry, hz, scaleInfo) {
    if (this.hzGroup) {
      this.orbitsContainer.remove(this.hzGroup);
      this.hzGroup.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) o.material.dispose();
      });
    }
    this.hzGroup = this._buildHzRingsGroup(hz, scaleInfo);
    this.hzGroup.visible = this.systemCameraView !== 'closeup';
    this.orbitsContainer.add(this.hzGroup);

    if (bodyEntry.orbitLine) {
      const pts = this._ellipsePoints(bodyEntry.orbitSemiMajor, bodyEntry.ecc);
      bodyEntry.orbitLine.geometry.dispose();
      bodyEntry.orbitLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
      bodyEntry.orbitLine.visible = this.systemCameraView !== 'closeup';
    }
  }

  _ellipsePoints(aVis, ecc) {
    const e = Math.min(Math.max(ecc || 0, 0), 0.72);
    const bVis = aVis * Math.sqrt(1 - e * e);
    const c = aVis * e;
    const pts = [];
    for (let i = 0; i <= 128; i++) {
      const E = (i / 128) * Math.PI * 2;
      pts.push(new THREE.Vector3(aVis * Math.cos(E) - c, 0, bVis * Math.sin(E)));
    }
    return pts;
  }

  _buildProceduralSystem({ hostName, teff, stRad, stMass, bodies, focusIdx }) {
    this._clearOrbitsContainer();

    const [sr, sg, sb] = blackbodyRGB(teff);
    this.starUniforms.uStarColor.value.setRGB(sr, sg, sb);
    this.coronaUniforms.uColor.value.setRGB(sr, sg, sb);

    // Subtle host star scale variation (M-dwarf smaller, F-star larger)
    const starScale = Math.min(Math.max(0.65 + 0.35 * Math.pow(Math.max(stRad || 1, 0.1), 0.35), 0.62), 1.45);
    this.starMesh.scale.setScalar(starScale);
    this.coronaMesh.scale.setScalar(starScale);

    const hz = kopparapuHzAu(teff, stRad, stMass);
    const scaleInfo = this._computeOrbitScale(
      bodies.map((b) => b.a),
      hz
    );

    this.hzGroup = this._buildHzRingsGroup(hz, scaleInfo);
    this.orbitsContainer.add(this.hzGroup);

    this.focusedOrbitIdx = focusIdx;
    this.systemLabels.push({
      text: `${hostName} (${Math.round(teff)} K)`,
      getPos: () => new THREE.Vector3(0, 2.5 * starScale + 0.9, 0),
      kind: 'star',
    });

    bodies.forEach((body, idx) => {
      const aVis = scaleInfo.mapAu(body.a);
      const ecc = Math.min(Math.max(body.ecc || 0, 0), 0.72);
      const orbitPts = this._ellipsePoints(aVis, ecc);
      const orbitGeo = new THREE.BufferGeometry().setFromPoints(orbitPts);
      const orbitMat = new THREE.LineBasicMaterial({
        color: body.isFocused ? '#38bdf8' : '#4a6282',
        transparent: true,
        opacity: body.isFocused ? 0.75 : 0.32,
        depthWrite: false,
      });
      const orbitLine = new THREE.Line(orbitGeo, orbitMat);
      this.orbitsContainer.add(orbitLine);

      const visR = this._planetVisualRadius(body.rade, body.isFocused);
      const pGeo = new THREE.SphereGeometry(visR, body.isFocused ? 64 : 32, body.isFocused ? 64 : 32);
      const uniforms = {
        uTime: { value: 0 },
        uLightDir: { value: new THREE.Vector3(-1, 0, 0) },
        uStarColor: { value: new THREE.Color(sr, sg, sb) },
        uRadiusRe: { value: body.rade },
        uTempK: { value: body.eqt },
        uHabProb: { value: body.prob },
        uSeed: { value: hashSeed(body.name) },
      };
      const pMat = new THREE.ShaderMaterial({
        uniforms,
        vertexShader: PLANET_VERT,
        fragmentShader: PLANET_FRAG,
      });
      const mesh = new THREE.Mesh(pGeo, pMat);
      this.orbitsContainer.add(mesh);

      // Initial orbital phase spaced nicely
      const startAngle = body.isFocused ? 0.55 : ((idx * 2.1 + 1.4) % (Math.PI * 2));
      const speed = body.isFocused ? 0.14 : Math.min(0.45, Math.max(0.05, 0.22 / Math.sqrt(Math.max(body.a, 0.02))));

      const entry = {
        name: body.name,
        mesh,
        uniforms,
        orbitLine,
        orbitSemiMajor: aVis,
        ecc,
        angle: startAngle,
        speed,
        baseVisRadius: visR,
        isFocused: body.isFocused,
      };
      this.systemPlanets.push(entry);

      this.systemLabels.push({
        text: body.name,
        getPos: () => new THREE.Vector3(mesh.position.x, mesh.position.y + visR + 0.75, mesh.position.z),
        kind: body.isFocused ? 'focused' : 'sibling',
      });
    });

    this._stepSystemOrbits(0);
  }

  setSystemCameraView(view, immediate = false) {
    this.systemCameraView = view;
    const focused = this.systemPlanets[this.focusedOrbitIdx] || this.systemPlanets[0];
    const isCloseup = view === 'closeup';

    // Hide flat HZ disk & orbit lines in Close-Up so nothing slices across the hero planet sphere
    if (this.hzGroup) this.hzGroup.visible = !isCloseup;
    for (const body of this.systemPlanets) {
      if (body.orbitLine) body.orbitLine.visible = !isCloseup;
    }

    if (isCloseup && focused) {
      const p = focused.mesh.position.clone();
      const liveR = focused.baseVisRadius * focused.mesh.scale.x;
      // Place camera slightly offset toward the lit hemisphere with host star visible in distance
      const toStar = p.clone().negate().normalize();
      const side = new THREE.Vector3(-toStar.z, 0.22, toStar.x).normalize();
      const dist = liveR * 3.85 + 1.8;
      const camPos = p
        .clone()
        .add(side.clone().multiplyScalar(dist * 0.88))
        .add(toStar.clone().multiplyScalar(dist * 0.42))
        .add(new THREE.Vector3(0, dist * 0.22, 0));

      // Offset look target slightly to camera-right so planet sits centered in open left area beside the right drawer
      const viewDir = p.clone().sub(camPos).normalize();
      const camRight = new THREE.Vector3().crossVectors(viewDir, new THREE.Vector3(0, 1, 0)).normalize();
      const shiftedLook = p.clone().add(camRight.multiplyScalar(dist * 0.20));

      this._flyCamera(camPos, shiftedLook, immediate ? 450 : 750);
    } else {
      const maxA = Math.max(...this.systemPlanets.map((s) => s.orbitSemiMajor), 16);
      const camPos = new THREE.Vector3(maxA * 0.95, maxA * 0.92, maxA * 1.25);
      this._flyCamera(camPos, new THREE.Vector3(0, 0, 0), immediate ? 450 : 750);
    }
  }

  _stepSystemOrbits(dt) {
    const freezeOrbit = this.systemCameraView === 'closeup';
    for (const body of this.systemPlanets) {
      if (!freezeOrbit) {
        body.angle += dt * body.speed;
      }
      const a = body.orbitSemiMajor;
      const e = body.ecc;
      const b = a * Math.sqrt(1 - e * e);
      const c = a * e;
      const x = a * Math.cos(body.angle) - c;
      const z = b * Math.sin(body.angle);
      body.mesh.position.set(x, 0, z);
      body.mesh.rotation.y += dt * 0.16;

      // Exact unit light direction from planet -> host star at (0,0,0)
      body.uniforms.uLightDir.value.set(-x, 0, -z).normalize();
      body.uniforms.uTime.value += dt;
    }
  }

  _flyCamera(targetPos, targetLook, durationMs = 800) {
    this.camAnim = {
      startPos: this.camera.position.clone(),
      endPos: targetPos.clone(),
      startLook: this.controls.target.clone(),
      endLook: targetLook.clone(),
      startTime: performance.now(),
      duration: durationMs,
    };
  }

  _bindEvents() {
    window.addEventListener('resize', () => this.resize());

    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      this.pointerPx.x = e.clientX - rect.left;
      this.pointerPx.y = e.clientY - rect.top;
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.isPointerOverCanvas = true;
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.isPointerOverCanvas = false;
      if (this.hoveredIdx !== -1) {
        this.hoveredIdx = -1;
        this.callbacks.onHover?.(-1, 0, 0);
      }
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      this.pointerDownPos.x = e.clientX;
      this.pointerDownPos.y = e.clientY;
      // Cancel auto-fly if user grabs camera
      this.camAnim = null;
    });

    this.canvas.addEventListener('pointerup', (e) => {
      const dx = e.clientX - this.pointerDownPos.x;
      const dy = e.clientY - this.pointerDownPos.y;
      if (dx * dx + dy * dy > 36) return; // Drag, not click
      if (this.mode === 'galactic' || this.mode === 'physics') {
        const idx = this._pickUniversePlanet();
        if (idx !== -1) {
          this.callbacks.onSelect?.(idx);
        }
      }
    });
  }

  resize() {
    const w = this.canvas.clientWidth || window.innerWidth;
    const h = this.canvas.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    if (this.universeUniforms) {
      this.universeUniforms.uPixelRatio.value = dpr;
    }
  }

  /**
   * Accurate screen-space nearest-planet picking across 6,476 GPU-morphed points.
   */
  _pickUniversePlanet() {
    if (!this.planets.length || !this.isPointerOverCanvas) return -1;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    const mx = this.pointerPx.x;
    const my = this.pointerPx.y;

    const t = this.morphCurrent;
    const ease = t * t * (3.0 - 2.0 * t);
    const mid = Math.sin(ease * Math.PI);
    const angle = mid * 0.22;
    const ca = Math.cos(angle);
    const sa = Math.sin(angle);

    const v = new THREE.Vector3();
    let bestIdx = -1;
    let bestScore = 16.0; // max 16px hit radius

    for (let i = 0; i < this.planets.length; i++) {
      if (!this.visibleMask[i]) continue;
      const gx = this.galCoords[i * 3];
      const gy = this.galCoords[i * 3 + 1];
      const gz = this.galCoords[i * 3 + 2];
      const px = this.physCoords[i * 3];
      const py = this.physCoords[i * 3 + 1];
      const pz = this.physCoords[i * 3 + 2];

      let x = gx + (px - gx) * ease;
      const y = gy + (py - gy) * ease;
      let z = gz + (pz - gz) * ease;
      if (angle > 1e-4) {
        const rx = ca * x - sa * z;
        const rz = sa * x + ca * z;
        x = rx;
        z = rz;
      }

      v.set(x, y, z).project(this.camera);
      if (v.z < -1 || v.z > 1) continue;

      const sx = (v.x * 0.5 + 0.5) * w;
      const sy = (-v.y * 0.5 + 0.5) * h;
      const dist = Math.hypot(sx - mx, sy - my);
      // Slight priority bonus for habitable / high-probability worlds so they're effortless to click
      const st = this.planets[i].st;
      const priority = st === 1 || st === 2 || (st === 3 && this.currentProbs[i] >= 0.5) ? 0.65 : 1.0;
      const score = dist * priority;
      if (dist < 16.0 && score < bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  _updateFloatingLabels() {
    if (!this.labelsLayer) return;
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    const items = [];

    if (this.mode === 'galactic' || this.mode === 'physics') {
      const galOp = Math.max(0, 1.0 - this.morphCurrent * 2.2);
      const physOp = Math.max(0, (this.morphCurrent - 0.55) * 2.22);

      if (galOp > 0.04) {
        for (const l of this.galacticLabels) {
          items.push({ text: l.text, pos: l.pos, kind: l.kind, opacity: galOp });
        }
      }
      if (physOp > 0.04) {
        for (const l of this.physicsLabels) {
          items.push({ text: l.text, pos: l.pos, kind: l.kind, opacity: physOp });
        }
      }
    } else if (this.mode === 'system') {
      for (const l of this.systemLabels) {
        items.push({ text: l.text, pos: l.getPos(), kind: l.kind, opacity: 0.92 });
      }
    }

    // Reuse DOM nodes cleanly
    while (this.labelsLayer.children.length > items.length) {
      this.labelsLayer.lastChild.remove();
    }
    while (this.labelsLayer.children.length < items.length) {
      const el = document.createElement('div');
      el.className = 'scene-label';
      this.labelsLayer.appendChild(el);
    }

    const v = new THREE.Vector3();
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      const el = this.labelsLayer.children[i];
      v.copy(item.pos).project(this.camera);
      if (v.z < -1 || v.z > 1) {
        el.style.opacity = '0';
        continue;
      }
      const sx = (v.x * 0.5 + 0.5) * w;
      const sy = (-v.y * 0.5 + 0.5) * h;
      if (sx < -60 || sx > w + 60 || sy < -30 || sy > h + 30) {
        el.style.opacity = '0';
        continue;
      }
      el.textContent = item.text;
      el.dataset.kind = item.kind;
      el.style.opacity = String(item.opacity);
      el.style.transform = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0) translate(-50%, -50%)`;
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const elapsed = this.clock.elapsedTime;

    // Smooth camera fly animation
    if (this.camAnim) {
      const p = Math.min((performance.now() - this.camAnim.startTime) / this.camAnim.duration, 1.0);
      const ease = 1.0 - Math.pow(1.0 - p, 3);
      this.camera.position.lerpVectors(this.camAnim.startPos, this.camAnim.endPos, ease);
      this.controls.target.lerpVectors(this.camAnim.startLook, this.camAnim.endLook, ease);
      if (p >= 1.0) this.camAnim = null;
    }

    this.controls.update();

    if (this.universeGroup.visible && this.universeUniforms) {
      this.universeUniforms.uTime.value = elapsed;
      if (Math.abs(this.morphTarget - this.morphCurrent) > 0.0005) {
        this.morphCurrent += (this.morphTarget - this.morphCurrent) * Math.min(1, dt * 4.2);
      } else {
        this.morphCurrent = this.morphTarget;
      }
      this.universeUniforms.uMorph.value = this.morphCurrent;

      // Cross-fade Galactic Guides <-> Physics Space Guides
      const galOp = Math.max(0, 1.0 - this.morphCurrent * 2.0);
      this.galacticGuides.visible = galOp > 0.01;
      for (const g of this.galacticMaterials) g.mat.opacity = g.baseOpacity * galOp;

      const physOp = Math.max(0, (this.morphCurrent - 0.35) / 0.65);
      this.physicsGuides.visible = physOp > 0.01;
      for (const g of this.physicsMaterials) g.mat.opacity = g.baseOpacity * physOp;

      // Subtle hover picking throttled cleanly
      if (this.isPointerOverCanvas) {
        const hIdx = this._pickUniversePlanet();
        if (hIdx !== this.hoveredIdx) {
          this.hoveredIdx = hIdx;
          this.canvas.style.cursor = hIdx !== -1 ? 'pointer' : 'grab';
          this.callbacks.onHover?.(hIdx, this.pointerPx.x, this.pointerPx.y);
        } else if (hIdx !== -1) {
          this.callbacks.onHoverMove?.(this.pointerPx.x, this.pointerPx.y);
        }
      }
    }

    if (this.systemGroup.visible) {
      this.starUniforms.uTime.value = elapsed;
      this._stepSystemOrbits(dt);
    }

    this.ambientStars.rotation.y = elapsed * 0.004;
    this._updateFloatingLabels();
    this.renderer.render(this.scene, this.camera);
  }
}
