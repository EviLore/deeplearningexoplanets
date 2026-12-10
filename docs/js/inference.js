/**
 * Client-side PyTorch -> ONNX Deep Ensemble & Baseline MLP inference via onnxruntime-web (WASM).
 * Zero backend required — executes the exact trained PLR-TabResNet + FT-Transformer weights in-browser.
 */

import { extractPhysicsFull, extractRawLegacy } from './physics.js';

const ORT_VERSION = '1.21.0';
const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

export class OnnxInferenceEngine {
  constructor() {
    this.ready = false;
    this.loading = false;
    this.error = null;
    this.meta = null;
    this.deepSession = null;
    this.mlpSession = null;
    this._ort = null;
    this._initPromise = null;
  }

  async init(onStatus) {
    if (this.ready) return;
    if (this._initPromise) return this._initPromise;

    this.loading = true;
    this._initPromise = (async () => {
      try {
        onStatus?.('loading', 'Loading ONNX runtime & model weights…');

        // Load onnxruntime-web global script (works on GitHub Pages with single-threaded WASM)
        const ort = await this._loadOrtScript();
        this._ort = ort;
        ort.env.wasm.wasmPaths = ORT_CDN_BASE;
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;

        const [metaRes, deepSession, mlpSession] = await Promise.all([
          fetch('./models/model_meta.json').then((r) => {
            if (!r.ok) throw new Error(`Failed to fetch model_meta.json (${r.status})`);
            return r.json();
          }),
          ort.InferenceSession.create('./models/deep_ensemble.onnx', {
            executionProviders: ['wasm'],
          }),
          ort.InferenceSession.create('./models/baseline_mlp.onnx', {
            executionProviders: ['wasm'],
          }),
        ]);

        this.meta = metaRes;
        this.deepSession = deepSession;
        this.mlpSession = mlpSession;
        this.ready = true;
        this.loading = false;
        onStatus?.('ready', 'PyTorch ONNX Engine Ready (WASM)');
      } catch (err) {
        this.error = err;
        this.loading = false;
        console.error('ONNX init failed:', err);
        onStatus?.('error', `ONNX failed: ${err.message}`);
        throw err;
      }
    })();

    return this._initPromise;
  }

  _loadOrtScript() {
    if (window.ort) return Promise.resolve(window.ort);
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = `${ORT_CDN_BASE}ort.wasm.min.js`;
      script.async = true;
      script.onload = () => {
        if (window.ort) resolve(window.ort);
        else reject(new Error('window.ort not found after script load'));
      };
      script.onerror = () => reject(new Error('Failed to load onnxruntime-web from CDN'));
      document.head.appendChild(script);
    });
  }

  /**
   * Run live inference on a single planet parameter dictionary.
   * Returns exact Deep Ensemble (PLR-TabResNet + FT-Transformer + ESI + uncertainty) & Standard MLP scores.
   */
  async predict(planetRow) {
    if (!this.ready) await this.init();
    const ort = this._ort;
    const t0 = performance.now();

    const full = extractPhysicsFull(planetRow, this.meta.feature_names_full);
    const legacy = extractRawLegacy(planetRow, this.meta.feature_names_legacy);

    const nFull = full.xRaw.length;
    const nLeg = legacy.xRaw.length;

    const deepFeeds = {
      x_raw: new ort.Tensor('float32', full.xRaw, [1, nFull]),
      x_missing: new ort.Tensor('float32', full.xMissing, [1, nFull]),
    };
    const mlpFeeds = {
      x_raw: new ort.Tensor('float32', legacy.xRaw, [1, nLeg]),
      x_missing: new ort.Tensor('float32', legacy.xMissing, [1, nLeg]),
    };

    const [deepOut, mlpOut] = await Promise.all([
      this.deepSession.run(deepFeeds),
      this.mlpSession.run(mlpFeeds),
    ]);

    const latencyMs = performance.now() - t0;

    return {
      deep: {
        prob: Number(deepOut.hab_prob_ensemble.data[0]),
        std: Number(deepOut.hab_prob_std.data[0]),
        resnet: Number(deepOut.hab_prob_resnet.data[0]),
        ftt: Number(deepOut.hab_prob_ftt.data[0]),
        esi: Number(deepOut.pred_esi.data[0]),
      },
      mlp: {
        prob: Number(mlpOut.hab_prob_mlp.data[0]),
      },
      derived: full.derived,
      latencyMs,
    };
  }
}
