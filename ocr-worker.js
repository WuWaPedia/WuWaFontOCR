/**
 * Web Worker running ONNX Runtime Web (WebGPU preferred, seamless WASM SIMD fallback)
 * with lazy per-font model loading, IndexedDB persistent cache, Top-2 dual-run safeguard,
 * document-level soft font voting, 180-degree orientation rescue, and optional DBNet detection.
 */

import {
  FONT_IDS,
  LATTICE_SCHEMA_VERSION,
  ROUTER_CLASSES,
  buildDefaultTokens,
  getFontDisplayName,
} from "./font-meta.js";
import {
  cropRGBA,
  dbnetPostProcess,
  decodeCtcGreedy,
  deshearRGBA,
  enhanceLowContrastRGBA,
  mergeLongLineCtc,
  preprocessDetRGBA,
  preprocessRecRGBA,
  preprocessRouterRGBA,
  quadToBBox,
  repackVerticalStackedRGBA,
  rotateRGBA90CW,
  rotateRGBA90CCW,
  rotateRGBA180,
  softmaxWithTemperature,
  sortQuadsReadingOrder,
} from "./geometry.js?v=4";
import { ModelCache } from "./model-cache.js";

// Thresholds matching src/route2_ocr.py (Route 2 v3) exactly
const DUAL_RUN_TOP1_THRESH = 0.85;
const DUAL_RUN_MARGIN_THRESH = 0.25;
const WIDE_ROUTER_ASPECT = 6.5;
const LONG_LINE_ASPECT = 14.0;
const LONG_LINE_WIN_ASPECT = 10.5;
const LONG_LINE_OVERLAP = 0.25;
const DESHEAR_TRIGGER_MEAN = 0.78;
const DESHEAR_MIN_GAIN = 0.08;
const DESHEAR_MIN_SCORE = 0.65;
const DESHEAR_CANDIDATES = [-0.70, -0.40, 0.40, 0.70];
const ROT180_TRIGGER_MEAN = 0.65;
const ROT180_MIN_GAIN = 0.12;
const ROT180_MIN_SCORE = 0.70;
const LINE_OK_WUWA_PROB = 0.75;
const LINE_OK_FONT_PROB = 0.70;
const LINE_OK_MEAN_PROB = 0.95;
const SINGLE_CHAR_OK_PROB = 0.92;
const SINGLE_CHAR_OK_WUWA = 0.85;

const STATUS_RANK = { OK: 0, CHECK: 1, FAIL: 2 };

const DEFAULT_ORT_MIRRORS = [
  "./vendor/ort/",
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/",
  "https://unpkg.com/onnxruntime-web@1.20.1/dist/",
];

let ort = null;
let activeEP = "wasm";
let webgpuSupported = false;
let cache = new ModelCache(["./models/"]);
let manifest = null;
let detFilename = null;
let detAvailable = false;

/** @type {Map<string, any>} */
const sessions = new Map();

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

function normalizeMirror(url) {
  const s = String(url || "").trim();
  if (!s) return "";
  return s.endsWith("/") ? s : `${s}/`;
}

/**
 * Dynamically load onnxruntime-web ESM from configurable multi-mirror list
 * (local `./vendor/ort/` -> jsDelivr -> unpkg).
 */
async function ensureOrt(ortBaseUrls = DEFAULT_ORT_MIRRORS, preferWebGPU = false) {
  if (ort) return ort;

  const mirrors = (Array.isArray(ortBaseUrls) && ortBaseUrls.length ? ortBaseUrls : DEFAULT_ORT_MIRRORS)
    .map(normalizeMirror)
    .filter(Boolean);

  // For compact INT8 QLinearConv models (~0.9-1.5 MB), WASM SIMD starts 4-6x faster
  // than WebGPU (half the WASM binary size and zero Dawn/DX12 shader compilation).
  // WebGPU remains available on explicit opt-in (`?ep=webgpu`).
  let hasWebGPU = false;
  if (preferWebGPU) {
    try {
      if (typeof navigator !== "undefined" && navigator.gpu) {
        const adapter = await navigator.gpu.requestAdapter();
        hasWebGPU = Boolean(adapter);
      }
    } catch {
      hasWebGPU = false;
    }
  }
  webgpuSupported = hasWebGPU;

  const candidates = hasWebGPU
    ? ["ort.webgpu.min.mjs", "ort.all.min.mjs", "ort.min.mjs"]
    : ["ort.wasm.min.mjs", "ort.min.mjs"];

  const errors = [];
  for (const base of mirrors) {
    const resolvedBase = new URL(base, self.location.href).href;
    for (const file of candidates) {
      const modUrl = `${resolvedBase}${file}`;
      try {
        const mod = await import(modUrl);
        const api = mod?.default || mod;
        if (!api || typeof api.InferenceSession?.create !== "function") {
          throw new Error("Invalid ORT module exports");
        }
        // Configure WASM runtime safely for static hosts & HuijiWiki iframes without COOP/COEP
        if (api.env?.wasm) {
          api.env.wasm.wasmPaths = resolvedBase;
          api.env.wasm.simd = true;
          api.env.wasm.numThreads = self.crossOriginIsolated
            ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 1))
            : 1;
        }
        ort = api;
        activeEP = hasWebGPU ? "webgpu" : "wasm";
        return ort;
      } catch (err) {
        errors.push(`${modUrl}: ${err?.message || err}`);
      }
    }
  }
  throw new Error(`无法加载 onnxruntime-web（已尝试 ${errors.slice(0, 4).join(" | ")}）`);
}

/**
 * Create an ONNX InferenceSession with WebGPU preference and automatic WASM fallback.
 * Note: INT8 quantized QLinearConv models may reject WebGPU on some drivers — this
 * retries seamlessly on WASM SIMD and remembers the working backend.
 */
async function createSessionFromBuffer(buffer) {
  const api = await ensureOrt();
  const data = new Uint8Array(buffer);

  if (activeEP === "webgpu") {
    try {
      const sess = await api.InferenceSession.create(data, {
        executionProviders: ["webgpu", "wasm"],
        graphOptimizationLevel: "all",
      });
      return sess;
    } catch {
      activeEP = "wasm";
    }
  }
  return await api.InferenceSession.create(data, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "basic",
  });
}

function getRouterConfig() {
  const prep = manifest?.preprocessing?.router || {};
  const meta = manifest?.router || {};
  return {
    file: meta.file || meta.fp32_file || "font_cls.onnx",
    fp32File: meta.fp32_file || null,
    height: Number(prep.height ?? 48),
    width: Number(prep.width ?? 256),
    minHForWide: Number(prep.min_height_for_wide ?? 32),
    classes: Array.isArray(meta.classes) && meta.classes.length ? meta.classes : [...ROUTER_CLASSES],
    temperature: Number(meta.temperature ?? 1.0),
    sizeMb: meta.size_mb ?? null,
  };
}

function getRecConfig(fontId) {
  const prep = manifest?.preprocessing?.recognizer || {};
  const meta = manifest?.recognizers?.[fontId] || null;
  const vocabTokens = Array.isArray(meta?.vocab?.tokens)
    ? meta.vocab.tokens
    : buildDefaultTokens(fontId);

  return {
    existsInManifest: Boolean(meta),
    file: meta?.file || `rec_${fontId}.onnx`,
    fp32File: meta?.fp32_file || null,
    height: Number(prep.height ?? 48),
    minW: Number(prep.min_width ?? 64),
    maxW: Number(prep.max_width ?? 640),
    align: Number(prep.width_align ?? 4),
    stride: Number(meta?.stride ?? prep.stride ?? 4),
    temperature: Number(meta?.temperature ?? 1.0),
    tokens: vocabTokens,
    sizeMb: meta?.size_mb ?? null,
  };
}

async function loadSessionCached(key, filename, label) {
  if (sessions.has(key)) return sessions.get(key);
  const { buffer, fromCache, size } = await cache.getOrFetchModel(filename, (prog) => {
    post("progress", {
      stage: key,
      label,
      file: prog.file,
      loaded: prog.loaded,
      total: prog.total,
      fromCache: prog.fromCache,
      mirror: prog.mirror || null,
    });
  });
  const sess = await createSessionFromBuffer(buffer);
  sessions.set(key, sess);
  const summary = await cache.getCacheSummary();
  post("cache-updated", {
    summary,
    lastLoaded: { key, filename, fromCache, size, ep: activeEP },
  });
  return sess;
}

async function getRouterSession() {
  const cfg = getRouterConfig();
  return loadSessionCached("router", cfg.file, "字体路由器 (font_cls.onnx)");
}

async function getRecSession(fontId) {
  const cfg = getRecConfig(fontId);
  if (manifest?.recognizers && !cfg.existsInManifest) {
    throw new Error(`当前模型包尚未包含「${getFontDisplayName(fontId)}」(${cfg.file})`);
  }
  return loadSessionCached(
    `rec:${fontId}`,
    cfg.file,
    `${getFontDisplayName(fontId)} 识别模型 (${cfg.file})`
  );
}

async function getDetSession() {
  if (!detFilename) {
    throw new Error("未检测到可选文本框检测模型 det.onnx，请使用手动 4 点选框工具。");
  }
  return loadSessionCached("det", detFilename, `文本框检测模型 (${detFilename})`);
}

// ---------------------------------------------------------------------------
// Inference Pipelines
// ---------------------------------------------------------------------------

async function runRouterBatch(strips) {
  const sess = await getRouterSession();
  const cfg = getRouterConfig();
  const singleLen = 3 * cfg.height * cfg.width;
  const winAspect = cfg.width / Math.max(1, cfg.height);

  /** @type {Float32Array[]} */
  const tensors = [];
  /** @type {Array<{ fullIdx: number, cropIdxs: number[] }>} */
  const indexMap = [];

  for (let i = 0; i < strips.length; i++) {
    const s = strips[i];
    const fullIdx = tensors.length;
    tensors.push(
      preprocessRouterRGBA(s.rgba, s.width, s.height, {
        targetH: cfg.height,
        targetW: cfg.width,
        minHForWide: cfg.minHForWide,
      })
    );
    const cropIdxs = [];
    if (s.height > 0 && s.width / s.height > WIDE_ROUTER_ASPECT) {
      const cropW = Math.max(8, Math.round(s.height * winAspect));
      if (s.width > cropW * 1.15) {
        const xs = [0, Math.max(0, Math.floor((s.width - cropW) / 2)), Math.max(0, s.width - cropW)];
        for (const x0 of xs) {
          const sub = cropRGBA(s.rgba, s.width, s.height, x0, 0, cropW, s.height);
          cropIdxs.push(tensors.length);
          tensors.push(
            preprocessRouterRGBA(sub.rgba, sub.width, sub.height, {
              targetH: cfg.height,
              targetW: cfg.width,
              minHForWide: cfg.minHForWide,
            })
          );
        }
      }
    }
    indexMap.push({ fullIdx, cropIdxs });
  }

  const N = tensors.length;
  const batchData = new Float32Array(N * singleLen);
  for (let i = 0; i < N; i++) {
    batchData.set(tensors[i], i * singleLen);
  }

  const inputName = sess.inputNames[0];
  const outputName = sess.outputNames[0];
  const tensor = new ort.Tensor("float32", batchData, [N, 3, cfg.height, cfg.width]);
  const results = await sess.run({ [inputName]: tensor });
  const outTensor = results[outputName];
  const logits = outTensor.data;
  const C = cfg.classes.length;

  const viewProbs = new Array(N);
  for (let i = 0; i < N; i++) {
    const rowLogits = logits.subarray(i * C, (i + 1) * C);
    viewProbs[i] = softmaxWithTemperature(rowLogits, cfg.temperature);
  }

  const out = [];
  for (const { fullIdx, cropIdxs } of indexMap) {
    const fullP = viewProbs[fullIdx];
    const blended = new Float32Array(C);
    if (cropIdxs.length) {
      for (let c = 0; c < C; c++) {
        let sum = 0;
        for (const ci of cropIdxs) sum += viewProbs[ci][c];
        blended[c] = 0.20 * fullP[c] + 0.80 * (sum / cropIdxs.length);
      }
    } else {
      blended.set(fullP);
    }
    const dict = {};
    for (let c = 0; c < C; c++) {
      dict[cfg.classes[c]] = Number(blended[c]);
    }
    const pUi = dict.normal_ui || 0;
    const pOod = dict.pseudo_ood || 0;
    const wuwaProb = Math.max(0, Math.min(1, 1 - pUi - pOod));
    out.push({ routerProbs: dict, wuwaProb });
  }
  return out;
}

/**
 * Document-level soft font voting matching `src/route2_ocr.py:apply_neural_doc_font_voting`.
 */
function applyDocFontVoting(items) {
  const eligible = items.filter((it) => it.wuwaProb >= 0.35);
  if (eligible.length < 2) return;

  const weighted = Object.fromEntries(FONT_IDS.map((f) => [f, 0]));
  let totalW = 0;
  for (const it of eligible) {
    const w = Math.max(1e-3, it.wuwaProb * it.strip.width);
    const sum7 = FONT_IDS.reduce((acc, f) => acc + (it.routerProbs[f] || 0), 0) || 1;
    for (const f of FONT_IDS) {
      weighted[f] += w * ((it.routerProbs[f] || 0) / sum7);
    }
    totalW += w;
  }
  if (totalW <= 1e-6) return;

  const docDist = Object.fromEntries(FONT_IDS.map((f) => [f, weighted[f] / totalW]));
  const rankedDoc = FONT_IDS.map((f) => [f, docDist[f]]).sort((a, b) => b[1] - a[1]);
  if (rankedDoc[0][1] < 0.45 || rankedDoc[0][1] - rankedDoc[1][1] < 0.15) return;

  const docTopFont = rankedDoc[0][0];
  for (const it of eligible) {
    const ranked7 = FONT_IDS.map((f) => [f, it.routerProbs[f] || 0]).sort((a, b) => b[1] - a[1]);
    if (ranked7[0][1] >= 0.90) continue; // Never override high-confidence lines
    const sum7 = ranked7.reduce((acc, kv) => acc + kv[1], 0) || 1;
    const blended = { ...it.routerProbs };
    for (const f of FONT_IDS) {
      const normLocal = (it.routerProbs[f] || 0) / sum7;
      blended[f] = it.wuwaProb * (0.70 * normLocal + 0.30 * docDist[f]);
    }
    it.votedProbs = blended;
    it.docVoteFont = docTopFont;
  }
}

async function runRecOnce(fontId, rgba, w, h) {
  const sess = await getRecSession(fontId);
  const cfg = getRecConfig(fontId);
  const { tensor, width: wPad, height: recH, validW } = preprocessRecRGBA(rgba, w, h, {
    targetH: cfg.height,
    minW: cfg.minW,
    maxW: cfg.maxW,
    align: cfg.align,
  });

  const inputName = sess.inputNames[0];
  const outputName = sess.outputNames[0];
  const inTensor = new ort.Tensor("float32", tensor, [1, 3, recH, wPad]);
  const res = await sess.run({ [inputName]: inTensor });
  const outTensor = res[outputName];
  const [, T, V] = outTensor.dims;
  const validFrames = Math.max(1, Math.ceil(validW / Math.max(1, cfg.stride)));

  const ctc = decodeCtcGreedy(outTensor.data, T, V, cfg.tokens, {
    temperature: cfg.temperature,
    topK: 3,
    stride: cfg.stride,
    validFrames,
    validW,
    stripW: w,
    stripH: h,
    stripEdgeSpaces: true,
  });
  return { ctc, validW, stride: cfg.stride, temperature: cfg.temperature };
}

async function runRecSmart(fontId, rgba, w, h) {
  if (h > 0 && w / h > LONG_LINE_ASPECT) {
    const winW = Math.max(Math.round(h * LONG_LINE_WIN_ASPECT), 64);
    const step = Math.max(16, Math.round(winW * (1 - LONG_LINE_OVERLAP)));
    const windows = [];
    let x0 = 0;
    while (x0 < w) {
      let x1 = Math.min(w, x0 + winW);
      if (x1 - x0 < Math.min(w, winW * 0.6) && windows.length > 0) {
        x0 = Math.max(0, w - winW);
        x1 = w;
      }
      const sub = cropRGBA(rgba, w, h, x0, 0, x1 - x0, h);
      const res = await runRecOnce(fontId, sub.rgba, sub.width, sub.height);
      windows.push({ x0, x1, ctc: res.ctc });
      if (x1 >= w) break;
      x0 += step;
    }
    const merged = mergeLongLineCtc(windows, w, h);
    return { ctc: merged, validW: w, stride: 4, temperature: merged.temperature, longLine: true };
  }
  const single = await runRecOnce(fontId, rgba, w, h);
  single.longLine = false;
  return single;
}

async function runRecWithRot180(fontId, rgba, w, h, allowRot180 = true) {
  let best = await runRecSmart(fontId, rgba, w, h);
  best.rotated180 = false;
  best.deshearDeg = 0;

  // Route 2.5 extreme-shear deshear TTA for low-confidence oblique PV strips
  const aspect = h > 0 ? w / h : 1;
  if (best.ctc.mean_char_prob < DESHEAR_TRIGGER_MEAN && aspect <= 16.0) {
    let bestSh = null;
    for (const sh of DESHEAR_CANDIDATES) {
      const ds = deshearRGBA(rgba, w, h, sh);
      const cand = await runRecSmart(fontId, ds.rgba, ds.width, ds.height);
      const gain = cand.ctc.mean_char_prob - best.ctc.mean_char_prob;
      if (
        cand.ctc.chars.length > 0 &&
        gain >= DESHEAR_MIN_GAIN &&
        cand.ctc.mean_char_prob >= DESHEAR_MIN_SCORE &&
        (!bestSh || cand.ctc.mean_char_prob > bestSh.ctc.mean_char_prob)
      ) {
        cand.rotated180 = false;
        cand.deshearDeg = Math.round((Math.atan(sh) * 180) / Math.PI);
        bestSh = cand;
      }
    }
    if (bestSh) best = bestSh;
  }

  if (allowRot180 && best.ctc.mean_char_prob < ROT180_TRIGGER_MEAN) {
    const rotRGBA = rotateRGBA180(rgba, w, h);
    const rot = await runRecSmart(fontId, rotRGBA, w, h);
    const rotMean = rot.ctc.mean_char_prob;
    if (rotMean >= best.ctc.mean_char_prob + ROT180_MIN_GAIN && rotMean >= ROT180_MIN_SCORE) {
      rot.rotated180 = true;
      rot.deshearDeg = 0;
      return rot;
    }
  }
  return best;
}

function orientationCandidates(strip) {
  const { rgba, width: w, height: h } = strip;
  if (h <= 1.45 * w) return [strip];
  const stacked = repackVerticalStackedRGBA(rgba, w, h);
  const candidates = [];
  if (stacked) candidates.push({ ...strip, ...stacked, vertical_mode: "stacked" });
  candidates.push(
    { ...strip, width: h, height: w, rgba: rotateRGBA90CW(rgba, w, h), vertical_mode: "rot90_cw" },
    { ...strip, width: h, height: w, rgba: rotateRGBA90CCW(rgba, w, h), vertical_mode: "rot90_ccw" }
  );
  return candidates;
}

function buildLineRecord({
  strip,
  lineNumber,
  fontId,
  recOut,
  fontProbs9,
  wuwaProb,
  forcedFont,
  dualRunUsed,
  docVoteFont,
  imgW,
  imgH,
}) {
  const ctc = recOut.ctc;
  const rot180 = Boolean(recOut.rotated180);
  const nonSpaceChars = ctc.chars.filter((c) => !c.is_space);

  let worstCharStatus = "OK";
  for (const c of nonSpaceChars) {
    if (STATUS_RANK[c.status] > STATUS_RANK[worstCharStatus]) {
      worstCharStatus = c.status;
    }
  }

  const ranked7 = FONT_IDS.map((f) => [f, Number(fontProbs9[f] || 0)]).sort((a, b) => b[1] - a[1]);
  const fontScores = Object.fromEntries(ranked7.map(([f, v]) => [f, Number(v.toFixed(4))]));
  let top1FontProb = Number(fontProbs9[fontId] || 0);
  let fontMargin = null;
  let wuwaProbEff = Number(Math.max(0, Math.min(1, wuwaProb)).toFixed(4));

  if (forcedFont) {
    fontMargin = null;
    // Match route2_ocr.py forced-font calibration, while also preserving router OOD signal if present
    const pUiOod = (fontProbs9.normal_ui || 0) + (fontProbs9.pseudo_ood || 0);
    const routerCap = pUiOod > 0 ? Math.max(0, 1 - pUiOod) : 1.0;
    wuwaProbEff = Number(Math.max(0, Math.min(1, Math.min(ctc.mean_char_prob, routerCap > 0.25 ? 1 : routerCap + 0.35))).toFixed(4));
    top1FontProb = 1.0;
  } else {
    const others = ranked7.filter(([f]) => f !== fontId).map(([, v]) => v);
    fontMargin = Number((top1FontProb - (others.length ? Math.max(...others) : 0)).toFixed(4));
  }

  const notes = [];
  let lineStatus = nonSpaceChars.length ? worstCharStatus : "FAIL";
  if (lineStatus === "OK") {
    const reasons = [];
    if (wuwaProbEff < LINE_OK_WUWA_PROB) {
      reasons.push(`wuwa_prob=${wuwaProbEff.toFixed(2)}<${LINE_OK_WUWA_PROB}`);
    }
    if (top1FontProb < LINE_OK_FONT_PROB) {
      reasons.push(`font_prob=${top1FontProb.toFixed(2)}<${LINE_OK_FONT_PROB}`);
    }
    if (ctc.mean_char_prob < LINE_OK_MEAN_PROB) {
      reasons.push(`mean_prob=${ctc.mean_char_prob.toFixed(2)}<${LINE_OK_MEAN_PROB}`);
    }
    if (!forcedFont && nonSpaceChars.length <= 2) {
      reasons.push(`极短片段(${nonSpaceChars.length}字)需复核`);
    } else if (
      nonSpaceChars.length === 1 &&
      (nonSpaceChars[0].prob < SINGLE_CHAR_OK_PROB || wuwaProbEff < SINGLE_CHAR_OK_WUWA)
    ) {
      reasons.push("孤立单字形需复核");
    }
    if (reasons.length) {
      lineStatus = wuwaProbEff < 0.50 ? "FAIL" : "CHECK";
      notes.push(`置信门控降级（${reasons.join(", ")}）`);
    }
  }
  if (dualRunUsed) notes.push(`Top-2 双专家复核选定 ${getFontDisplayName(fontId)}`);
  if (docVoteFont) notes.push(`多行软投票参考 ${getFontDisplayName(docVoteFont)}`);
  if (rot180) notes.push("检测到倒置文本，已自动 180° 翻转识别");
  if (recOut.deshearDeg) notes.push(`检测到大幅斜体透视，已自动去斜矫正 (${recOut.deshearDeg > 0 ? "+" : ""}${recOut.deshearDeg}°)`);
  if (recOut.longLine) notes.push(`超宽行滑动窗口拼接 (${recOut.ctc.long_line_windows || 2} 窗)`);

  const origQuad = rot180
    ? [strip.quad[2], strip.quad[3], strip.quad[0], strip.quad[1]]
    : strip.quad;

  const fontProbsClean = Object.fromEntries(
    Object.entries(fontProbs9).map(([k, v]) => [k, Number(Number(v).toFixed(4))])
  );

  return {
    id: strip.id,
    line: lineNumber,
    bbox: quadToBBox(origQuad, imgW || strip.width, imgH || strip.height),
    quad: origQuad.map((p) => [Number(p[0].toFixed(1)), Number(p[1].toFixed(1))]),
    font: fontId,
    font_name: getFontDisplayName(fontId),
    font_scores: fontScores,
    font_margin: fontMargin,
    font_probs: fontProbsClean,
    wuwa_prob: wuwaProbEff,
    text: ctc.text,
    raw_text: ctc.text,
    status: lineStatus,
    notes,
    chars: ctc.chars,
    confidence: ctc.confidence,
    mean_char_prob: ctc.mean_char_prob,
    min_char_prob: ctc.min_char_prob,
    rotated_180: rot180,
    deshear_deg: recOut.deshearDeg || 0,
    dual_run: dualRunUsed,
    prep_used: `onnx_ctc${recOut.longLine ? "_long" : ""}${dualRunUsed ? "_dual" : ""}${recOut.deshearDeg ? `_deshear${recOut.deshearDeg}` : ""}${rot180 ? "_rot180" : ""}`,
    rec_backend: `onnx_web_${activeEP}`,
  };
}

// ---------------------------------------------------------------------------
// Message Dispatcher
// ---------------------------------------------------------------------------

self.onmessage = async (event) => {
  const msg = event.data || {};
  const { id, type } = msg;

  try {
    if (type === "init") {
      cache = new ModelCache(msg.modelBaseUrls || ["./models/"]);
      const ortMirrors = msg.ortBaseUrls || DEFAULT_ORT_MIRRORS;

      post("status", { state: "loading", message: "正在初始化 ONNX 推理引擎..." });
      const preferWebGPU = Boolean(msg.preferWebGPU);
      // Parallelize ORT runtime load with manifest fetch to cut cold-start latency
      const [_, manifestOutcome] = await Promise.all([
        ensureOrt(ortMirrors, preferWebGPU),
        cache.loadManifest().then(
          (info) => ({ ok: true, info }),
          (err) => ({ ok: false, err })
        ),
      ]);

      let manifestInfo;
      if (manifestOutcome.ok) {
        manifestInfo = manifestOutcome.info;
        manifest = manifestInfo.manifest;
      } else {
        const err = manifestOutcome.err;
        manifest = null;
        detAvailable = false;
        detFilename = null;
        const summary = await cache.getCacheSummary();
        post("response", {
          id,
          ok: true,
          result: {
            ready: false,
            manifestMissing: true,
            warning: err?.message || "未找到模型清单 models_manifest.json",
            ep: activeEP,
            webgpuSupported,
            detAvailable: false,
            availableFonts: [],
            cacheSummary: summary,
          },
        });
        return;
      }

      // Eagerly fetch/cache ONLY `font_cls.onnx` (~0.94 MB) while probing optional `det.onnx` in parallel
      const routerCfg = getRouterConfig();
      const manifestDetFile = manifest?.detector?.file || "det.onnx";
      post("status", { state: "loading", message: `正在加载字体路由器 (${routerCfg.file})...` });
      const [, detProbe] = await Promise.all([
        getRouterSession(),
        cache.probeOptionalModel(manifestDetFile),
      ]);
      detAvailable = detProbe.available;
      detFilename = detProbe.available ? manifestDetFile : null;

      if (detAvailable && msg.preloadDet !== false) {
        try {
          post("status", { state: "loading", message: `正在缓存可选检测模型 (${detFilename})...` });
          await getDetSession();
        } catch {
          detAvailable = false;
          detFilename = null;
        }
      }

      const availableFonts = manifest?.recognizers
        ? Object.keys(manifest.recognizers)
        : [...FONT_IDS];
      const summary = await cache.getCacheSummary();

      post("response", {
        id,
        ok: true,
        result: {
          ready: true,
          manifestSource: manifestInfo.source,
          activeBaseUrl: manifestInfo.baseUrl,
          manifestUpdatedAt: manifest?.updated_at || null,
          ep: activeEP,
          webgpuSupported,
          detAvailable,
          detFilename,
          availableFonts,
          routerSizeMb: routerCfg.sizeMb,
          cacheSummary: summary,
        },
      });
      return;
    }

    if (type === "detect") {
      const t0 = performance.now();
      const { rgba, width, height, options } = msg;
      const srcRGBA = new Uint8ClampedArray(rgba);
      const sess = await getDetSession();
      const inputName = sess.inputNames[0];
      const outputName = sess.outputNames[0];

      async function runDetPass(buf, bw, bh, opts) {
        const { tensor, width: detW, height: detH } = preprocessDetRGBA(buf, bw, bh, opts || {});
        const inTensor = new ort.Tensor("float32", tensor, [1, 3, detH, detW]);
        const res = await sess.run({ [inputName]: inTensor });
        const outTensor = res[outputName];
        return dbnetPostProcess(outTensor.data, detW, detH, bw, bh, opts || {});
      }

      let boxes = await runDetPass(srcRGBA, width, height, options || {});
      let rescueMode = "primary";

      // Route 2.5 fallback 1: low-contrast dark-paper contrast stretch rescue
      if (!boxes.length) {
        const enh = enhanceLowContrastRGBA(srcRGBA, width, height);
        boxes = await runDetPass(enh, width, height, {
          ...(options || {}),
          thresh: 0.22,
          boxThresh: 0.30,
        });
        if (boxes.length) rescueMode = "low_contrast";
      }

      // Route 2.5 fallback 2: 2x2 overlapping tiled micro-text DBNet rescue (when primary yields 0)
      if (!boxes.length && Math.max(width, height) >= 640) {
        const tw = Math.ceil(width * 0.56);
        const th = Math.ceil(height * 0.56);
        const xs = [0, Math.max(0, width - tw)];
        const ys = [0, Math.max(0, height - th)];
        const rawTiled = [];
        for (const ty of ys) {
          for (const tx of xs) {
            const tile = cropRGBA(srcRGBA, width, height, tx, ty, tw, th);
            const tBoxes = await runDetPass(tile.rgba, tile.width, tile.height, {
              ...(options || {}),
              maxSideLen: 960,
              thresh: 0.22,
              boxThresh: 0.30,
              minSize: 3,
            });
            for (const b of tBoxes) {
              rawTiled.push({
                quad: b.quad.map(([qx, qy]) => [
                  Number((qx + tx).toFixed(1)),
                  Number((qy + ty).toFixed(1)),
                ]),
                score: b.score,
              });
            }
          }
        }
        // Simple IoU dedup across tile overlap
        rawTiled.sort((a, b) => b.score - a.score);
        const kept = [];
        for (const cand of rawTiled) {
          const [cx, cy, cw, ch] = quadToBBox(cand.quad, width, height);
          let dup = false;
          for (const k of kept) {
            const [kx, ky, kw, kh] = quadToBBox(k.quad, width, height);
            const ix = Math.max(0, Math.min(cx + cw, kx + kw) - Math.max(cx, kx));
            const iy = Math.max(0, Math.min(cy + ch, ky + kh) - Math.max(cy, ky));
            const inter = ix * iy;
            const union = cw * ch + kw * kh - inter;
            if (union > 0 && inter / union > 0.35) {
              dup = true;
              break;
            }
          }
          if (!dup) kept.push(cand);
        }
        if (kept.length) {
          const ordered = sortQuadsReadingOrder(kept.map((k) => k.quad));
          const smap = new Map(kept.map((k) => [k.quad, k.score]));
          boxes = ordered.map((quad) => ({ quad, score: smap.get(quad) ?? 0.5 }));
          rescueMode = "micro_tiled_2x2";
        }
      }

      const elapsedMs = Number((performance.now() - t0).toFixed(1));
      post("response", { id, ok: true, result: { boxes, elapsedMs, rescueMode } });
      return;
    }

    if (type === "recognizeLines") {
      const t0 = performance.now();
      const { strips, fontMode = "auto", docFontVote = true, imgW = 0, imgH = 0 } = msg;
      if (!manifest) {
        throw new Error("模型尚未加载：请先配置有效的 models_manifest.json 目录或镜像地址。");
      }
      if (!Array.isArray(strips) || !strips.length) {
        post("response", {
          id,
          ok: true,
          result: {
            lattice_version: LATTICE_SCHEMA_VERSION,
            lines: [],
            timing_ms: { total: 0, route: 0, decode: 0 },
          },
        });
        return;
      }

      const forcedFont = fontMode && fontMode !== "auto" ? fontMode : null;
      const groups = strips.map(s => orientationCandidates({ ...s, rgba: new Uint8ClampedArray(s.rgba) }));
      const prepared = groups.flat();

      // Stage 1: Router (always runs in auto mode; also runs silently if router already loaded in forced mode for OOD sanity check)
      const tRoute0 = performance.now();
      let routeList = null;
      if (!forcedFont || sessions.has("router") || prepared.some(s => s.vertical_mode)) {
        try {
          routeList = await runRouterBatch(prepared);
        } catch (err) {
          if (!forcedFont) throw err;
        }
      }
      const routeMs = performance.now() - tRoute0;

      let routeIndex = 0;
      const groupedItems = groups.map(group => group.map(strip => {
        const idx = routeIndex++;
        const routed = routeList ? routeList[idx] : null;
        const defaultProbs = Object.fromEntries(
          ROUTER_CLASSES.map((c) => [c, forcedFont && c === forcedFont ? 1.0 : 0.0])
        );
        return {
          strip,
          routerProbs: routed ? routed.routerProbs : defaultProbs,
          votedProbs: routed ? { ...routed.routerProbs } : defaultProbs,
          wuwaProb: routed ? routed.wuwaProb : 1.0,
          docVoteFont: null,
        };
      }));

      // Each source line gets at most one vote, even for a three-orientation sign.
      const items = groupedItems.map(group => group.reduce((a, b) => a.wuwaProb >= b.wuwaProb ? a : b));
      if (!forcedFont && docFontVote && items.length >= 2) {
        applyDocFontVoting(items);
      }

      // Auto-detected full-screen game screenshots often contain many normal Chinese/English HUD bars.
      // When at least one valid WuWa line exists in the batch, skip expensive CTC decoding on obvious
      // auto-detected normal_ui boxes (matching Python Route 2.5's ROUTER_UI_DROP_THRESH = 0.75).
      const hasValidWuwaInBatch = !forcedFont && items.some((it) => it.wuwaProb >= 0.50);

      // Stage 2: Lazy specialist CTC recognition (+ Top-2 dual-run safeguard + 180-deg check)
      const tDec0 = performance.now();
      const lines = [];
      const availableSet = manifest?.recognizers ? new Set(Object.keys(manifest.recognizers)) : new Set(FONT_IDS);

      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        const normalUiProb = Number(it.routerProbs?.normal_ui || 0);
        const isAutoNoiseUi =
          hasValidWuwaInBatch &&
          it.strip.source === "auto" &&
          normalUiProb >= 0.75 &&
          it.wuwaProb < 0.35;
        if (isAutoNoiseUi) {
          lines.push({
            id: it.strip.id,
            ui_filtered: true,
            wuwa_prob: Number(it.wuwaProb.toFixed(4)),
            font_probs: it.routerProbs,
          });
          continue;
        }

        let winner = null;
        for (const candidate of groupedItems[i]) {
          const result = await decodeCandidate(candidate, i + 1, forcedFont, availableSet, imgW, imgH);
          const { strip, wuwaProb } = candidate;
          const preferStack = strip.glyphCount >= 2 && wuwaProb >= 0.85;
          const score = (forcedFont ? result.mean_char_prob : 0.45 * wuwaProb + 0.55 * result.mean_char_prob)
            + (preferStack ? 0.005 : 0);
          if (!winner || score > winner.score) winner = { score, result, strip };
        }
        const { result, strip } = winner;
        if (strip.vertical_mode) {
          result.vertical_mode = strip.vertical_mode;
          result.display_strip = { rgba: strip.rgba.slice().buffer, width: strip.width, height: strip.height };
        }
        lines.push(result);
      }

      async function decodeCandidate(it, lineNumber, forcedFont, availableSet, imgW, imgH) {
        let targetFonts;
        let dualRun = false;
        const allowRescueTTA = Boolean(forcedFont) || it.wuwaProb >= 0.42;

        if (forcedFont) {
          targetFonts = [[forcedFont, 1.0]];
        } else {
          const ranked7 = FONT_IDS
            .map((f) => [f, Number(it.votedProbs[f] || 0)])
            .sort((a, b) => b[1] - a[1]);
          const [f1, p1] = ranked7[0];
          const [f2, p2] = ranked7[1];
          dualRun = allowRescueTTA && (p1 < DUAL_RUN_TOP1_THRESH || p1 - p2 < DUAL_RUN_MARGIN_THRESH);
          targetFonts = dualRun ? [[f1, p1], [f2, p2]] : [[f1, p1]];
          // Filter to fonts actually published in manifest (if partial model pack is deployed)
          const availTargets = targetFonts.filter(([f]) => availableSet.has(f));
          if (availTargets.length) {
            targetFonts = availTargets;
            dualRun = targetFonts.length > 1;
          } else {
            const fallbackAvail = ranked7.find(([f]) => availableSet.has(f));
            if (!fallbackAvail) {
              throw new Error("当前模型包未包含任何可用的字体识别模型 (rec_*.onnx)。");
            }
            targetFonts = [fallbackAvail];
            dualRun = false;
          }
        }

        let bestChoice = null;
        for (const [fid, rprob] of targetFonts) {
          // Both quarter turns are already competing. Keep the decoded coordinates in
          // the candidate's exact pixel space (no implicit second rotation or shear).
          const { rgba, width, height, vertical_mode } = it.strip;
          const recOut = vertical_mode
            ? await runRecSmart(fid, rgba, width, height)
            : await runRecWithRot180(fid, rgba, width, height, allowRescueTTA);
          const lineRec = buildLineRecord({
            strip: it.strip,
            lineNumber,
            fontId: fid,
            recOut,
            fontProbs9: it.votedProbs,
            wuwaProb: it.wuwaProb,
            forcedFont,
            dualRunUsed: dualRun,
            docVoteFont: it.docVoteFont,
            imgW,
            imgH,
          });
          const score = 0.4 * rprob + 0.6 * lineRec.mean_char_prob;
          if (!bestChoice || score > bestChoice.score) {
            bestChoice = { score, lineRec };
          }
        }

        return bestChoice.lineRec;
      }

      const decodeMs = performance.now() - tDec0;
      const totalMs = performance.now() - t0;

      post("response", {
        id,
        ok: true,
        result: {
          lattice_version: LATTICE_SCHEMA_VERSION,
          ep: activeEP,
          lines,
          timing_ms: {
            total: Number(totalMs.toFixed(1)),
            route: Number(routeMs.toFixed(1)),
            decode: Number(decodeMs.toFixed(1)),
          },
        },
      });
      return;
    }

    if (type === "cacheStats") {
      const summary = await cache.getCacheSummary();
      post("response", { id, ok: true, result: { summary, ep: activeEP, detAvailable } });
      return;
    }

    if (type === "clearCache") {
      sessions.clear();
      await cache.clearAll();
      const summary = await cache.getCacheSummary();
      post("response", { id, ok: true, result: { summary } });
      return;
    }

    throw new Error(`Unknown worker message type: ${type}`);
  } catch (err) {
    post("response", {
      id,
      ok: false,
      error: err?.message || String(err),
    });
  }
};
