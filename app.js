/**
 * Main controller wiring:
 *  - `ocr-worker.js` (WebGPU / WASM ONNX inference + IndexedDB ModelCache)
 *  - `quad-editor.js` (Zoomable image canvas + manual 4-point Homography quad editor)
 *  - `lattice-ui.js`  (Per-character confidence lattice, Top-3 popover, Reverse-TTF strip)
 *  - `font-meta.js`   (Canonical 7-font metadata + URL `?font=` resolution)
 *  - HuijiWiki `?embed=1` compact iframe mode + `postMessage({ type: 'wuwa-ocr-height', height })`
 */

import {
  FONTS,
  FONT_UI_ORDER,
  UNMAPPED_SCRIPTS,
  getFontDisplayName,
  resolveFontParam,
} from "./font-meta.js";
import { LatticeUI } from "./lattice-ui.js?v=4";
import { QuadEditor } from "./quad-editor.js?v=4";
import { detectHorizontalLineBandsRGBA, estimateRectifiedSize } from "./geometry.js?v=4";

const STORAGE_KEY_CUSTOM_MODELS = "wuwa_ocr_custom_models_v1";
const STORAGE_KEY_THEME = "wuwa_ocr_theme_v1";

// ---------------------------------------------------------------------------
// 1. URL Params & Mirror Resolution
// ---------------------------------------------------------------------------

function normalizeThemeValue(raw) {
  const v = String(raw || "").trim().toLowerCase();
  if (v === "dark" || v === "night") return "dark";
  if (v === "light" || v === "day") return "light";
  if (v === "auto" || v === "system" || v === "wiki") return "auto";
  return "";
}

function parseUrlOptions() {
  const sp = new URLSearchParams(window.location.search);
  const embedRaw = sp.get("embed") || sp.get("mode");
  const isEmbed = embedRaw === "1" || embedRaw === "true" || embedRaw === "embed";
  const fontParam = resolveFontParam(sp.get("font"));
  const modelsParam = (sp.get("models") || "").trim();
  const ortParam = (sp.get("ort") || "").trim();
  const epParam = (sp.get("ep") || "").trim().toLowerCase();
  const sampleParam = (sp.get("sample") || "").trim();
  let themeParam = normalizeThemeValue(sp.get("theme") || sp.get("color_scheme") || sp.get("skin-theme"));
  if (!themeParam && (sp.get("dark") === "1" || sp.get("dark") === "true")) themeParam = "dark";
  return { isEmbed, fontParam, modelsParam, ortParam, epParam, sampleParam, themeParam };
}

function splitUrlList(raw) {
  if (!raw) return [];
  return String(raw)
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((u) => {
      try {
        const resolved = new URL(u, window.location.href).href;
        return resolved.endsWith("/") ? resolved : `${resolved}/`;
      } catch {
        return u.endsWith("/") ? u : `${u}/`;
      }
    });
}

function buildModelBaseUrls(urlModelsParam, customOverride = null) {
  const cfgMirrors = window.WUWA_OCR_CONFIG?.modelBaseUrls || [];
  let savedCustom = "";
  try {
    savedCustom = localStorage.getItem(STORAGE_KEY_CUSTOM_MODELS) || "";
  } catch {
    savedCustom = "";
  }

  const ordered = [
    ...splitUrlList(customOverride ?? ""),
    ...splitUrlList(urlModelsParam),
    ...splitUrlList(savedCustom),
    ...(Array.isArray(cfgMirrors) ? cfgMirrors.flatMap(splitUrlList) : splitUrlList(cfgMirrors)),
    new URL("./models/", window.location.href).href,
    new URL("../models/", window.location.href).href,
  ];
  return [...new Set(ordered)];
}

function buildOrtBaseUrls(urlOrtParam) {
  const cfgMirrors = window.WUWA_OCR_CONFIG?.ortBaseUrls || [];
  const custom = [
    ...splitUrlList(urlOrtParam),
    ...(Array.isArray(cfgMirrors) ? cfgMirrors.flatMap(splitUrlList) : splitUrlList(cfgMirrors)),
  ];
  if (!custom.length) return null; // let worker use its built-in multi-mirror defaults
  return [
    ...new Set([
      ...custom,
      new URL("./vendor/ort/", window.location.href).href,
      "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/",
      "https://unpkg.com/onnxruntime-web@1.20.1/dist/",
    ]),
  ];
}

function formatMB(bytes) {
  if (!bytes || bytes <= 0) return "0 MB";
  const mb = bytes / (1024 * 1024);
  return mb < 0.1 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${mb.toFixed(1)} MB`;
}

// ---------------------------------------------------------------------------
// 2. Worker RPC Bridge
// ---------------------------------------------------------------------------

class WorkerClient {
  constructor(handlers = {}) {
    this.handlers = handlers;
    this.nextId = 1;
    this.pending = new Map();
    this.worker = new Worker(new URL("./ocr-worker.js?v=4", import.meta.url), {
      type: "module",
    });

    this.worker.onmessage = (event) => {
      const msg = event.data || {};
      if (msg.type === "response") {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        this.pending.delete(msg.id);
        if (msg.ok) entry.resolve(msg.result);
        else entry.reject(new Error(msg.error || "Worker execution failed"));
      } else if (msg.type === "progress" && this.handlers.onProgress) {
        this.handlers.onProgress(msg);
      } else if (msg.type === "status" && this.handlers.onStatus) {
        this.handlers.onStatus(msg);
      } else if (msg.type === "cache-updated" && this.handlers.onCacheUpdated) {
        this.handlers.onCacheUpdated(msg);
      }
    };

    this.worker.onerror = (err) => {
      const message = err?.message || "Web Worker 发生未捕获错误";
      for (const entry of this.pending.values()) {
        entry.reject(new Error(message));
      }
      this.pending.clear();
      if (this.handlers.onError) this.handlers.onError(message);
    };
  }

  request(type, payload = {}, transferables = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, type, ...payload }, transferables);
    });
  }
}

// ---------------------------------------------------------------------------
// 3. Synthetic Sample Image Generator (uses bundled real WuWa TTFs!)
// ---------------------------------------------------------------------------

const SAMPLE_PRESETS = {
  federation: {
    lines: ["FEDERATION", "SOLARIS UNIT"],
    title: "FEDERATION TERMINAL",
  },
  solaris: {
    lines: ["SOLARIS", "WUTHERING WAVES"],
    title: "SOLARIS ARCHIVE",
  },
  "lahai-roi": {
    lines: ["LAHAI 01", "ΔΣ 2026"],
    title: "LAHAI-ROI RESEARCH",
  },
  ragunna: {
    lines: ["RAGUNNA", "RINASCITA"],
    title: "RINASCITA INSCRIPTION",
  },
  septimont: {
    lines: ["SEPTIMONT", "ARENA GATE"],
    title: "SEPTIMONT SIGN",
  },
  digitaltube: {
    lines: ["202604", "084917"],
    title: "DIGITAL COUNTER",
  },
  oldfont: {
    lines: ["WUTHERING", "TACET FIELD"],
    title: "OLD TERMINAL",
  },
};

async function createSampleImageCanvas(fontId = "federation") {
  const fid = FONTS[fontId] ? fontId : "federation";
  const meta = FONTS[fid];
  const preset = SAMPLE_PRESETS[fid] || SAMPLE_PRESETS.federation;

  // Ensure the real bundled WuWa TTF is loaded before drawing
  try {
    await document.fonts.load(`48px "${meta.cssFamily}"`, preset.lines.join(" "));
  } catch {
    // Proceed even if Font Loading API reports an issue
  }

  const w = 760;
  const h = 340;
  const cvs = document.createElement("canvas");
  cvs.width = w;
  cvs.height = h;
  const ctx = cvs.getContext("2d");

  // Atmospheric dark Wuthering Waves terminal plaque background
  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, "#0e1420");
  bg.addColorStop(0.55, "#172031");
  bg.addColorStop(1, "#0d111a");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Subtle holographic scanlines & glow
  const glow = ctx.createRadialGradient(w * 0.5, h * 0.48, 20, w * 0.5, h * 0.48, 360);
  glow.addColorStop(0, "rgba(88, 196, 220, 0.14)");
  glow.addColorStop(0.6, "rgba(214, 178, 110, 0.06)");
  glow.addColorStop(1, "transparent");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(214, 178, 110, 0.25)";
  ctx.lineWidth = 2;
  ctx.strokeRect(24, 24, w - 48, h - 48);

  // Subtle scanlines
  ctx.fillStyle = "rgba(255, 255, 255, 0.022)";
  for (let y = 0; y < h; y += 6) {
    ctx.fillRect(0, y, w, 1);
  }

  // Draw slightly tilted 2-line WuWa text so 4-point perspective rectification is demonstrated
  const angleRad = (-3.2 * Math.PI) / 180;
  const cx = w * 0.5;
  const cy = h * 0.52;
  const lineSpecs = [
    { text: preset.lines[0], dy: -46, size: 54 },
    { text: preset.lines[1], dy: 44, size: 46 },
  ];

  const expectedQuads = [];
  const cos = Math.cos(angleRad);
  const sin = Math.sin(angleRad);
  const rotPt = (lx, ly) => [
    cx + lx * cos - ly * sin,
    cy + lx * sin + ly * cos,
  ];

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angleRad);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  for (const spec of lineSpecs) {
    ctx.font = `${spec.size}px "${meta.cssFamily}", sans-serif`;
    const metrics = ctx.measureText(spec.text);
    const tw = Math.max(120, metrics.width);
    const th = spec.size * 1.18;

    ctx.save();
    ctx.shadowColor = "rgba(240, 211, 148, 0.32)";
    ctx.shadowBlur = 10;
    ctx.fillStyle = "#f2e7cf";
    ctx.fillText(spec.text, 0, spec.dy);
    ctx.restore();

    const padX = 18;
    const padY = 10;
    const x0 = -tw * 0.5 - padX;
    const x1 = tw * 0.5 + padX;
    const y0 = spec.dy - th * 0.5 - padY;
    const y1 = spec.dy + th * 0.5 + padY;
    expectedQuads.push([rotPt(x0, y0), rotPt(x1, y0), rotPt(x1, y1), rotPt(x0, y1)]);
  }
  ctx.restore();

  return { canvas: cvs, fontId: fid, expectedQuads, name: `sample-${fid}.png` };
}

// ---------------------------------------------------------------------------
// 4. Main App Initialization & Wiring
// ---------------------------------------------------------------------------

const urlOpts = parseUrlOptions();
if (urlOpts.isEmbed) {
  document.documentElement.classList.add("is-embed");
}

const dom = {
  appShell: document.getElementById("app-shell"),
  statusDot: document.getElementById("model-status-dot"),
  epBadge: document.getElementById("ep-badge"),
  statusText: document.getElementById("model-status-text"),
  progressWrap: document.getElementById("model-progress-wrap"),
  progressFill: document.getElementById("model-progress-fill"),
  progressLabel: document.getElementById("model-progress-label"),
  cachePill: document.getElementById("cache-summary-pill"),
  btnMirrorToggle: document.getElementById("btn-mirror-toggle"),
  btnRetryInit: document.getElementById("btn-retry-init"),
  btnClearCache: document.getElementById("btn-clear-cache"),
  mirrorPanel: document.getElementById("mirror-panel"),
  mirrorInput: document.getElementById("mirror-url-input"),
  mirrorActiveHint: document.getElementById("mirror-active-hint"),
  btnMirrorApply: document.getElementById("btn-mirror-apply"),
  btnMirrorReset: document.getElementById("btn-mirror-reset"),

  fontSelectorBar: document.getElementById("font-selector-bar"),
  fontMetaNote: document.getElementById("font-meta-note"),

  btnUpload: document.getElementById("btn-upload"),
  btnEmptyUpload: document.getElementById("btn-empty-upload"),
  fileInput: document.getElementById("file-input"),
  btnPaste: document.getElementById("btn-paste"),
  btnSample: document.getElementById("btn-sample"),
  btnEmptySample: document.getElementById("btn-empty-sample"),
  btnAddQuad: document.getElementById("btn-add-quad"),
  btnAutoDetect: document.getElementById("btn-auto-detect"),
  btnRecognizeAll: document.getElementById("btn-recognize-all"),
  toolBtns: Array.from(document.querySelectorAll(".seg-btn[data-tool]")),

  canvasStage: document.getElementById("canvas-stage"),
  quadCanvas: document.getElementById("quad-canvas"),
  canvasEmpty: document.getElementById("canvas-empty"),
  canvasDropMask: document.getElementById("canvas-drop-mask"),
  imageDimLabel: document.getElementById("image-dim-label"),
  quadCountLabel: document.getElementById("quad-count-label"),
  toolHintLabel: document.getElementById("tool-hint-label"),
  btnSplitLines: document.getElementById("btn-split-lines"),
  btnRectReset: document.getElementById("btn-rect-reset"),
  btnClearQuads: document.getElementById("btn-clear-quads"),
  btnZoomOut: document.getElementById("btn-zoom-out"),
  btnZoomIn: document.getElementById("btn-zoom-in"),
  btnZoomFit: document.getElementById("btn-zoom-fit"),
  zoomPctLabel: document.getElementById("zoom-pct-label"),

  timingPill: document.getElementById("timing-pill"),
  chkMicroEnhance: document.getElementById("chk-micro-enhance"),
  chkDocVote: document.getElementById("chk-doc-vote"),
  btnCopyText: document.getElementById("btn-copy-text"),
  btnCopyMd: document.getElementById("btn-copy-md"),
  btnExportJson: document.getElementById("btn-export-json"),
  latticeContainer: document.getElementById("lattice-container"),
  charPopover: document.getElementById("char-popover"),
  popoverBackdrop: document.getElementById("popover-backdrop"),

  btnThemeToggle: document.getElementById("btn-theme-toggle"),
  themeSegGroup: document.getElementById("theme-seg-group"),
  btnSettingsToggle: document.getElementById("btn-settings-toggle"),
  settingsPopover: document.getElementById("settings-popover"),
  btnToggleRef: document.getElementById("btn-toggle-ref"),
  refDrawer: document.getElementById("reference-drawer"),
  supportedScriptsList: document.getElementById("supported-scripts-list"),
  unmappedScriptsList: document.getElementById("unmapped-scripts-list"),
  toastContainer: document.getElementById("toast-container"),
};

const state = {
  selectedFont: urlOpts.fontParam, // "auto" or fontId
  workerReady: false,
  detAvailable: false,
  ep: "wasm",
  availableFonts: new Set(FONT_UI_ORDER),
  cachedFonts: new Set(),
  activeBaseUrl: null,
  busy: false,
  imageMeta: null, // { width, height, name }
  lines: [],
  selectedLineId: null,
  dragRafId: 0,
  pendingDragQuadId: null,
};

// ---- Toast Helper ----
function showToast(message, variant = "info", durationMs = 2600) {
  const el = document.createElement("div");
  el.className = `toast${variant !== "info" ? ` is-${variant}` : ""}`;
  el.textContent = message;
  dom.toastContainer.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.2s";
    setTimeout(() => el.remove(), 220);
  }, durationMs);
}

// ---- Clipboard Helper ----
async function copyTextWithFeedback(text, btnEl, okLabel = "已复制") {
  if (!text) {
    showToast("暂无可复制内容", "warn");
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  if (btnEl) {
    const orig = btnEl.textContent;
    btnEl.textContent = okLabel;
    setTimeout(() => {
      btnEl.textContent = orig;
    }, 1300);
  }
}

// ---- Status Bar Helpers ----
function setModelStatus(dotState, text, epLabel = null, epClass = "") {
  dom.statusDot.className = `status-dot is-${dotState}`;
  dom.statusText.textContent = text;
  if (epLabel != null) {
    dom.epBadge.textContent = epLabel;
    dom.epBadge.className = `ep-badge${epClass ? ` ${epClass}` : ""}`;
  }
}

function setDownloadProgress(show, pct = 0, label = "") {
  dom.progressWrap.hidden = !show;
  if (show) {
    const clamped = Math.max(0, Math.min(100, pct));
    dom.progressFill.style.width = `${clamped.toFixed(1)}%`;
    dom.progressLabel.textContent = label || `${Math.round(clamped)}%`;
  }
}

function updateCacheSummaryUI(summary) {
  if (!summary) return;
  const mbText = formatMB(summary.totalBytes);
  const count = summary.count || 0;
  dom.cachePill.textContent = count > 0 ? `已缓存 ${count} 项 · ${mbText}` : "缓存 0 MB";
  dom.cachePill.classList.toggle("has-cache", count > 0);
  dom.cachePill.title = count > 0
    ? `已持久化至本地 IndexedDB：\n${(summary.files || []).map((f) => `${f.filename} (${formatMB(f.size)})`).join("\n")}`
    : "尚未缓存任何 ONNX 模型";

  state.cachedFonts = new Set(summary.cachedFonts || []);
  renderFontSelectorBar();
}

function updateActionButtonStates() {
  const hasImg = quadEditor.hasImage();
  const hasQuads = state.lines.length > 0;
  const hasSelected = Boolean(quadEditor.selectedId);
  const hasAnyText = state.lines.some((ln) => (ln.editedText ?? ln.text ?? "").trim().length > 0);

  dom.btnAddQuad.disabled = !hasImg || state.busy;
  dom.btnSplitLines.disabled = !hasSelected || state.busy;
  dom.btnRectReset.disabled = !hasSelected || state.busy;
  dom.btnClearQuads.disabled = !hasQuads || state.busy;
  dom.btnZoomIn.disabled = !hasImg;
  dom.btnZoomOut.disabled = !hasImg;
  dom.btnZoomFit.disabled = !hasImg;

  // Auto-detect button: clearly reflects optional det.onnx availability
  if (!state.detAvailable) {
    dom.btnAutoDetect.disabled = true;
    dom.btnAutoDetect.textContent = "自动检测";
    dom.btnAutoDetect.title = "当前模型源未提供可选 det.onnx，手动 4 点透视框选立即可用";
  } else {
    dom.btnAutoDetect.disabled = !hasImg || state.busy;
    dom.btnAutoDetect.textContent = "自动检测";
    dom.btnAutoDetect.title = "运行 DBNet (det.onnx) 自动检测画面中的文本框";
  }

  dom.btnRecognizeAll.disabled = !hasImg || !state.workerReady || state.busy;
  dom.btnRecognizeAll.textContent = state.busy ? "识别中..." : "识别";

  dom.btnCopyText.disabled = !hasAnyText;
  dom.btnCopyMd.disabled = !hasQuads;
  dom.btnExportJson.disabled = !hasQuads;

  dom.quadCountLabel.textContent = `${state.lines.length} 框`;
}

// ---- Compact Segmented Font Switcher (Auto + Top 3 + More Dropdown) ----
const PRIMARY_FONT_SLOTS = ["federation", "lahai-roi", "solaris"];

function renderFontSelectorBar() {
  const bar = dom.fontSelectorBar;
  bar.innerHTML = "";

  const makeSegBtn = (fid, label, title, isActive, isCached) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `font-seg-btn${isActive ? " is-active" : ""}`;
    btn.setAttribute("role", "radio");
    btn.setAttribute("aria-checked", String(isActive));
    btn.dataset.fontId = fid;
    if (title) btn.title = title;
    btn.innerHTML = `${label}${isCached ? '<span class="font-cached-dot" title="已缓存"></span>' : ""}`;
    btn.addEventListener("click", () => selectGlobalFont(fid));
    return btn;
  };

  // Auto slot
  bar.appendChild(makeSegBtn("auto", "自动", "自动识别 7 套鸣潮文字并过滤普通 UI", state.selectedFont === "auto", false));

  // Primary 3 slots
  for (const fid of PRIMARY_FONT_SLOTS) {
    const meta = FONTS[fid];
    if (!meta) continue;
    const isActive = state.selectedFont === fid;
    const isCached = state.cachedFonts.has(fid);
    const shortLabel = fid === "federation" ? "联邦" : fid === "lahai-roi" ? "拉海洛" : "索拉";
    bar.appendChild(
      makeSegBtn(fid, shortLabel, `${meta.name}（${meta.wikiCharset}）`, isActive, isCached)
    );
  }

  // "More" dropdown for remaining 4 fonts (ragunna, septimont, digitaltube, oldfont)
  const extraFonts = FONT_UI_ORDER.filter((fid) => !PRIMARY_FONT_SLOTS.includes(fid));
  const extraActive = extraFonts.includes(state.selectedFont);
  const moreWrap = document.createElement("div");
  moreWrap.className = "font-more-wrap";

  const moreBtn = document.createElement("button");
  moreBtn.type = "button";
  moreBtn.className = `font-seg-btn font-more-btn${extraActive ? " is-active" : ""}`;
  moreBtn.setAttribute("aria-haspopup", "menu");
  moreBtn.setAttribute("aria-expanded", "false");
  const activeMeta = extraActive ? FONTS[state.selectedFont] : null;
  moreBtn.innerHTML = `${activeMeta ? activeMeta.shortName : "更多"} <span class="caret" aria-hidden="true">▾</span>`;

  const menu = document.createElement("div");
  menu.className = "font-more-menu";
  menu.setAttribute("role", "menu");
  menu.hidden = true;

  for (const fid of extraFonts) {
    const meta = FONTS[fid];
    if (!meta) continue;
    const isActive = state.selectedFont === fid;
    const isCached = state.cachedFonts.has(fid);
    const item = document.createElement("button");
    item.type = "button";
    item.className = `font-more-item${isActive ? " is-active" : ""}`;
    item.setAttribute("role", "menuitemradio");
    item.setAttribute("aria-checked", String(isActive));
    item.innerHTML = `
      <span class="font-more-glyph" style="font-family: '${meta.cssFamily}', sans-serif;">${meta.sampleGlyph}</span>
      <span class="font-more-label">${meta.name}</span>
      ${isCached ? '<span class="font-cached-dot" title="已缓存"></span>' : ""}
    `;
    item.addEventListener("click", () => {
      menu.hidden = true;
      moreBtn.setAttribute("aria-expanded", "false");
      selectGlobalFont(fid);
    });
    menu.appendChild(item);
  }

  moreBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = menu.hidden;
    menu.hidden = !open;
    moreBtn.setAttribute("aria-expanded", String(open));
  });

  moreWrap.appendChild(moreBtn);
  moreWrap.appendChild(menu);
  bar.appendChild(moreWrap);

  renderFontMetaNote();
}

function renderFontMetaNote() {
  if (state.selectedFont === "auto") {
    dom.fontMetaNote.innerHTML = `
      <strong>自动路由模式：</strong>先用轻量化 <code>font_cls.onnx</code> 区分 7 套架空文字与普通 UI / 未破译伪文字，再按需懒加载对应识别模型（支持 Top-2 双专家复核）。
    `;
    return;
  }
  const meta = FONTS[state.selectedFont];
  if (!meta) return;
  const extraNote = meta.notes?.[0] ? ` · ${meta.notes[0]}` : "";
  dom.fontMetaNote.innerHTML = `
    <strong>${meta.name}</strong>
    <span class="font-meta-charset">${meta.wikiCharset}</span>
    <span>${meta.wikiDesc}${extraNote}</span>
  `;
}

function selectGlobalFont(fontId) {
  state.selectedFont = fontId;
  renderFontSelectorBar();
  // For un-recognized manual lines, immediately switch their Reverse-TTF preview font
  if (fontId !== "auto") {
    let touched = false;
    for (const ln of state.lines) {
      if (!ln.recognized) {
        ln.font = fontId;
        ln.font_name = getFontDisplayName(fontId);
        touched = true;
      }
    }
    if (touched) {
      latticeUI.setLines(state.lines, state.selectedLineId);
    }
  }
}

// ---- Reference Drawer Content ----
function populateReferenceDrawer() {
  dom.supportedScriptsList.innerHTML = FONT_UI_ORDER.map((fid) => {
    const m = FONTS[fid];
    return `
      <div class="script-ref-card">
        <div class="script-ref-head">
          <span class="script-ref-name">${m.name}</span>
          <span class="script-ref-demo" style="font-family: '${m.cssFamily}', sans-serif;">${m.demoText}</span>
        </div>
        <p class="script-ref-desc">${m.wikiDesc}</p>
        <div class="script-ref-charset">${m.wikiCharset}</div>
      </div>
    `;
  }).join("");

  dom.unmappedScriptsList.innerHTML = UNMAPPED_SCRIPTS.map(
    (s) => `<li><strong>${s.name}</strong>：${s.note}</li>`
  ).join("");
}

// ---------------------------------------------------------------------------
// 5. QuadEditor <-> LatticeUI State Sync
// ---------------------------------------------------------------------------

function createLineStateFromQuad(q) {
  const defaultFont = state.selectedFont !== "auto" ? state.selectedFont : "federation";
  const strip = quadEditor.rectifyQuad(q.id);
  return {
    id: q.id,
    quad: q.quad.map((p) => [p[0], p[1]]),
    source: q.source || "manual",
    strip,
    font: defaultFont,
    font_name: getFontDisplayName(defaultFont),
    font_probs: null,
    font_scores: null,
    font_margin: null,
    wuwa_prob: null,
    text: "",
    raw_text: "",
    editedText: "",
    status: null,
    notes: [],
    chars: [],
    confidence: 0,
    mean_char_prob: 0,
    min_char_prob: 0,
    rotated_180: false,
    dual_run: false,
    recognized: false,
  };
}

function syncLinesFromQuads(quads, meta = {}) {
  const existingById = new Map(state.lines.map((ln) => [ln.id, ln]));
  const nextLines = quads.map((q) => {
    const prev = existingById.get(q.id);
    if (prev && meta.reason !== "detected" && meta.reason !== "image-loaded") {
      prev.quad = q.quad.map((p) => [p[0], p[1]]);
      if (!prev.strip) prev.strip = quadEditor.rectifyQuad(q.id);
      return prev;
    }
    return createLineStateFromQuad(q);
  });

  state.lines = nextLines;
  if (!state.lines.some((l) => l.id === state.selectedLineId)) {
    state.selectedLineId = quadEditor.selectedId || state.lines[0]?.id || null;
  }
  latticeUI.setLines(state.lines, state.selectedLineId);
  updateActionButtonStates();
  scheduleIframeHeightPost();
}

const quadEditor = new QuadEditor(dom.quadCanvas, {
  onImageLoaded(info) {
    state.imageMeta = info;
    dom.canvasEmpty.hidden = true;
    dom.imageDimLabel.textContent = `${info.width} × ${info.height}`;
    dom.timingPill.hidden = true;
    updateActionButtonStates();
    scheduleIframeHeightPost();
  },
  onQuadsChanged(quads, meta) {
    syncLinesFromQuads(quads, meta);
  },
  onSelectQuad(id) {
    state.selectedLineId = id;
    latticeUI.selectLine(id);
    updateActionButtonStates();
    if (id) {
      const card = dom.latticeContainer.querySelector(`.line-card[data-line-id="${id}"]`);
      if (card) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  },
  onZoomChanged(zoom) {
    dom.zoomPctLabel.textContent = `${Math.round(zoom * 100)}%`;
  },
  onToolChanged(mode) {
    setActiveToolUI(mode);
  },
  onQuadDragging(q) {
    state.pendingDragQuadId = q.id;
    if (!state.dragRafId) {
      state.dragRafId = requestAnimationFrame(() => {
        state.dragRafId = 0;
        const qid = state.pendingDragQuadId;
        state.pendingDragQuadId = null;
        if (!qid) return;
        const strip = quadEditor.rectifyQuad(qid);
        if (strip) latticeUI.updateLineStripPreview(qid, strip);
      });
    }
  },
  onQuadUpdated(q) {
    const ln = state.lines.find((item) => item.id === q.id);
    if (!ln) return;
    ln.quad = q.quad.map((p) => [p[0], p[1]]);
    ln.strip = quadEditor.rectifyQuad(q.id);
    ln.rotated_180 = false;
    if (ln.vertical_mode) {
      ln.vertical_mode = null;
      ln.chars = [];
      latticeUI.setLines(state.lines, state.selectedLineId);
    }
    latticeUI.updateLineStripPreview(q.id, ln.strip);
  },
});

const latticeUI = new LatticeUI(dom.latticeContainer, dom.charPopover, {
  onSelectLine(lineId) {
    state.selectedLineId = lineId;
    quadEditor.selectQuad(lineId, true);
    updateActionButtonStates();
  },
  onLineFontChanged(lineId, fontId) {
    const ln = state.lines.find((item) => item.id === lineId);
    if (ln) {
      ln.font = fontId;
      ln.font_name = getFontDisplayName(fontId);
    }
  },
  onLineTextEdited() {
    updateActionButtonStates();
  },
  onRecognizeSingle(lineId, fontId) {
    recognizeLines([lineId], fontId || "auto");
  },
  onFlipLine(lineId) {
    const ln = state.lines.find((item) => item.id === lineId);
    if (!ln) return;
    quadEditor.rotateQuad180(lineId);
    ln.rotated_180 = false;
    ln.strip = quadEditor.rectifyQuad(lineId);
    latticeUI.setLines(state.lines, lineId);
    if (state.workerReady && ln.recognized) {
      recognizeLines([lineId], state.selectedFont === "auto" ? "auto" : ln.font);
    }
  },
  onDeleteLine(lineId) {
    quadEditor.removeQuad(lineId);
  },
});

// Initial empty lattice render
latticeUI.render();

// ---------------------------------------------------------------------------
// 6. Worker Lifecycle, Detection & Recognition
// ---------------------------------------------------------------------------

const workerClient = new WorkerClient({
  onStatus(msg) {
    setModelStatus("loading", msg.message || "正在处理...");
  },
  onProgress(prog) {
    const pct = prog.total > 0 ? (prog.loaded / prog.total) * 100 : 0;
    const statusLabel = prog.fromCache
      ? `从本地缓存加载 ${prog.file}`
      : `正在下载 ${prog.label || prog.file} (${formatMB(prog.loaded)} / ${formatMB(prog.total)})`;
    setModelStatus("loading", statusLabel);
    setDownloadProgress(!prog.fromCache && pct < 100, pct, `${Math.round(pct)}%`);
  },
  onCacheUpdated(msg) {
    updateCacheSummaryUI(msg.summary);
    if (msg.lastLoaded?.ep) {
      state.ep = msg.lastLoaded.ep;
    }
  },
  onError(errMsg) {
    state.busy = false;
    setDownloadProgress(false);
    setModelStatus("error", `推理线程异常：${errMsg}`, "异常", "is-manual");
    dom.btnRetryInit.hidden = false;
    updateActionButtonStates();
  },
});

async function initWorker(customModelsOverride = null) {
  const modelBaseUrls = buildModelBaseUrls(urlOpts.modelsParam, customModelsOverride);
  const ortBaseUrls = buildOrtBaseUrls(urlOpts.ortParam);

  dom.btnRetryInit.hidden = true;
  setModelStatus("loading", "正在初始化 ONNX Runtime 与字体路由器...", "初始化中");
  setDownloadProgress(false);

  try {
    const res = await workerClient.request("init", {
      modelBaseUrls,
      ortBaseUrls,
      preferWebGPU: urlOpts.epParam === "webgpu",
      preloadDet: false, // keep startup ultra-light: only font_cls.onnx (~0.94 MB)
    });

    state.ep = res.ep || "wasm";
    state.detAvailable = Boolean(res.detAvailable);
    state.activeBaseUrl = res.activeBaseUrl || null;
    updateCacheSummaryUI(res.cacheSummary);

    if (res.manifestMissing || !res.ready) {
      state.workerReady = false;
      setDownloadProgress(false);
      setModelStatus(
        "warn",
        "未找到模型清单 models_manifest.json（手动 4 点拉平 + 反向 TTF 核对立即可用，点击右侧「模型源」可指定 CDN）",
        "纯手动模式",
        "is-manual"
      );
      dom.btnRetryInit.hidden = false;
      updateActionButtonStates();
      return;
    }

    state.workerReady = true;
    state.availableFonts = new Set(res.availableFonts || FONT_UI_ORDER);
    setDownloadProgress(false);

    const epText = state.ep === "webgpu" ? "WebGPU" : "WASM SIMD";
    const epCls = state.ep === "webgpu" ? "is-webgpu" : "";
    const detNote = state.detAvailable ? "自动检测可用" : "无 det.onnx（手动 4 点立即可用）";
    const srcNote = res.manifestSource === "cache" ? "离线缓存已就绪" : "路由器就绪 · 已缓存离线秒开";
    setModelStatus("ready", `${srcNote} · ${detNote} · 识别模型按需懒加载`, epText, epCls);
    dom.mirrorActiveHint.textContent = `当前活跃模型源：${res.activeBaseUrl || "本地缓存"}（包含 ${state.availableFonts.size} 套识别模型）`;
    updateActionButtonStates();
  } catch (err) {
    state.workerReady = false;
    state.detAvailable = false;
    setDownloadProgress(false);
    setModelStatus(
      "error",
      `引擎加载受限：${err?.message || err}（手动 4 点透视 + 反向 TTF 仍可正常使用）`,
      "手动模式",
      "is-manual"
    );
    dom.btnRetryInit.hidden = false;
    updateActionButtonStates();
  }
}

async function runAutoDetect({ autoRecognize = false } = {}) {
  if (!quadEditor.hasImage()) {
    showToast("请先粘贴或上传图片", "warn");
    return;
  }
  if (!state.detAvailable) {
    showToast("当前模型源未部署 det.onnx，请直接拖拽画面画框或使用 4 点透视工具", "warn", 3200);
    return;
  }
  if (state.busy) return;

  state.busy = true;
  updateActionButtonStates();
  setModelStatus("loading", "正在自动检测文本框 (DBNet)...");

  try {
    const img = quadEditor.getImageRGBA();
    const copyBuf = img.rgba.slice().buffer;
    const res = await workerClient.request(
      "detect",
      { rgba: copyBuf, width: img.width, height: img.height },
      [copyBuf]
    );
    setDownloadProgress(false);

    // A cropped sign may yield one very tight box or a column of fragments. Keep
    // the surrounding bezel for the stacker's background and glyph-size estimates.
    const tallCrop = img.height > img.width * 1.45;
    const singleColumn = img.height > img.width * 2.5 && res.boxes?.every(({ quad }) => {
      const { rawWidth, isVertical } = estimateRectifiedSize(quad);
      const center = quad.reduce((sum, p) => sum + p[0], 0) / 4;
      return (isVertical || rawWidth < img.width * 0.8) && Math.abs(center - img.width / 2) < img.width * 0.25;
    });
    if ((tallCrop && !res.boxes?.length) || singleColumn) {
      quadEditor.setDetectedQuads([{ quad: fullImageQuad(img.width, img.height) }]);
      restoreReadyStatus("已按整图识别竖排选框");
      if (autoRecognize && state.workerReady) {
        state.busy = false;
        await recognizeLines(null, state.selectedFont);
      }
      return;
    }

    if (!res.boxes?.length) {
      showToast("未自动检测到文本框，请直接拖拽画面手动框选", "warn", 3000);
      if (!quadEditor.quads.length) {
        quadEditor.addDefaultQuad();
      }
      restoreReadyStatus(`检测完成 (${res.elapsedMs} ms) · 未发现文本框`);
      return;
    }

    quadEditor.setDetectedQuads(res.boxes);
    showToast(`自动检测到 ${res.boxes.length} 个文本框 (${res.elapsedMs} ms)`, "ok");
    restoreReadyStatus(`检测完成 · 共 ${res.boxes.length} 个文本框`);

    if (autoRecognize && state.workerReady) {
      state.busy = false;
      await recognizeLines(null, state.selectedFont);
      return;
    }
  } catch (err) {
    setDownloadProgress(false);
    showToast(`自动检测失败：${err?.message || err}`, "error", 3600);
    restoreReadyStatus("自动检测失败，可直接使用手动 4 点框选");
  } finally {
    state.busy = false;
    updateActionButtonStates();
  }
}

async function recognizeLines(targetLineIds = null, fontModeOverride = null) {
  if (!quadEditor.hasImage()) {
    showToast("请先载入图片", "warn");
    return;
  }
  if (!state.workerReady) {
    showToast("ONNX 模型尚未就绪，可先点击「模型源」配置地址，或直接使用反向 TTF 手动核对", "warn", 3400);
    return;
  }
  if (state.busy) return;

  // If user clicks "Recognize All" before drawing any quad, gracefully create a full-crop quad
  if (!state.lines.length) {
    addSmartInitialQuad();
  }

  const targetLines = targetLineIds
    ? state.lines.filter((ln) => targetLineIds.includes(ln.id))
    : state.lines;

  if (!targetLines.length) return;

  state.busy = true;
  updateActionButtonStates();
  const fontMode = fontModeOverride ?? state.selectedFont;
  setModelStatus("loading", `正在识别 ${targetLines.length} 个选框 (${getFontDisplayName(fontMode)})...`);

  try {
    const transferables = [];
    const stripsPayload = [];

    for (const ln of targetLines) {
      const strip = quadEditor.rectifyQuad(ln.id);
      if (!strip) continue;
      ln.strip = strip;
      // Copy buffer before transferring so main-thread preview never gets detached!
      const buf = strip.rgba.slice().buffer;
      transferables.push(buf);
      stripsPayload.push({
        id: ln.id,
        source: ln.source || "manual",
        quad: strip.quad,
        rgba: buf,
        width: strip.width,
        height: strip.height,
      });
    }

    const res = await workerClient.request(
      "recognizeLines",
      {
        strips: stripsPayload,
        fontMode,
        docFontVote: Boolean(dom.chkDocVote.checked) && stripsPayload.length >= 2,
        imgW: state.imageMeta?.width || 0,
        imgH: state.imageMeta?.height || 0,
      },
      transferables
    );

    setDownloadProgress(false);

    const recMap = new Map((res.lines || []).map((r) => [r.id, r]));
    const uiFilteredIds = new Set(
      (res.lines || []).filter((r) => r.ui_filtered).map((r) => r.id)
    );
    if (uiFilteredIds.size > 0) {
      state.lines = state.lines.filter((ln) => !uiFilteredIds.has(ln.id));
      quadEditor.quads = quadEditor.quads.filter((q) => !uiFilteredIds.has(q.id));
      if (!quadEditor.quads.some((q) => q.id === quadEditor.selectedId)) {
        quadEditor.selectedId = quadEditor.quads[0]?.id || null;
      }
      if (!state.lines.some((ln) => ln.id === state.selectedLineId)) {
        state.selectedLineId = state.lines[0]?.id || null;
      }
      quadEditor.render();
    }

    for (const ln of state.lines) {
      const rec = recMap.get(ln.id);
      if (!rec || rec.ui_filtered) continue;
      ln.font = rec.font;
      ln.font_name = rec.font_name;
      ln.font_probs = rec.font_probs;
      ln.font_scores = rec.font_scores;
      ln.font_margin = rec.font_margin;
      ln.wuwa_prob = rec.wuwa_prob;
      ln.text = rec.text;
      ln.raw_text = rec.raw_text;
      ln.editedText = rec.text;
      ln.status = rec.status;
      ln.notes = rec.notes || [];
      ln.chars = rec.chars || [];
      ln.confidence = rec.confidence;
      ln.mean_char_prob = rec.mean_char_prob;
      ln.min_char_prob = rec.min_char_prob;
      ln.vertical_mode = rec.vertical_mode || null;
      if (rec.display_strip) {
        const { rgba, width, height } = rec.display_strip;
        ln.strip = { rgba: new Uint8ClampedArray(rgba), width, height };
      }
      ln.rotated_180 = Boolean(rec.rotated_180);
      ln.dual_run = Boolean(rec.dual_run);
      ln.bbox = rec.bbox;
      ln.recognized = true;

      quadEditor.updateQuadMeta(ln.id, { status: rec.status, label: rec.text });
    }

    if (res.ep) state.ep = res.ep;
    const epText = state.ep === "webgpu" ? "WebGPU" : "WASM SIMD";
    dom.timingPill.textContent = `${res.timing_ms?.total ?? 0} ms · ${epText}`;
    dom.timingPill.hidden = false;

    latticeUI.setLines(state.lines, state.selectedLineId);
    const keptCount = Math.max(0, targetLines.length - uiFilteredIds.size);
    const uiFilterNote = uiFilteredIds.size > 0 ? ` · 已滤除 ${uiFilteredIds.size} 个 UI 框` : "";
    restoreReadyStatus(
      `识别完成 · ${keptCount} 行 (${res.timing_ms?.total ?? 0} ms, 路由 ${res.timing_ms?.route ?? 0} ms / 解码 ${res.timing_ms?.decode ?? 0} ms)${uiFilterNote}`
    );
    scheduleIframeHeightPost();
  } catch (err) {
    setDownloadProgress(false);
    showToast(`识别失败：${err?.message || err}`, "error", 4000);
    restoreReadyStatus(`识别出错：${err?.message || err}`, "warn");
  } finally {
    state.busy = false;
    updateActionButtonStates();
  }
}

function restoreReadyStatus(message, dotState = "ready") {
  const epText = state.workerReady
    ? (state.ep === "webgpu" ? "WebGPU" : "WASM SIMD")
    : "纯手动模式";
  const epCls = state.workerReady
    ? (state.ep === "webgpu" ? "is-webgpu" : "")
    : "is-manual";
  setModelStatus(dotState, message, epText, epCls);
}

// ---------------------------------------------------------------------------
// 7. Image Input Pipeline (File / Drag-Drop / Clipboard Ctrl+V / Sample)
// ---------------------------------------------------------------------------

function fullImageQuad(w, h) {
  return [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]];
}

function addSmartInitialQuad() {
  if (!quadEditor.hasImage()) return;
  const w = quadEditor.imgW;
  const h = quadEditor.imgH;
  const aspect = w / Math.max(1, h);

  // If the pasted image is already a cropped text strip, wrap the whole strip cleanly
  if (h > 1.45 * w) {
    quadEditor.addQuad(fullImageQuad(w, h));
  } else if (aspect >= 2.1 || h <= 180) {
    const mx = Math.max(2, Math.round(w * 0.02));
    const my = Math.max(2, Math.round(h * 0.04));
    quadEditor.addQuad(
      [
        [mx, my],
        [w - 1 - mx, my],
        [w - 1 - mx, h - 1 - my],
        [mx, h - 1 - my],
      ],
      { source: "manual", select: true }
    );
  } else {
    quadEditor.addDefaultQuad();
  }
}

async function handleImageSourceLoaded(imgEl, meta = {}) {
  quadEditor.loadImage(imgEl, meta);

  // When optional det.onnx is present, auto-detect immediately; otherwise provide an instant manual 4-point starter quad
  if (state.detAvailable && state.workerReady) {
    await runAutoDetect({ autoRecognize: true });
  } else {
    addSmartInitialQuad();
    const isStrip = quadEditor.imgH > quadEditor.imgW * 1.45 || quadEditor.imgW / Math.max(1, quadEditor.imgH) >= 2.1 || quadEditor.imgH <= 180;
    if (isStrip && state.workerReady) {
      await recognizeLines(null, state.selectedFont);
    } else if (!state.detAvailable) {
      showToast("已放置初始 4 点选框：拖角点对齐文字后点击「识别全部」，或在空白处直接拖画新框", "info", 3200);
    }
  }
}

function loadImageBlob(blob, name = "clipboard.png") {
  if (!blob) return;
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    handleImageSourceLoaded(img, { name });
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    showToast("无法解码该图片文件", "error");
  };
  img.src = url;
}

async function loadSyntheticSample(fontIdOverride = null) {
  const targetFont = fontIdOverride || (state.selectedFont !== "auto" ? state.selectedFont : "federation");
  const sample = await createSampleImageCanvas(targetFont);
  quadEditor.loadImage(sample.canvas, { name: sample.name });

  if (state.detAvailable && state.workerReady) {
    await runAutoDetect({ autoRecognize: true });
    return;
  }

  for (let i = 0; i < sample.expectedQuads.length; i++) {
    quadEditor.addQuad(sample.expectedQuads[i], {
      source: "manual",
      select: i === 0,
    });
  }
  showToast(`已生成「${getFontDisplayName(sample.fontId)}」透视测试图`, "ok");

  if (state.workerReady) {
    await recognizeLines(null, state.selectedFont);
  }
}

// ---------------------------------------------------------------------------
// 8. Tool & UI Event Bindings
// ---------------------------------------------------------------------------

const TOOL_HINTS = {
  select: "拖拽空白画框 · 拖4角拉平透视 · 滚轮缩放 · 空格平移",
  quad4: "依次点击文字的 4 个角点创建任意斜框 · 右键或 Esc 取消",
  pan: "拖拽移动画面 · 滚轮围绕鼠标缩放",
};

function setActiveToolUI(mode) {
  dom.toolBtns.forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.tool === mode);
  });
  dom.toolHintLabel.textContent = TOOL_HINTS[mode] || TOOL_HINTS.select;
}

dom.toolBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.tool;
    quadEditor.setTool(mode);
    setActiveToolUI(mode);
  });
});

// File upload
const triggerUpload = () => dom.fileInput.click();
dom.btnUpload.addEventListener("click", triggerUpload);
dom.btnEmptyUpload.addEventListener("click", triggerUpload);
dom.fileInput.addEventListener("change", () => {
  const file = dom.fileInput.files?.[0];
  if (file) loadImageBlob(file, file.name);
  dom.fileInput.value = "";
});

// Sample triggers
dom.btnSample.addEventListener("click", () => loadSyntheticSample());
dom.btnEmptySample.addEventListener("click", () => loadSyntheticSample());
document.querySelectorAll("[data-sample-font]").forEach((btn) => {
  btn.addEventListener("click", () => loadSyntheticSample(btn.dataset.sampleFont));
});

// Clipboard paste button + global Ctrl+V paste
dom.btnPaste.addEventListener("click", async () => {
  if (!navigator.clipboard?.read) {
    showToast("当前浏览器/iframe 环境请直接按 Ctrl+V 粘贴截图", "info");
    return;
  }
  try {
    const items = await navigator.clipboard.read();
    for (const item of items) {
      const imgType = item.types.find((t) => t.startsWith("image/"));
      if (imgType) {
        const blob = await item.getType(imgType);
        loadImageBlob(blob, "clipboard.png");
        return;
      }
    }
    showToast("剪贴板中未检测到图片", "warn");
  } catch {
    showToast("剪贴板读取受限，请直接按 Ctrl+V 粘贴截图", "info");
  }
});

window.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const blob = item.getAsFile();
      if (blob) {
        e.preventDefault();
        loadImageBlob(blob, "clipboard.png");
        return;
      }
    }
  }
});

// Drag-and-drop onto canvas stage (and whole window safely)
let dragDepth = 0;
dom.canvasStage.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth++;
  dom.canvasDropMask.hidden = false;
});
dom.canvasStage.addEventListener("dragover", (e) => {
  e.preventDefault();
  e.dataTransfer.dropEffect = "copy";
});
dom.canvasStage.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dom.canvasDropMask.hidden = true;
});
dom.canvasStage.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  dom.canvasDropMask.hidden = true;
  const file = Array.from(e.dataTransfer?.files || []).find((f) => f.type.startsWith("image/"));
  if (file) {
    loadImageBlob(file, file.name);
  } else {
    showToast("请拖入图片文件（PNG / JPG / WebP）", "warn");
  }
});

// Canvas & Quad action buttons
dom.btnAddQuad.addEventListener("click", () => quadEditor.addDefaultQuad());
dom.btnAutoDetect.addEventListener("click", () => runAutoDetect({ autoRecognize: true }));
dom.btnRecognizeAll.addEventListener("click", () => recognizeLines(null, state.selectedFont));

dom.chkMicroEnhance.addEventListener("change", () => {
  quadEditor.microEnhance = dom.chkMicroEnhance.checked;
  for (const ln of state.lines) {
    if (ln.strip?.rawHeight < 14) latticeUI.updateLineStripPreview(ln.id, quadEditor.rectifyQuad(ln.id));
  }
});

dom.btnSplitLines.addEventListener("click", async () => {
  const id = quadEditor.selectedId;
  if (!id || state.busy) return;
  const strip = quadEditor.rectifyQuad(id, { forSplit: true });
  if (!strip) return;
  const bands = detectHorizontalLineBandsRGBA(strip.rgba, strip.width, strip.height);
  if (bands.length < 2) {
    showToast("未找到分隔清晰的多行文字，请调整选框", "warn");
    return;
  }
  const children = quadEditor.splitQuadIntoLines(id, bands);
  showToast(`已拆分为 ${children.length} 行`, "ok");
  if (state.workerReady) await recognizeLines(children.map(q => q.id), state.selectedFont);
});

dom.btnRectReset.addEventListener("click", () => {
  if (quadEditor.selectedId) quadEditor.resetQuadToRect(quadEditor.selectedId);
});
dom.btnClearQuads.addEventListener("click", () => quadEditor.clearQuads());
dom.btnZoomIn.addEventListener("click", () => quadEditor.zoomBy(1.25));
dom.btnZoomOut.addEventListener("click", () => quadEditor.zoomBy(1 / 1.25));
dom.btnZoomFit.addEventListener("click", () => quadEditor.fitToView());

// Export buttons
dom.btnCopyText.addEventListener("click", () => {
  copyTextWithFeedback(latticeUI.exportPlainText(), dom.btnCopyText);
});
dom.btnCopyMd.addEventListener("click", () => {
  copyTextWithFeedback(latticeUI.exportMarkdownTable(), dom.btnCopyMd);
});
dom.btnExportJson.addEventListener("click", () => {
  const payload = latticeUI.exportLatticeJSON(state.imageMeta || {});
  const json = JSON.stringify(payload, null, 2);
  const blob = new Blob([json], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const baseName = (state.imageMeta?.name || "wuwa-ocr").replace(/\.[^.]+$/, "");
  a.href = url;
  a.download = `${baseName}-lattice.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast("已导出 Character Lattice JSON", "ok");
});

// Settings popover toggle & global outside-click dismissal
if (dom.btnSettingsToggle && dom.settingsPopover) {
  dom.btnSettingsToggle.addEventListener("click", (e) => {
    e.stopPropagation();
    const nextHidden = !dom.settingsPopover.hidden;
    if (!nextHidden) latticeUI.closePopover();
    dom.settingsPopover.hidden = nextHidden;
    dom.btnSettingsToggle.setAttribute("aria-expanded", String(!nextHidden));
  });
}

document.addEventListener("pointerdown", (e) => {
  if (dom.settingsPopover && !dom.settingsPopover.hidden) {
    if (!dom.settingsPopover.contains(e.target) && !dom.btnSettingsToggle?.contains(e.target)) {
      dom.settingsPopover.hidden = true;
      dom.btnSettingsToggle?.setAttribute("aria-expanded", "false");
    }
  }
  const openMenu = document.querySelector(".font-more-menu:not([hidden])");
  if (openMenu && !openMenu.parentElement?.contains(e.target)) {
    openMenu.hidden = true;
    openMenu.parentElement?.querySelector(".font-more-btn")?.setAttribute("aria-expanded", "false");
  }
});

// Model mirror settings & Cache controls
dom.btnMirrorToggle.addEventListener("click", () => {
  dom.mirrorPanel.hidden = !dom.mirrorPanel.hidden;
  if (!dom.mirrorPanel.hidden && !dom.mirrorInput.value) {
    try {
      dom.mirrorInput.value = urlOpts.modelsParam || localStorage.getItem(STORAGE_KEY_CUSTOM_MODELS) || "";
    } catch {
      dom.mirrorInput.value = urlOpts.modelsParam || "";
    }
  }
  scheduleIframeHeightPost();
});

dom.btnMirrorApply.addEventListener("click", () => {
  const val = dom.mirrorInput.value.trim();
  try {
    if (val) localStorage.setItem(STORAGE_KEY_CUSTOM_MODELS, val);
    else localStorage.removeItem(STORAGE_KEY_CUSTOM_MODELS);
  } catch {
    // Ignore storage quota / sandbox restrictions in third-party iframes
  }
  dom.mirrorPanel.hidden = true;
  initWorker(val);
});

dom.btnMirrorReset.addEventListener("click", () => {
  dom.mirrorInput.value = "";
  try {
    localStorage.removeItem(STORAGE_KEY_CUSTOM_MODELS);
  } catch {}
  dom.mirrorPanel.hidden = true;
  initWorker("");
});

dom.btnRetryInit.addEventListener("click", () => initWorker());

dom.btnClearCache.addEventListener("click", async () => {
  if (state.busy) return;
  try {
    const res = await workerClient.request("clearCache");
    updateCacheSummaryUI(res.summary);
    showToast("已清空浏览器 IndexedDB 模型缓存", "ok");
  } catch (err) {
    showToast(`清空缓存失败：${err?.message || err}`, "error");
  }
});

// Reference drawer toggle
dom.btnToggleRef.addEventListener("click", () => {
  const nextHidden = !dom.refDrawer.hidden;
  dom.refDrawer.hidden = nextHidden;
  dom.btnToggleRef.setAttribute("aria-expanded", String(!nextHidden));
  scheduleIframeHeightPost();
});

// Keyboard shortcuts
window.addEventListener("keydown", (e) => {
  const tag = e.target?.tagName?.toLowerCase();
  const isTyping = tag === "input" || tag === "textarea" || tag === "select" || e.target?.isContentEditable;

  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    recognizeLines(null, state.selectedFont);
    return;
  }
  if (isTyping) return;

  if ((e.key === "Delete" || e.key === "Backspace") && quadEditor.selectedId) {
    e.preventDefault();
    quadEditor.removeSelectedQuad();
  } else if (e.key === "=" || e.key === "+") {
    quadEditor.zoomBy(1.2);
  } else if (e.key === "-") {
    quadEditor.zoomBy(1 / 1.2);
  } else if (e.key === "0") {
    quadEditor.fitToView();
  }
});

// ---------------------------------------------------------------------------
// 9. Unified Light / Dark Theme Controller (HuijiWiki Sync + Manual Toggle)
// ---------------------------------------------------------------------------

let wikiHostTheme = ""; // live theme pushed by parent HuijiWiki via postMessage or same-origin DOM
let activeThemePref = document.documentElement.dataset.themePref || urlOpts.themeParam || "auto";

function detectSameOriginParentTheme() {
  try {
    if (!window.parent || window.parent === window) return "";
    const pRoot = window.parent.document.documentElement;
    const pBody = window.parent.document.body;
    const cls = `${pRoot?.className || ""} ${pBody?.className || ""}`;
    const dt = (pRoot?.getAttribute("data-theme") || pRoot?.getAttribute("data-bs-theme") || "").toLowerCase();
    if (dt === "dark" || dt === "night" || /\b(skin-theme-clientpref-night|theme-dark|huiji-dark|dark-mode|dark)\b/i.test(cls)) {
      return "dark";
    }
    if (dt === "light" || dt === "day" || /\b(skin-theme-clientpref-day|theme-light|light-mode)\b/i.test(cls)) {
      return "light";
    }
  } catch {
    // Cross-origin parent iframe: rely on ?theme= or postMessage
  }
  return "";
}

function resolveEffectiveTheme(pref) {
  if (pref === "dark" || pref === "light") return pref;
  if (wikiHostTheme === "dark" || wikiHostTheme === "light") return wikiHostTheme;
  const sameOrigin = detectSameOriginParentTheme();
  if (sameOrigin) return sameOrigin;
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyThemePreference(pref, { persist = false } = {}) {
  const nextPref = normalizeThemeValue(pref) || "auto";
  activeThemePref = nextPref;
  if (persist) {
    try {
      if (nextPref === "auto") localStorage.removeItem(STORAGE_KEY_THEME);
      else localStorage.setItem(STORAGE_KEY_THEME, nextPref);
    } catch {}
  }

  const resolved = resolveEffectiveTheme(nextPref);
  const root = document.documentElement;
  root.dataset.themePref = nextPref;
  root.dataset.theme = resolved;
  root.style.colorScheme = resolved;

  if (dom.btnThemeToggle) {
    const nextLabel = resolved === "dark" ? "切换到浅色模式" : "切换到深色模式";
    dom.btnThemeToggle.title = nextLabel;
    dom.btnThemeToggle.setAttribute("aria-label", nextLabel);
  }
  if (dom.themeSegGroup) {
    dom.themeSegGroup.querySelectorAll(".theme-seg-btn").forEach((btn) => {
      const isAct = btn.dataset.themeChoice === nextPref;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-checked", String(isAct));
    });
  }

  quadEditor.setTheme(resolved);
  latticeUI.setTheme(resolved);
}

if (dom.btnThemeToggle) {
  dom.btnThemeToggle.addEventListener("click", () => {
    const current = document.documentElement.dataset.theme === "dark" ? "dark" : "light";
    applyThemePreference(current === "dark" ? "light" : "dark", { persist: true });
  });
}

if (dom.themeSegGroup) {
  dom.themeSegGroup.querySelectorAll(".theme-seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyThemePreference(btn.dataset.themeChoice || "auto", { persist: true });
    });
  });
}

if (dom.popoverBackdrop) {
  dom.popoverBackdrop.addEventListener("click", () => latticeUI.closePopover());
}

// System prefers-color-scheme live sync
const darkMql = window.matchMedia?.("(prefers-color-scheme: dark)");
if (darkMql?.addEventListener) {
  darkMql.addEventListener("change", () => {
    if (activeThemePref === "auto") applyThemePreference("auto", { persist: false });
  });
}

// HuijiWiki parent iframe postMessage theme sync:
// parent.postMessage({ type: "wuwa-ocr-theme", theme: "dark" | "light" | "auto" }, "*")
window.addEventListener("message", (event) => {
  const data = event?.data;
  if (!data || typeof data !== "object") return;
  if (data.type === "wuwa-ocr-theme" || data.type === "huiji-theme" || data.type === "theme-change") {
    const incoming = normalizeThemeValue(data.theme ?? data.mode);
    if (!incoming) return;
    if (incoming === "dark" || incoming === "light") {
      wikiHostTheme = incoming;
      applyThemePreference("auto", { persist: false });
    } else {
      wikiHostTheme = "";
      applyThemePreference("auto", { persist: false });
    }
  }
});

// Same-origin Wiki parent class/attribute mutation observer (live sync without reload)
try {
  if (window.parent && window.parent !== window && typeof MutationObserver !== "undefined") {
    const parentObs = new MutationObserver(() => {
      if (activeThemePref === "auto") applyThemePreference("auto", { persist: false });
    });
    parentObs.observe(window.parent.document.documentElement, {
      attributes: true,
      attributeFilter: ["class", "data-theme", "data-bs-theme"],
    });
  }
} catch {}

// ---------------------------------------------------------------------------
// 10. HuijiWiki `?embed=1` Auto-Height `postMessage` Sync
// ---------------------------------------------------------------------------

let heightRafId = 0;
let lastPostedHeight = 0;

function postIframeHeightNow() {
  heightRafId = 0;
  if (window.parent === window && !urlOpts.isEmbed) return;
  const h = Math.ceil(
    Math.max(
      dom.appShell.getBoundingClientRect().height,
      document.documentElement.scrollHeight
    )
  );
  if (Math.abs(h - lastPostedHeight) < 2) return;
  lastPostedHeight = h;
  try {
    window.parent.postMessage({ type: "wuwa-ocr-height", height: h }, "*");
  } catch {
    // Ignore cross-origin messaging errors
  }
}

function scheduleIframeHeightPost() {
  if (window.parent === window && !urlOpts.isEmbed) return;
  if (heightRafId) return;
  heightRafId = requestAnimationFrame(postIframeHeightNow);
}

if (window.parent !== window || urlOpts.isEmbed) {
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => scheduleIframeHeightPost());
    ro.observe(dom.appShell);
  }
  window.addEventListener("resize", scheduleIframeHeightPost);
}

// ---------------------------------------------------------------------------
// 11. Boot Sequence
// ---------------------------------------------------------------------------

applyThemePreference(activeThemePref, { persist: false });
populateReferenceDrawer();
renderFontSelectorBar();
updateActionButtonStates();
initWorker().then(() => {
  if (urlOpts.sampleParam) {
    const resolvedSample = resolveFontParam(urlOpts.sampleParam);
    loadSyntheticSample(resolvedSample === "auto" ? "federation" : resolvedSample);
  }
  scheduleIframeHeightPost();
});
