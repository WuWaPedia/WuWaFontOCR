/**
 * Interactive Character Lattice & Reverse-TTF Verification UI.
 *
 * Features:
 *  - Per-character confidence heat-coloring (emerald >=0.90, amber 0.55..0.90, red <0.55)
 *  - OOD / normal-UI safety warning banner when `wuwa_prob < 0.50`
 *  - Dual-Track Visual Alignment Strip: rectified original crop stacked directly above
 *    live Reverse-TTF rendering of the current edited translation
 *  - Synchronized hover highlight between character tiles and `x_span` on the crop strip
 *  - Click-to-open Top-3 Disambiguation Popover with magnified single-char crop,
 *    WuWa @font-face glyph + reality char + probability %, and manual edit controls
 *  - One-click copy plain text, Markdown table, and JSON Character Lattice export
 */

import {
  FONTS,
  FONT_UI_ORDER,
  LATTICE_SCHEMA_VERSION,
  WIKI_LINKS,
  formatTextForReverseTTF,
  getFontDisplayName,
} from "./font-meta.js";
import { rotateRGBA180 } from "./geometry.js?v=4";

// Canvas-based HiDPI WuWa TTF glyph rendering — 100% immune to browser/extension CSS font overrides!
const _loadedFontFamilies = new Set();

function ensureWuWaFont(cssFamily, fontSize, sampleText) {
  if (_loadedFontFamilies.has(cssFamily) || typeof document === "undefined" || !document.fonts?.load) {
    return null;
  }
  return document.fonts
    .load(`400 ${fontSize}px "${cssFamily}"`, sampleText || "W0")
    .then(() => {
      _loadedFontFamilies.add(cssFamily);
    })
    .catch(() => {});
}

function drawTtfLineCanvas(canvas, text, fontId, { fontSize = 28, letterSpacing = 2, color = "#eef1f6", alignment = null } = {}) {
  if (!canvas) return;
  const fontMeta = FONTS[fontId] || FONTS.federation;
  const cssFamily = fontMeta.cssFamily;
  const rendered = formatTextForReverseTTF(fontId, text || "");
  if (!rendered) {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;

  const paint = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ctx = canvas.getContext("2d");
    const fontStr = `400 ${fontSize}px "${cssFamily}"`;
    ctx.font = fontStr;

    const glyphs = Array.from(rendered);
    const widths = glyphs.map((ch) => {
      if (ch === " ") return Math.max(fontSize * 0.42, ctx.measureText(" ").width);
      return Math.max(4, ctx.measureText(ch).width);
    });
    const padX = 4;
    const totalTrack = Math.max(0, glyphs.length - 1) * letterSpacing;
    // Follow the horizontal candidate's CTC anchors until the user changes tracking
    // or edits the text length. Both proof rows share the same responsive width.
    const aligned = alignment && letterSpacing === 2 && alignment.chars.length === glyphs.length
      && alignment.chars.every(c => c.x_span);
    const cssW = aligned
      ? alignment.width
      : Math.max(24, Math.ceil(widths.reduce((a, b) => a + b, 0) + totalTrack + padX * 2));
    const cssH = Math.max(32, Math.ceil(fontSize * 1.38));

    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    ctx.font = fontStr;
    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";

    let x = padX;
    const midY = cssH * 0.52;
    for (let i = 0; i < glyphs.length; i++) {
      if (glyphs[i] !== " ") {
        if (aligned) {
          const [left, right] = alignment.chars[i].x_span;
          x = ((left + right + 1) * cssW / alignment.stripWidth - widths[i]) / 2;
        }
        ctx.fillText(glyphs[i], x, midY);
      }
      x += widths[i] + letterSpacing;
    }
    ctx.restore();
  };

  paint();
  const wait = ensureWuWaFont(cssFamily, fontSize, rendered);
  if (wait) wait.then(paint);
}

function drawTtfGlyphCanvas(canvas, rawText, fontId, { cssW = 26, cssH = 20, fontSize = 16, color = "#eef1f6" } = {}) {
  if (!canvas) return;
  const fontMeta = FONTS[fontId] || FONTS.federation;
  const cssFamily = fontMeta.cssFamily;
  const rendered = formatTextForReverseTTF(fontId, rawText || "");

  const paint = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const ctx = canvas.getContext("2d");
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    if (!rendered || !rendered.trim()) {
      ctx.restore();
      return;
    }

    let size = fontSize;
    ctx.font = `400 ${size}px "${cssFamily}"`;
    const measured = ctx.measureText(rendered).width;
    if (measured > cssW - 4 && measured > 0) {
      size = Math.max(9, Math.floor(size * ((cssW - 4) / measured)));
      ctx.font = `400 ${size}px "${cssFamily}"`;
    }
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(rendered, cssW * 0.5, cssH * 0.53);
    ctx.restore();
  };

  paint();
  const wait = ensureWuWaFont(cssFamily, fontSize, rendered || "W");
  if (wait) wait.then(paint);
}

function resolveCssColor(varName, fallback) {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  return v || fallback;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function confClass(prob, isSpace) {
  if (isSpace) return "is-space";
  if (prob >= 0.90) return "conf-high";
  if (prob >= 0.55) return "conf-mid";
  return "conf-low";
}

function statusBadgeMeta(status, wuwaProb) {
  if (wuwaProb != null && wuwaProb < 0.50) {
    return { cls: "badge-fail", text: "疑似非对照文字" };
  }
  if (status === "OK") return { cls: "badge-ok", text: "高置信" };
  if (status === "CHECK") return { cls: "badge-check", text: "待复核" };
  if (status === "FAIL") return { cls: "badge-fail", text: "低置信" };
  return { cls: "badge-pending", text: "待识别" };
}

export class LatticeUI {
  /**
   * @param {HTMLElement} container
   * @param {HTMLElement} popoverEl
   * @param {object} callbacks
   */
  constructor(container, popoverEl, callbacks = {}) {
    this.container = container;
    this.popover = popoverEl;
    this.callbacks = callbacks;

    /** @type {Array<object>} */
    this.lines = [];
    this.selectedLineId = null;
    this.activePopover = null; // { lineId, charIdx, anchorEl }

    // Reverse-TTF visual verification controls (auto-follows active Light/Dark theme unless toggled)
    this.theme = document.documentElement?.dataset?.theme === "dark" ? "dark" : "light";
    this.ttfFontSize = 28;
    this.ttfLetterSpacing = 2;
    this.ttfLightBg = this.theme !== "dark";
    this.ttfBgUserToggled = false;
    this.showTtfControls = false;
    this.backdropEl = document.getElementById("popover-backdrop");

    this._bindGlobalClose();
  }

  setTheme(theme) {
    this.theme = theme === "dark" ? "dark" : "light";
    if (!this.ttfBgUserToggled) {
      this.ttfLightBg = this.theme !== "dark";
    }
    this._syncTtfStyleAcrossCards();
    this._redrawAllCharGlyphCanvases();
  }

  _getReverseStripInkColor() {
    return this.ttfLightBg
      ? resolveCssColor("--ttf-light-ink", "#18181b")
      : resolveCssColor("--ttf-dark-ink", "#eef1f6");
  }

  _getCharGlyphInkColor(prob) {
    if (prob < 0.55) return resolveCssColor("--danger", "#dc2626");
    if (prob < 0.90) return resolveCssColor("--warn-ink", "#92400e");
    return resolveCssColor("--ink-1", this.theme === "dark" ? "#eef1f6" : "#18181b");
  }

  _redrawAllCharGlyphCanvases() {
    for (const card of this.container.querySelectorAll(".line-card")) {
      const ln = this.getLine(card.dataset.lineId);
      if (!ln) continue;
      const fontId = ln.font || "federation";
      card.querySelectorAll(".char-ttf-canvas").forEach((cv) => {
        const ch = cv.dataset.glyphChar || "";
        const prob = Number(cv.dataset.glyphProb ?? 1);
        drawTtfGlyphCanvas(cv, ch, fontId, {
          cssW: 24,
          cssH: 20,
          fontSize: 16,
          color: this._getCharGlyphInkColor(prob),
        });
      });
    }
  }

  _bindGlobalClose() {
    document.addEventListener("pointerdown", (e) => {
      if (!this.activePopover) return;
      if (this.popover.contains(e.target)) return;
      if (e.target.closest?.(".char-tile") || e.target.closest?.(".rect-strip-canvas")) return;
      this.closePopover();
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.activePopover) {
        this.closePopover();
      }
    });
  }

  setLines(lines, selectedLineId = null) {
    this.lines = lines;
    if (selectedLineId !== undefined && selectedLineId !== null) {
      this.selectedLineId = selectedLineId;
    }
    this.closePopover();
    this.render();
  }

  selectLine(lineId) {
    this.selectedLineId = lineId;
    for (const card of this.container.querySelectorAll(".line-card")) {
      const isSel = card.dataset.lineId === lineId;
      card.classList.toggle("is-selected", isSel);
      card.classList.toggle("is-collapsed", this.lines.length >= 3 && !isSel);
    }
  }

  getLine(lineId) {
    return this.lines.find((l) => l.id === lineId) || null;
  }

  /**
   * Re-render a single line's rectified strip without recreating the entire list (used during corner drag).
   */
  updateLineStripPreview(lineId, strip) {
    const ln = this.getLine(lineId);
    if (!ln) return;
    ln.strip = strip;
    const canvas = this.container.querySelector(`.line-card[data-line-id="${lineId}"] .rect-strip-canvas`);
    if (canvas) {
      this._drawRectifiedStrip(canvas, ln, -1);
    }
  }

  render() {
    if (!this.lines.length) {
      this.container.innerHTML = `
        <div class="empty-lattice">
          <div class="empty-glyphs wuwa-glyph-federation" aria-hidden="true">WUTHERING</div>
          <h3>等待图像与选框</h3>
          <p>粘贴游戏截图（<kbd>Ctrl+V</kbd>）、拖放图片或上传文件后，可自动检测文本框或直接拖拽 4 点透视选框，实时查看矫正原图、逐字置信晶格与反向 TTF 对照。</p>
        </div>
      `;
      return;
    }

    this.container.innerHTML = "";
    this.lines.forEach((ln, idx) => {
      const card = this._buildLineCard(ln, idx);
      this.container.appendChild(card);
    });
  }

  _getDisplayStripRGBA(ln) {
    if (!ln.strip?.rgba) return null;
    if (ln.rotated_180) {
      return rotateRGBA180(ln.strip.rgba, ln.strip.width, ln.strip.height);
    }
    return ln.strip.rgba;
  }

  _drawRectifiedStrip(canvas, ln, highlightCharIdx = -1) {
    const strip = ln.strip;
    if (!strip?.rgba) return;
    const w = strip.width;
    const h = strip.height;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const rgba = this._getDisplayStripRGBA(ln);
    const imgData = new ImageData(new Uint8ClampedArray(rgba), w, h);
    ctx.putImageData(imgData, 0, 0);

    // Draw subtle character x_span boxes for low-confidence chars and hovered char
    const chars = ln.chars || [];
    chars.forEach((ch, idx) => {
      if (ch.is_space || !ch.x_span) return;
      const [x0, x1] = ch.x_span;
      const bw = Math.max(2, x1 - x0 + 1);
      const isHighlight = idx === highlightCharIdx;
      if (!isHighlight && ch.prob >= 0.90) return;

      ctx.save();
      if (isHighlight) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.26)";
        ctx.fillRect(x0, 0, bw, h);
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.strokeRect(x0 + 1, 1, Math.max(1, bw - 2), h - 2);
      } else {
        ctx.strokeStyle = ch.prob < 0.55 ? "rgba(220, 38, 38, 0.85)" : "rgba(217, 119, 6, 0.78)";
        ctx.lineWidth = 1.25;
        ctx.strokeRect(x0 + 0.5, 1, Math.max(1, bw - 1), h - 2);
      }
      ctx.restore();
    });
  }

  _buildLineCard(ln, idx) {
    const isSel = ln.id === this.selectedLineId;
    const isCollapsed = this.lines.length >= 3 && !isSel;
    const card = document.createElement("article");
    card.className = `line-card${isSel ? " is-selected" : ""}${isCollapsed ? " is-collapsed" : ""}`;
    card.dataset.lineId = ln.id;
    card.classList.toggle("is-vertical", Boolean(ln.vertical_mode));

    const fontId = ln.font || "federation";
    const fontMeta = FONTS[fontId] || FONTS.federation;
    const badge = statusBadgeMeta(ln.status, ln.wuwa_prob);
    const currentText = ln.editedText ?? ln.text ?? "";
    const isRecognized = Boolean(ln.recognized);
    const fontProbVal = ln.font_probs?.[fontId];
    const fontProbPct = fontProbVal != null ? `${Math.round(fontProbVal * 100)}%` : "";
    const showOodWarn = isRecognized && ln.wuwa_prob != null && ln.wuwa_prob < 0.50;
    const lowConfCount = (ln.chars || []).filter((c) => !c.is_space && c.prob < 0.90).length;

    const fontOptionsHtml = FONT_UI_ORDER.map((fid) => {
      const m = FONTS[fid];
      return `<option value="${fid}"${fid === fontId ? " selected" : ""}>${escapeHtml(m.shortName)}</option>`;
    }).join("");

    const summaryHint = showOodWarn
      ? "疑似非对照"
      : lowConfCount > 0
        ? `${lowConfCount} 位待核`
        : isRecognized
          ? `${fontProbPct || "OK"}`
          : "待识别";

    card.innerHTML = `
      <header class="line-card-header">
        <div class="line-header-left">
          <span class="line-index-tag">${String(idx + 1).padStart(2, "0")}</span>
          <input type="text" class="translation-input" value="${escapeHtml(currentText)}"
                 placeholder="输入或识别译文..." aria-label="第 ${idx + 1} 行译文">
        </div>
        <div class="line-header-right">
          <span class="status-badge ${badge.cls}" title="${escapeHtml(badge.text)}">${escapeHtml(summaryHint)}</span>
          <button type="button" class="btn-icon-text" data-action="copy-line" title="复制此行译文">复制</button>
        </div>
      </header>

      <div class="line-detail-body">
        ${showOodWarn ? `
          <div class="ood-warning" role="alert">
            <strong>疑似普通 UI 或未破译伪文字</strong>（<code>wuwa_prob = ${ln.wuwa_prob.toFixed(2)}</code>），请勿强行猜测，可对照 <a href="${WIKI_LINKS.mappingPage}" target="_blank" rel="noopener">《鸣潮百科》对照表</a>。
          </div>
        ` : ""}

        <div class="proof-tray">
          <div class="proof-row">
            <div class="rect-strip-wrap">
              <canvas class="rect-strip-canvas" aria-label="透视矫正原图切条"></canvas>
            </div>
            <span class="proof-row-tag">原图</span>
          </div>
          <div class="proof-divider"></div>
          <div class="proof-row">
            <div class="reverse-ttf-strip ${this.ttfLightBg ? "is-light" : ""}">
              <canvas class="reverse-ttf-canvas" aria-label="反向 TTF 字形对照"></canvas>
              <span class="ttf-placeholder" ${currentText ? "hidden" : ""}>反向 TTF 实时对照区</span>
            </div>
            <span class="proof-row-tag proof-ttf-tag">${escapeHtml(fontMeta.shortName)} TTF</span>
          </div>
          <div class="ttf-controls-drawer" ${this.showTtfControls ? "" : "hidden"}>
            <label>字号 <input type="range" class="ttf-size-range" min="18" max="44" step="1" value="${this.ttfFontSize}"></label>
            <label>字距 <input type="range" class="ttf-track-range" min="-2" max="14" step="0.5" value="${this.ttfLetterSpacing}"></label>
            <button type="button" class="btn-micro" data-action="toggle-ttf-bg">${this.ttfLightBg ? "深底" : "浅底"}</button>
          </div>
        </div>

        <div class="char-lattice-row" aria-label="逐字置信晶格"></div>

        <div class="line-meta-bar">
          <div class="line-meta-left">
            <select class="line-font-select" aria-label="切换此行对照字体">${fontOptionsHtml}</select>
            ${ln.vertical_mode ? `<span class="meta-tag">${ln.vertical_mode === "stacked" ? "竖排" : "90°"}</span>` : ""}
            ${ln.rotated_180 ? `<span class="meta-tag">180°</span>` : ""}
            ${ln.dual_run ? `<span class="meta-tag">Top-2</span>` : ""}
          </div>
          <div class="line-meta-actions">
            <button type="button" class="btn-quiet" data-action="toggle-ttf-controls">字形调节</button>
            <button type="button" class="btn-quiet" data-action="rec-line" title="用当前字体重新识别此行">重识</button>
            <button type="button" class="btn-quiet" data-action="flip-line" title="旋转选框 180°">翻转</button>
            <button type="button" class="btn-quiet btn-quiet-danger" data-action="del-line" title="删除此选框">删除</button>
          </div>
        </div>
      </div>
    `;

    // Select line on card interaction
    card.addEventListener("pointerdown", () => {
      if (this.selectedLineId !== ln.id) {
        this.selectLine(ln.id);
        if (this.callbacks.onSelectLine) this.callbacks.onSelectLine(ln.id);
      }
    });

    // Draw rectified strip & bind click-to-popover on crop image
    const stripCanvas = card.querySelector(".rect-strip-canvas");
    this._drawRectifiedStrip(stripCanvas, ln, -1);
    stripCanvas.addEventListener("click", (e) => {
      if (!ln.chars?.length || !ln.strip) return;
      const rect = stripCanvas.getBoundingClientRect();
      const clickX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * ln.strip.width;
      let bestIdx = -1;
      let bestDist = Infinity;
      ln.chars.forEach((c, cIdx) => {
        if (c.is_space || !c.x_span) return;
        const mid = (c.x_span[0] + c.x_span[1]) * 0.5;
        const dist = clickX >= c.x_span[0] && clickX <= c.x_span[1] ? 0 : Math.abs(clickX - mid);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = cIdx;
        }
      });
      if (bestIdx >= 0) {
        const tile = card.querySelector(`.char-tile[data-char-idx="${bestIdx}"]`);
        this.openPopover(ln.id, bestIdx, tile || stripCanvas);
      }
    });

    // Render CSS-immune HiDPI Reverse-TTF strip + confidence-colored character tiles
    this._refreshReverseTTF(card, ln);
    const latticeRow = card.querySelector(".char-lattice-row");
    this._renderCharTiles(latticeRow, ln, stripCanvas);

    // Font dropdown change -> live update Reverse-TTF, per-char TTF tiles & notify app
    const fontSel = card.querySelector(".line-font-select");
    fontSel.addEventListener("change", () => {
      ln.font = fontSel.value;
      ln.font_name = getFontDisplayName(fontSel.value);
      this._refreshReverseTTF(card, ln);
      this._renderCharTiles(latticeRow, ln, stripCanvas);
      if (this.callbacks.onLineFontChanged) this.callbacks.onLineFontChanged(ln.id, ln.font);
    });

    // Reverse-TTF micro-sliders
    const sizeRange = card.querySelector(".ttf-size-range");
    const trackRange = card.querySelector(".ttf-track-range");
    sizeRange.addEventListener("input", () => {
      this.ttfFontSize = Number(sizeRange.value);
      this._syncTtfStyleAcrossCards();
    });
    trackRange.addEventListener("input", () => {
      this.ttfLetterSpacing = Number(trackRange.value);
      this._syncTtfStyleAcrossCards();
    });

    // Editable translation input (2-way live Reverse-TTF sync)
    const input = card.querySelector(".translation-input");
    input.addEventListener("input", () => {
      ln.editedText = input.value;
      this._syncEditedTextToChars(ln, input.value);
      this._refreshReverseTTF(card, ln);
      this._renderCharTiles(latticeRow, ln, stripCanvas);
      if (this.callbacks.onLineTextEdited) this.callbacks.onLineTextEdited(ln.id, ln.editedText);
    });

    // Action buttons
    card.querySelectorAll("[data-action]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const act = btn.dataset.action;
        if (act === "toggle-ttf-controls") {
          this.showTtfControls = !this.showTtfControls;
          this.container.querySelectorAll(".ttf-controls-drawer").forEach((el) => {
            el.hidden = !this.showTtfControls;
          });
        } else if (act === "toggle-ttf-bg") {
          this.ttfBgUserToggled = true;
          this.ttfLightBg = !this.ttfLightBg;
          this._syncTtfStyleAcrossCards();
        } else if (act === "copy-line") {
          this._copyToClipboard(ln.editedText ?? ln.text ?? "", btn);
        } else if (act === "rec-line" && this.callbacks.onRecognizeSingle) {
          this.callbacks.onRecognizeSingle(ln.id, ln.font);
        } else if (act === "flip-line" && this.callbacks.onFlipLine) {
          this.callbacks.onFlipLine(ln.id);
        } else if (act === "del-line" && this.callbacks.onDeleteLine) {
          this.callbacks.onDeleteLine(ln.id);
        }
      });
    });

    return card;
  }

  _syncTtfStyleAcrossCards() {
    this.container.querySelectorAll(".line-card").forEach((card) => {
      const strip = card.querySelector(".reverse-ttf-strip");
      if (strip) strip.classList.toggle("is-light", this.ttfLightBg);
      const ln = this.getLine(card.dataset.lineId);
      if (ln) this._refreshReverseTTF(card, ln);
    });
    this.container.querySelectorAll(".ttf-size-range").forEach((el) => { el.value = String(this.ttfFontSize); });
    this.container.querySelectorAll(".ttf-track-range").forEach((el) => { el.value = String(this.ttfLetterSpacing); });
    this.container.querySelectorAll('[data-action="toggle-ttf-bg"]').forEach((el) => {
      el.textContent = this.ttfLightBg ? "深底" : "浅底";
    });
  }

  _refreshReverseTTF(card, ln) {
    const strip = card.querySelector(".reverse-ttf-strip");
    if (!strip) return;
    const fontId = ln.font || "federation";
    const fontMeta = FONTS[fontId] || FONTS.federation;
    const txt = ln.editedText ?? ln.text ?? "";
    const tag = card.querySelector(".proof-ttf-tag");
    if (tag) tag.textContent = `${fontMeta.shortName} TTF`;

    const canvas = strip.querySelector(".reverse-ttf-canvas");
    const placeholder = strip.querySelector(".ttf-placeholder");
    const rendered = formatTextForReverseTTF(fontId, txt);
    if (rendered && canvas) {
      if (placeholder) placeholder.hidden = true;
      drawTtfLineCanvas(canvas, rendered, fontId, {
        fontSize: this.ttfFontSize,
        letterSpacing: this.ttfLetterSpacing,
        alignment: ln.vertical_mode && ln.strip ? {
          chars: ln.chars,
          stripWidth: ln.strip.width,
          width: ln.strip.width * Math.min(1, 44 / ln.strip.height),
        } : null,
        color: this._getReverseStripInkColor(),
      });
    } else {
      if (canvas) canvas.hidden = true;
      if (placeholder) placeholder.hidden = false;
    }
  }

  /**
   * Keep character lattice tiles aligned when the user types directly into the text input.
   */
  _syncEditedTextToChars(ln, newText) {
    if (!ln.chars?.length) return;
    const glyphs = Array.from(newText);
    if (glyphs.length === ln.chars.length) {
      glyphs.forEach((ch, i) => {
        if (ln.chars[i].ch !== ch) {
          ln.chars[i].ch = ch;
          ln.chars[i].label = ch;
          ln.chars[i].is_space = ch === " ";
          ln.chars[i].edited = true;
        }
      });
    }
  }

  _renderCharTiles(rowEl, ln, stripCanvas) {
    rowEl.innerHTML = "";
    const chars = ln.chars || [];
    if (!chars.length) {
      rowEl.innerHTML = `<span class="lattice-empty-hint">${ln.recognized ? "未解码出字符，可直接在上方手动输入并通过反向 TTF 对照" : "点击「识别」生成逐字置信晶格"}</span>`;
      return;
    }

    const fontId = ln.font || "federation";
    const fontMeta = FONTS[fontId] || FONTS.federation;

    chars.forEach((c, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `char-tile ${confClass(c.prob, c.is_space)}${c.edited ? " is-edited" : ""}`;
      btn.dataset.charIdx = String(idx);
      btn.title = c.is_space
        ? "空格（点击可替换或删除）"
        : `第 ${c.pos} 字: ${c.ch} (${Math.round(c.prob * 100)}%) — 点击对比 Top-3 候选`;

      const displayCh = c.is_space ? "␣" : c.ch;
      const pct = c.is_space ? "" : `${Math.round(c.prob * 100)}`;
      if (c.is_space) {
        btn.innerHTML = `<span class="char-glyph-val">${escapeHtml(displayCh)}</span>`;
      } else {
        btn.innerHTML = `
          <canvas class="char-ttf-canvas" aria-hidden="true"></canvas>
          <span class="char-glyph-val">${escapeHtml(displayCh)}</span>
          <span class="char-prob-val">${pct}</span>
        `;
        const glyphCv = btn.querySelector(".char-ttf-canvas");
        glyphCv.dataset.glyphChar = c.ch;
        glyphCv.dataset.glyphProb = String(c.prob);
        drawTtfGlyphCanvas(glyphCv, c.ch, fontId, {
          cssW: 24,
          cssH: 20,
          fontSize: 16,
          color: this._getCharGlyphInkColor(c.prob),
        });
      }

      btn.addEventListener("mouseenter", () => this._drawRectifiedStrip(stripCanvas, ln, idx));
      btn.addEventListener("mouseleave", () => this._drawRectifiedStrip(stripCanvas, ln, -1));
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this.openPopover(ln.id, idx, btn);
      });
      rowEl.appendChild(btn);
    });
  }

  // ---- Top-3 Disambiguation Popover ----
  openPopover(lineId, charIdx, anchorEl) {
    const ln = this.getLine(lineId);
    if (!ln || !ln.chars?.[charIdx]) return;
    const chObj = ln.chars[charIdx];
    const fontId = ln.font || "federation";
    const fontMeta = FONTS[fontId] || FONTS.federation;
    const top3 = (chObj.top3 || []).slice(0, 3);

    this.activePopover = { lineId, charIdx, anchorEl };

    const top3Html = top3.map((cand, i) => {
      const pct = Math.round((cand.prob || 0) * 100);
      const isCurr = cand.ch === chObj.ch;
      return `
        <button type="button" class="pop-cand-btn${isCurr ? " is-current" : ""}" data-pick-ch="${escapeHtml(cand.ch)}">
          <span class="pop-cand-rank">#${i + 1}</span>
          <span class="pop-cand-wuwa"><canvas class="pop-cand-canvas" data-cand-ch="${escapeHtml(cand.ch)}" aria-hidden="true"></canvas></span>
          <span class="pop-cand-real">${escapeHtml(cand.ch === " " ? "空格" : cand.ch)}</span>
          <span class="pop-cand-bar-wrap"><span class="pop-cand-bar" style="width:${pct}%"></span></span>
          <span class="pop-cand-pct">${pct}%</span>
        </button>
      `;
    }).join("");

    this.popover.innerHTML = `
      <div class="pop-header">
        <span>单字核对 · ${chObj.is_space ? "空格位" : `第 ${chObj.pos} 字`}</span>
        <button type="button" class="pop-close" aria-label="关闭">×</button>
      </div>
      <div class="pop-body">
        <div class="pop-crop-col">
          <canvas class="pop-crop-canvas" width="96" height="96" aria-label="单字原图放大"></canvas>
          <span class="pop-crop-cap">原图单字切块</span>
        </div>
        <div class="pop-cands-col">
          <div class="pop-cands-title">Top-3 候选（${escapeHtml(fontMeta.shortName)}）</div>
          ${top3Html || '<div class="pop-no-cands">无候选分布</div>'}
        </div>
      </div>
      <div class="pop-custom-row">
        <span class="pop-custom-preview" title="输入字符对应的 ${escapeHtml(fontMeta.shortName)} TTF 字形">
          <canvas class="pop-custom-canvas" aria-hidden="true"></canvas>
        </span>
        <input type="text" class="pop-custom-input" maxlength="4" value="${escapeHtml(chObj.ch)}" placeholder="手动输入字符">
        <button type="button" class="btn-mini btn-accent" data-pop-action="apply-custom">替换</button>
        <button type="button" class="btn-mini" data-pop-action="insert-after" title="在此字后插入新字符">后插</button>
        <button type="button" class="btn-mini btn-mini-danger" data-pop-action="delete-char" title="删除此字">删字</button>
      </div>
    `;

    // Render magnified single-character crop & CSS-immune HiDPI candidate TTF glyphs
    const cropCanvas = this.popover.querySelector(".pop-crop-canvas");
    this._drawSingleCharCrop(cropCanvas, ln, chObj);

    const popInkColor = resolveCssColor("--ink-1", this.theme === "dark" ? "#eef1f6" : "#18181b");
    this.popover.querySelectorAll(".pop-cand-canvas").forEach((cv) => {
      drawTtfGlyphCanvas(cv, cv.dataset.candCh || "", fontId, {
        cssW: 28,
        cssH: 26,
        fontSize: 19,
        color: popInkColor,
      });
    });

    // Wire events
    this.popover.querySelector(".pop-close").addEventListener("click", () => this.closePopover());
    this.popover.querySelectorAll(".pop-cand-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._applyCharChange(lineId, charIdx, btn.dataset.pickCh);
        this.closePopover();
      });
    });

    const customInput = this.popover.querySelector(".pop-custom-input");
    const customCanvas = this.popover.querySelector(".pop-custom-canvas");
    const redrawCustomPreview = () => {
      drawTtfGlyphCanvas(customCanvas, customInput.value, fontId, {
        cssW: 30,
        cssH: 26,
        fontSize: 18,
        color: popInkColor,
      });
    };
    redrawCustomPreview();
    customInput.addEventListener("input", redrawCustomPreview);
    const applyCustom = () => {
      const val = customInput.value;
      if (val.length > 0) {
        this._applyCharChange(lineId, charIdx, val);
        this.closePopover();
      }
    };
    this.popover.querySelector('[data-pop-action="apply-custom"]').addEventListener("click", applyCustom);
    customInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") applyCustom();
    });
    this.popover.querySelector('[data-pop-action="insert-after"]').addEventListener("click", () => {
      const val = customInput.value || "?";
      this._insertCharAfter(lineId, charIdx, val);
      this.closePopover();
    });
    this.popover.querySelector('[data-pop-action="delete-char"]').addEventListener("click", () => {
      this._deleteCharAt(lineId, charIdx);
      this.closePopover();
    });

    this.popover.hidden = false;
    if (this.backdropEl && window.innerWidth <= 640) {
      this.backdropEl.hidden = false;
    }
    this._positionPopover(anchorEl);
  }

  _drawSingleCharCrop(canvas, ln, chObj) {
    const ctx = canvas.getContext("2d");
    const cw = canvas.width;
    const ch = canvas.height;
    ctx.fillStyle = this.theme === "dark" ? "#101319" : "#181a20";
    ctx.fillRect(0, 0, cw, ch);

    if (!ln.strip?.rgba || !chObj.x_span) return;
    const sw = ln.strip.width;
    const sh = ln.strip.height;
    const rgba = this._getDisplayStripRGBA(ln);

    // Put rectified strip into tiny offscreen canvas, then slice x_span with slight padding
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    tmp.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), sw, sh), 0, 0);

    const padX = Math.max(4, Math.round(sh * 0.14));
    const sx0 = Math.max(0, chObj.x_span[0] - padX);
    const sx1 = Math.min(sw, chObj.x_span[1] + 1 + padX);
    const cropW = Math.max(4, sx1 - sx0);
    const cropH = sh;

    const scale = Math.min((cw - 8) / cropW, (ch - 8) / cropH);
    const dw = Math.max(1, Math.round(cropW * scale));
    const dh = Math.max(1, Math.round(cropH * scale));
    const dx = Math.floor((cw - dw) / 2);
    const dy = Math.floor((ch - dh) / 2);

    ctx.imageSmoothingEnabled = scale < 2.5;
    ctx.drawImage(tmp, sx0, 0, cropW, cropH, dx, dy, dw, dh);

    // Subtle bracket marks showing exact x_span inside the padded preview
    const innerX0 = dx + (chObj.x_span[0] - sx0) * scale;
    const innerW = Math.max(2, (chObj.x_span[1] - chObj.x_span[0] + 1) * scale);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
    ctx.lineWidth = 1;
    ctx.strokeRect(innerX0, dy, innerW, dh);
  }

  _positionPopover(anchorEl) {
    // On mobile phones, CSS renders #char-popover as a fixed bottom sheet
    if (window.innerWidth <= 640) {
      this.popover.style.left = "";
      this.popover.style.top = "";
      return;
    }
    const aRect = anchorEl.getBoundingClientRect();
    const pRect = this.popover.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 10;

    let left = aRect.left + aRect.width * 0.5 - pRect.width * 0.5;
    left = Math.max(margin, Math.min(vw - pRect.width - margin, left));

    let top = aRect.bottom + 8;
    if (top + pRect.height > vh - margin) {
      top = Math.max(margin, aRect.top - pRect.height - 8);
    }
    this.popover.style.left = `${Math.round(left)}px`;
    this.popover.style.top = `${Math.round(top)}px`;
  }

  closePopover() {
    this.activePopover = null;
    this.popover.hidden = true;
    if (this.backdropEl) this.backdropEl.hidden = true;
  }

  _applyCharChange(lineId, charIdx, newVal) {
    const ln = this.getLine(lineId);
    if (!ln || !ln.chars?.[charIdx]) return;
    const glyphs = Array.from(newVal);
    if (glyphs.length === 1) {
      const ch = glyphs[0];
      ln.chars[charIdx].ch = ch;
      ln.chars[charIdx].label = ch;
      ln.chars[charIdx].is_space = ch === " ";
      ln.chars[charIdx].edited = true;
    } else {
      // Multi-char replacement expands cleanly
      const base = ln.chars[charIdx];
      const replacement = glyphs.map((ch) => ({
        ...base,
        ch,
        label: ch,
        is_space: ch === " ",
        edited: true,
      }));
      ln.chars.splice(charIdx, 1, ...replacement);
    }
    this._reindexAndRefreshLine(ln);
  }

  _insertCharAfter(lineId, charIdx, newVal) {
    const ln = this.getLine(lineId);
    if (!ln || !ln.chars?.[charIdx]) return;
    const base = ln.chars[charIdx];
    const items = Array.from(newVal).map((ch) => ({
      pos: 0,
      ch,
      label: ch,
      is_space: ch === " ",
      prob: 1.0,
      top3: [{ ch, prob: 1.0 }],
      x_span: base.x_span ? [...base.x_span] : [0, 0],
      status: "OK",
      edited: true,
    }));
    ln.chars.splice(charIdx + 1, 0, ...items);
    this._reindexAndRefreshLine(ln);
  }

  _deleteCharAt(lineId, charIdx) {
    const ln = this.getLine(lineId);
    if (!ln || !ln.chars?.[charIdx]) return;
    ln.chars.splice(charIdx, 1);
    this._reindexAndRefreshLine(ln);
  }

  _reindexAndRefreshLine(ln) {
    let pos = 0;
    for (const c of ln.chars) {
      if (!c.is_space) c.pos = ++pos;
      else c.pos = 0;
    }
    ln.editedText = ln.chars.map((c) => c.ch).join("");

    const card = this.container.querySelector(`.line-card[data-line-id="${ln.id}"]`);
    if (card) {
      const input = card.querySelector(".translation-input");
      if (input) input.value = ln.editedText;
      this._refreshReverseTTF(card, ln);
      const stripCanvas = card.querySelector(".rect-strip-canvas");
      const latticeRow = card.querySelector(".char-lattice-row");
      this._renderCharTiles(latticeRow, ln, stripCanvas);
      this._drawRectifiedStrip(stripCanvas, ln, -1);
    }
    if (this.callbacks.onLineTextEdited) this.callbacks.onLineTextEdited(ln.id, ln.editedText);
  }

  // ---- Export Helpers ----
  exportPlainText() {
    return this.lines.map((ln) => ln.editedText ?? ln.text ?? "").join("\n").trim();
  }

  exportMarkdownTable() {
    const rows = [
      "| 行号 | 字体 | 转写结果 | 鸣潮度 | 状态 |",
      "| --- | --- | --- | --- | --- |",
    ];
    this.lines.forEach((ln, idx) => {
      const txt = (ln.editedText ?? ln.text ?? "").replaceAll("|", "\\|");
      const wp = ln.wuwa_prob != null ? `${Math.round(ln.wuwa_prob * 100)}%` : "-";
      const st = ln.status || "MANUAL";
      rows.push(`| L${idx + 1} | ${getFontDisplayName(ln.font)} | \`${txt}\` | ${wp} | ${st} |`);
    });
    return rows.join("\n");
  }

  exportLatticeJSON(imageMeta = {}) {
    return {
      pipeline: "wuwa_web_onnx",
      lattice_version: LATTICE_SCHEMA_VERSION,
      generated_at: new Date().toISOString(),
      image_size: imageMeta.width ? [imageMeta.width, imageMeta.height] : null,
      text: this.exportPlainText(),
      lines: this.lines.map((ln, idx) => ({
        line: idx + 1,
        font: ln.font,
        font_name: getFontDisplayName(ln.font),
        quad: ln.quad || ln.strip?.quad || null,
        bbox: ln.bbox || null,
        wuwa_prob: ln.wuwa_prob ?? null,
        font_probs: ln.font_probs || null,
        status: ln.status || "MANUAL",
        text: ln.editedText ?? ln.text ?? "",
        raw_text: ln.raw_text ?? ln.text ?? "",
        vertical_mode: ln.vertical_mode || undefined,
        rotated_180: Boolean(ln.rotated_180),
        dual_run: Boolean(ln.dual_run),
        notes: ln.notes || [],
        chars: (ln.chars || []).map((c) => ({
          pos: c.pos,
          ch: c.ch,
          label: c.label ?? c.ch,
          prob: c.prob,
          top3: c.top3 || [],
          x_span: c.x_span || null,
          status: c.status || "OK",
          edited: Boolean(c.edited),
        })),
      })),
    };
  }

  async _copyToClipboard(text, btnEl) {
    try {
      await navigator.clipboard.writeText(text);
      if (btnEl) {
        const orig = btnEl.textContent;
        btnEl.textContent = "已复制";
        setTimeout(() => { btnEl.textContent = orig; }, 1400);
      }
    } catch {
      // Fallback for restricted iframes without clipboard-write permission
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      if (btnEl) {
        const orig = btnEl.textContent;
        btnEl.textContent = "已复制";
        setTimeout(() => { btnEl.textContent = orig; }, 1400);
      }
    }
  }
}
