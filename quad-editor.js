/**
 * Interactive Zoomable Image Canvas + Manual 4-Point Perspective Quad Editor.
 *
 * Supports:
 *  - Clipboard paste, drag-and-drop, file input, and synthetic sample generator
 *  - Smooth zoom (wheel / buttons) and pan (Space+drag / middle-drag / pan tool)
 *  - Draggable 4-point perspective corner handles with precision magnifier loupe
 *  - Direct drag-to-box on empty space + 4-click tilted polygon tool (`quad4`)
 *  - Live exact Homography perspective rectification via `geometry.js`
 */

import {
  estimateRectifiedSize,
  orderQuadClockwise,
  sortQuadsReadingOrder,
  warpPerspectiveRGBA,
  warpPerspectiveRGBABicubic,
  applyMildUnsharpRGBA,
} from "./geometry.js?v=4";

const CORNER_LABELS = ["1", "2", "3", "4"];

function pointInPolygon(px, py, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    const intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export class QuadEditor {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {object} callbacks
   */
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.callbacks = callbacks;
    this.microEnhance = true;

    this.image = null;
    this.imgW = 0;
    this.imgH = 0;
    this.srcCanvas = document.createElement("canvas");
    this.srcCtx = this.srcCanvas.getContext("2d", { willReadFrequently: true });
    this.srcRGBA = null;

    // Viewport state (image pixel -> CSS pixel: sx = x * zoom + panX)
    this.zoom = 1;
    this.panX = 0;
    this.panY = 0;
    this.viewW = 600;
    this.viewH = 420;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);

    /** @type {Array<{id: string, quad: Array<[number,number]>, source: string, status: string|null, label: string}>} */
    this.quads = [];
    this.selectedId = null;
    this.nextQuadSeq = 1;

    // Interaction state
    this.tool = "select"; // 'select' | 'quad4' | 'pan'
    this.spaceDown = false;
    this.pendingPoints = [];
    this.hoverInfo = null; // { type: 'corner'|'body', id, cornerIdx }
    this.cursorImg = null; // [ix, iy]
    this.drag = null; // active drag state
    this.activePointers = new Map(); // pointerId -> [sx, sy] for 2-finger pinch zoom/pan
    this.pinch = null;
    this.theme = document.documentElement?.dataset?.theme === "dark" ? "dark" : "light";

    this._bindEvents();
    this._observeResize();
    this.render();
  }

  setTheme(theme) {
    this.theme = theme === "dark" ? "dark" : "light";
    this.render();
  }

  _observeResize() {
    if (typeof ResizeObserver === "undefined") {
      this._syncSize();
      return;
    }
    this._ro = new ResizeObserver(() => {
      const hadImage = Boolean(this.image);
      const prevW = this.viewW;
      const prevH = this.viewH;
      this._syncSize();
      if (hadImage && (Math.abs(prevW - this.viewW) > 2 || Math.abs(prevH - this.viewH) > 2)) {
        // Keep image nicely centered when container changes size (e.g. iframe resize)
        this.fitToView();
      } else {
        this.render();
      }
    });
    this._ro.observe(this.canvas.parentElement || this.canvas);
    this._syncSize();
  }

  _syncSize() {
    const parent = this.canvas.parentElement;
    const rect = parent ? parent.getBoundingClientRect() : this.canvas.getBoundingClientRect();
    this.viewW = Math.max(240, Math.floor(rect.width));
    this.viewH = Math.max(240, Math.floor(rect.height));
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(this.viewW * this.dpr);
    this.canvas.height = Math.round(this.viewH * this.dpr);
    this.canvas.style.width = `${this.viewW}px`;
    this.canvas.style.height = `${this.viewH}px`;
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => this._onPointerDown(e));
    window.addEventListener("pointermove", (e) => this._onPointerMove(e));
    window.addEventListener("pointerup", (e) => this._onPointerUp(e));
    window.addEventListener("pointercancel", (e) => this._onPointerUp(e));
    this.canvas.addEventListener("wheel", (e) => this._onWheel(e), { passive: false });
    this.canvas.addEventListener("contextmenu", (e) => {
      if (this.pendingPoints.length) {
        e.preventDefault();
        this.pendingPoints = [];
        this.render();
      }
    });

    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && !this._isTypingTarget(e.target)) {
        this.spaceDown = true;
        this._updateCursor();
      } else if (e.key === "Escape" && this.pendingPoints.length) {
        this.pendingPoints = [];
        this.render();
      }
    });
    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        this.spaceDown = false;
        this._updateCursor();
      }
    });
  }

  _isTypingTarget(el) {
    if (!el) return false;
    const tag = el.tagName?.toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
  }

  // ---- Coordinate conversions ----
  imgToScreen(ix, iy) {
    return [ix * this.zoom + this.panX, iy * this.zoom + this.panY];
  }

  screenToImg(sx, sy) {
    return [(sx - this.panX) / this.zoom, (sy - this.panY) / this.zoom];
  }

  _eventToScreen(e) {
    const r = this.canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  _clampImgPoint(ix, iy) {
    return [
      Math.max(0, Math.min(this.imgW - 1, ix)),
      Math.max(0, Math.min(this.imgH - 1, iy)),
    ];
  }

  // ---- Image Management ----
  loadImage(imgSource, meta = {}) {
    const w = imgSource.naturalWidth || imgSource.width;
    const h = imgSource.naturalHeight || imgSource.height;
    if (!w || !h) return;

    this.image = imgSource;
    this.imgW = w;
    this.imgH = h;
    this.srcCanvas.width = w;
    this.srcCanvas.height = h;
    this.srcCtx.clearRect(0, 0, w, h);
    this.srcCtx.drawImage(imgSource, 0, 0, w, h);
    this.srcRGBA = this.srcCtx.getImageData(0, 0, w, h).data;

    this.quads = [];
    this.selectedId = null;
    this.pendingPoints = [];
    this.nextQuadSeq = 1;
    this._syncSize();
    this.fitToView();

    if (this.callbacks.onImageLoaded) {
      this.callbacks.onImageLoaded({ width: w, height: h, ...meta });
    }
    if (this.callbacks.onQuadsChanged) {
      this.callbacks.onQuadsChanged(this.quads, { reason: "image-loaded" });
    }
  }

  hasImage() {
    return Boolean(this.image && this.srcRGBA);
  }

  getImageRGBA() {
    if (!this.srcRGBA) return null;
    return { rgba: this.srcRGBA, width: this.imgW, height: this.imgH };
  }

  fitToView() {
    if (!this.image) {
      this.zoom = 1;
      this.panX = 0;
      this.panY = 0;
      this.render();
      return;
    }
    const pad = 20;
    const availW = Math.max(60, this.viewW - pad * 2);
    const availH = Math.max(60, this.viewH - pad * 2);
    this.zoom = Math.min(availW / this.imgW, availH / this.imgH, 2.5);
    this.panX = (this.viewW - this.imgW * this.zoom) * 0.5;
    this.panY = (this.viewH - this.imgH * this.zoom) * 0.5;
    this.render();
    if (this.callbacks.onZoomChanged) this.callbacks.onZoomChanged(this.zoom);
  }

  zoomBy(factor, centerScreen = null) {
    if (!this.image) return;
    const [cx, cy] = centerScreen || [this.viewW * 0.5, this.viewH * 0.5];
    const [ix, iy] = this.screenToImg(cx, cy);
    const nextZoom = Math.max(0.15, Math.min(10, this.zoom * factor));
    this.zoom = nextZoom;
    this.panX = cx - ix * this.zoom;
    this.panY = cy - iy * this.zoom;
    this.render();
    if (this.callbacks.onZoomChanged) this.callbacks.onZoomChanged(this.zoom);
  }

  setTool(mode) {
    this.tool = mode;
    this.pendingPoints = [];
    this._updateCursor();
    this.render();
  }

  // ---- Quad Management ----
  addQuad(points, { source = "manual", select = true, silent = false } = {}) {
    if (!this.image) return null;
    const ordered = orderQuadClockwise(points).map(([x, y]) => this._clampImgPoint(x, y));
    const q = {
      id: `q_${this.nextQuadSeq++}`,
      quad: ordered,
      source,
      status: null,
      label: "",
    };
    this.quads.push(q);
    if (select) this.selectedId = q.id;
    this.render();
    if (!silent && this.callbacks.onQuadsChanged) {
      this.callbacks.onQuadsChanged(this.quads, { reason: "added", id: q.id });
    }
    if (select && !silent && this.callbacks.onSelectQuad) {
      this.callbacks.onSelectQuad(q.id);
    }
    return q;
  }

  splitQuadIntoLines(id, yFracBands) {
    const index = this.quads.findIndex(q => q.id === id);
    if (index < 0 || yFracBands.length < 2) return [];
    const [tl, tr, br, bl] = this.quads[index].quad;
    const lerp = (a, b, t) => [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
    const children = yFracBands.map(([top, bottom]) => ({
      id: `q_${this.nextQuadSeq++}`,
      quad: [lerp(tl, bl, top), lerp(tr, br, top), lerp(tr, br, bottom), lerp(tl, bl, bottom)],
      source: "manual",
      status: null,
      label: "",
    }));
    this.quads.splice(index, 1, ...children);
    this.selectedId = children[0].id;
    this.render();
    this.callbacks.onQuadsChanged?.(this.quads, { reason: "split", id });
    this.callbacks.onSelectQuad?.(this.selectedId);
    return children;
  }

  addDefaultQuad() {
    if (!this.image) return null;
    const offset = (this.quads.length % 5) * Math.min(28, this.imgH * 0.06);
    const w = Math.min(this.imgW * 0.64, Math.max(120, this.imgW * 0.45));
    const h = Math.min(this.imgH * 0.18, Math.max(40, this.imgH * 0.12));
    const cx = this.imgW * 0.5;
    const cy = Math.min(this.imgH - h * 0.6, Math.max(h * 0.6, this.imgH * 0.35 + offset));
    return this.addQuad(
      [
        [cx - w * 0.5, cy - h * 0.5],
        [cx + w * 0.5, cy - h * 0.5],
        [cx + w * 0.5, cy + h * 0.5],
        [cx - w * 0.5, cy + h * 0.5],
      ],
      { source: "manual", select: true }
    );
  }

  setDetectedQuads(boxes) {
    if (!this.image) return;
    const ordered = sortQuadsReadingOrder(boxes.map((b) => b.quad || b));
    this.quads = ordered.map((quad) => ({
      id: `q_${this.nextQuadSeq++}`,
      quad: quad.map(([x, y]) => this._clampImgPoint(x, y)),
      source: "auto",
      status: null,
      label: "",
    }));
    this.selectedId = this.quads[0]?.id || null;
    this.render();
    if (this.callbacks.onQuadsChanged) {
      this.callbacks.onQuadsChanged(this.quads, { reason: "detected" });
    }
    if (this.callbacks.onSelectQuad) {
      this.callbacks.onSelectQuad(this.selectedId);
    }
  }

  selectQuad(id, silent = false) {
    this.selectedId = id;
    this.render();
    if (!silent && this.callbacks.onSelectQuad) {
      this.callbacks.onSelectQuad(id);
    }
  }

  removeQuad(id) {
    const idx = this.quads.findIndex((q) => q.id === id);
    if (idx === -1) return;
    this.quads.splice(idx, 1);
    if (this.selectedId === id) {
      this.selectedId = this.quads[Math.min(idx, this.quads.length - 1)]?.id || null;
    }
    this.render();
    if (this.callbacks.onQuadsChanged) {
      this.callbacks.onQuadsChanged(this.quads, { reason: "removed", id });
    }
    if (this.callbacks.onSelectQuad) {
      this.callbacks.onSelectQuad(this.selectedId);
    }
  }

  removeSelectedQuad() {
    if (this.selectedId) this.removeQuad(this.selectedId);
  }

  clearQuads() {
    this.quads = [];
    this.selectedId = null;
    this.pendingPoints = [];
    this.render();
    if (this.callbacks.onQuadsChanged) {
      this.callbacks.onQuadsChanged(this.quads, { reason: "cleared" });
    }
  }

  rotateQuad180(id) {
    const q = this.quads.find((item) => item.id === id);
    if (!q) return;
    q.quad = [q.quad[2], q.quad[3], q.quad[0], q.quad[1]];
    this.render();
    if (this.callbacks.onQuadUpdated) this.callbacks.onQuadUpdated(q);
  }

  resetQuadToRect(id) {
    const q = this.quads.find((item) => item.id === id);
    if (!q) return;
    const xs = q.quad.map((p) => p[0]);
    const ys = q.quad.map((p) => p[1]);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    q.quad = [
      [minX, minY],
      [maxX, minY],
      [maxX, maxY],
      [minX, maxY],
    ];
    this.render();
    if (this.callbacks.onQuadUpdated) this.callbacks.onQuadUpdated(q);
  }

  updateQuadMeta(id, { status, label }) {
    const q = this.quads.find((item) => item.id === id);
    if (!q) return;
    if (status !== undefined) q.status = status;
    if (label !== undefined) q.label = label;
    this.render();
  }

  /**
   * Rectify a single quad via exact 4-point Homography into an RGBA horizontal strip.
   */
  rectifyQuad(id, { forSplit = false } = {}) {
    if (!this.srcRGBA) return null;
    const q = this.quads.find((item) => item.id === id);
    if (!q) return null;
    const { width, height, rawWidth, rawHeight, isVertical } = estimateRectifiedSize(q.quad, {
      minHeight: forSplit ? 2 : 56,
      maxHeight: forSplit ? 1024 : 96,
      maxVerticalHeight: forSplit ? 1024 : 2048,
      maxWidth: 8192,
    });
    const enhance = !forSplit && this.microEnhance && rawHeight < 14;
    const warp = enhance ? warpPerspectiveRGBABicubic : warpPerspectiveRGBA;
    const rgba = warp(this.srcRGBA, this.imgW, this.imgH, q.quad, width, height);
    return {
      id: q.id,
      quad: q.quad.map((p) => [p[0], p[1]]),
      rgba: enhance ? applyMildUnsharpRGBA(rgba, width, height) : rgba,
      width,
      height,
      rawWidth,
      rawHeight,
      isVertical,
    };
  }

  rectifyAllQuads() {
    return this.quads.map((q) => this.rectifyQuad(q.id)).filter(Boolean);
  }

  // ---- Hit Testing & Pointer Interaction ----
  _hitTest(sx, sy, isTouch = false) {
    const handleRadius = isTouch ? 24 : 11;
    // Prefer selected quad corners first so overlapping handles stay controllable
    const ordered = [...this.quads].sort((a, b) =>
      a.id === this.selectedId ? -1 : b.id === this.selectedId ? 1 : 0
    );

    for (const q of ordered) {
      for (let i = 0; i < 4; i++) {
        const [hx, hy] = this.imgToScreen(q.quad[i][0], q.quad[i][1]);
        if (Math.hypot(sx - hx, sy - hy) <= handleRadius) {
          return { type: "corner", id: q.id, cornerIdx: i };
        }
      }
    }

    const [ix, iy] = this.screenToImg(sx, sy);
    for (const q of ordered) {
      if (pointInPolygon(ix, iy, q.quad)) {
        return { type: "body", id: q.id };
      }
    }
    return null;
  }

  _updateCursor() {
    if (this.drag?.type === "pan" || this.spaceDown || this.tool === "pan") {
      this.canvas.style.cursor = this.drag?.type === "pan" ? "grabbing" : "grab";
      return;
    }
    if (this.tool === "quad4") {
      this.canvas.style.cursor = "crosshair";
      return;
    }
    if (this.hoverInfo?.type === "corner") {
      this.canvas.style.cursor = "move";
    } else if (this.hoverInfo?.type === "body") {
      this.canvas.style.cursor = "grab";
    } else {
      this.canvas.style.cursor = this.image ? "crosshair" : "default";
    }
  }

  _onPointerDown(e) {
    if (!this.image) return;
    const [sx, sy] = this._eventToScreen(e);
    const [ix, iy] = this.screenToImg(sx, sy);
    const isTouch = e.pointerType === "touch";
    this.cursorImg = [ix, iy];

    // Track multi-touch pointers for native mobile 2-finger pinch-to-zoom & pan
    if (isTouch) {
      this.activePointers.set(e.pointerId, [sx, sy]);
      if (this.activePointers.size === 2) {
        const pts = [...this.activePointers.values()];
        const dist = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
        const midS = [(pts[0][0] + pts[1][0]) * 0.5, (pts[0][1] + pts[1][1]) * 0.5];
        this.drag = null;
        this.pinch = {
          startDist: Math.max(10, dist),
          startZoom: this.zoom,
          midImg: this.screenToImg(midS[0], midS[1]),
        };
        return;
      }
    }

    // Pan with middle mouse, Space+drag, or pan tool
    if (e.button === 1 || this.spaceDown || this.tool === "pan") {
      e.preventDefault();
      this.canvas.setPointerCapture?.(e.pointerId);
      this.drag = { type: "pan", startS: [sx, sy], origPan: [this.panX, this.panY], isTouch };
      this._updateCursor();
      return;
    }

    if (e.button !== 0 && !isTouch) return;

    // 4-point tilted polygon placement mode
    if (this.tool === "quad4") {
      const clamped = this._clampImgPoint(ix, iy);
      this.pendingPoints.push(clamped);
      if (this.pendingPoints.length === 4) {
        const pts = this.pendingPoints.slice();
        this.pendingPoints = [];
        this.addQuad(pts, { source: "manual", select: true });
        this.tool = "select";
        if (this.callbacks.onToolChanged) this.callbacks.onToolChanged("select");
      }
      this._updateCursor();
      this.render();
      return;
    }

    // Select / drag corner / drag quad / draw new rectangle quad
    const hit = this._hitTest(sx, sy, isTouch);
    if (hit) {
      this.selectQuad(hit.id);
      const q = this.quads.find((item) => item.id === hit.id);
      this.canvas.setPointerCapture?.(e.pointerId);
      if (hit.type === "corner") {
        this.drag = {
          type: "corner",
          id: hit.id,
          cornerIdx: hit.cornerIdx,
          isTouch,
        };
      } else {
        this.drag = {
          type: "body",
          id: hit.id,
          startImg: [ix, iy],
          origQuad: q.quad.map((p) => [p[0], p[1]]),
          isTouch,
        };
      }
      this._updateCursor();
      this.render();
      return;
    }

    // Drag on empty area -> draw a new rectangle quad
    const clamped = this._clampImgPoint(ix, iy);
    this.canvas.setPointerCapture?.(e.pointerId);
    this.drag = {
      type: "draw-rect",
      startImg: clamped,
      currImg: clamped,
      isTouch,
    };
    this.render();
  }

  _onPointerMove(e) {
    if (!this.image) return;
    const [sx, sy] = this._eventToScreen(e);
    const [ix, iy] = this.screenToImg(sx, sy);
    this.cursorImg = [ix, iy];

    if (this.activePointers.has(e.pointerId)) {
      this.activePointers.set(e.pointerId, [sx, sy]);
      if (this.pinch && this.activePointers.size === 2) {
        const pts = [...this.activePointers.values()];
        const dist = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
        const midS = [(pts[0][0] + pts[1][0]) * 0.5, (pts[0][1] + pts[1][1]) * 0.5];
        const nextZoom = Math.max(0.15, Math.min(10, this.pinch.startZoom * (dist / this.pinch.startDist)));
        this.zoom = nextZoom;
        this.panX = midS[0] - this.pinch.midImg[0] * this.zoom;
        this.panY = midS[1] - this.pinch.midImg[1] * this.zoom;
        this.render();
        if (this.callbacks.onZoomChanged) this.callbacks.onZoomChanged(this.zoom);
        return;
      }
    }

    if (!this.drag) {
      this.hoverInfo = this.tool === "select" ? this._hitTest(sx, sy, e.pointerType === "touch") : null;
      this._updateCursor();
      if (this.tool === "quad4" && this.pendingPoints.length) {
        this.render();
      }
      return;
    }

    if (this.drag.type === "pan") {
      this.panX = this.drag.origPan[0] + (sx - this.drag.startS[0]);
      this.panY = this.drag.origPan[1] + (sy - this.drag.startS[1]);
      this.render();
      return;
    }

    if (this.drag.type === "corner") {
      const q = this.quads.find((item) => item.id === this.drag.id);
      if (q) {
        q.quad[this.drag.cornerIdx] = this._clampImgPoint(ix, iy);
        q.status = null; // mark modified
        this.render();
        if (this.callbacks.onQuadDragging) this.callbacks.onQuadDragging(q);
      }
      return;
    }

    if (this.drag.type === "body") {
      const q = this.quads.find((item) => item.id === this.drag.id);
      if (q) {
        let dx = ix - this.drag.startImg[0];
        let dy = iy - this.drag.startImg[1];
        // Clamp translation so quad stays inside image bounds
        const xs = this.drag.origQuad.map((p) => p[0]);
        const ys = this.drag.origQuad.map((p) => p[1]);
        const minX = Math.min(...xs), maxX = Math.max(...xs);
        const minY = Math.min(...ys), maxY = Math.max(...ys);
        if (minX + dx < 0) dx = -minX;
        if (maxX + dx > this.imgW - 1) dx = this.imgW - 1 - maxX;
        if (minY + dy < 0) dy = -minY;
        if (maxY + dy > this.imgH - 1) dy = this.imgH - 1 - maxY;

        q.quad = this.drag.origQuad.map(([px, py]) => [px + dx, py + dy]);
        q.status = null;
        this.render();
        if (this.callbacks.onQuadDragging) this.callbacks.onQuadDragging(q);
      }
      return;
    }

    if (this.drag.type === "draw-rect") {
      this.drag.currImg = this._clampImgPoint(ix, iy);
      this.render();
    }
  }

  _onPointerUp(e) {
    if (e && this.activePointers.has(e.pointerId)) {
      this.activePointers.delete(e.pointerId);
      if (this.activePointers.size < 2) this.pinch = null;
    }
    if (!this.drag) return;
    const finished = this.drag;
    this.drag = null;

    if (finished.type === "draw-rect") {
      const [x0, y0] = finished.startImg;
      const [x1, y1] = finished.currImg;
      if (Math.abs(x1 - x0) >= 8 && Math.abs(y1 - y0) >= 8) {
        const minX = Math.min(x0, x1), maxX = Math.max(x0, x1);
        const minY = Math.min(y0, y1), maxY = Math.max(y0, y1);
        this.addQuad(
          [
            [minX, minY],
            [maxX, minY],
            [maxX, maxY],
            [minX, maxY],
          ],
          { source: "manual", select: true }
        );
      }
    } else if (finished.type === "corner" || finished.type === "body") {
      const q = this.quads.find((item) => item.id === finished.id);
      if (q && this.callbacks.onQuadUpdated) {
        this.callbacks.onQuadUpdated(q);
      }
    }
    this._updateCursor();
    this.render();
  }

  _onWheel(e) {
    if (!this.image) return;
    e.preventDefault();
    const [sx, sy] = this._eventToScreen(e);
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    this.zoomBy(factor, [sx, sy]);
  }

  // ---- Rendering ----
  _quadColor(q, isSelected) {
    const isDark = this.theme === "dark";
    if (isSelected) {
      return isDark
        ? { stroke: "#38bdf8", topEdge: "#7dd3fc", fill: "rgba(56, 189, 248, 0.14)", badgeBg: "#38bdf8", badgeText: "#090c10" }
        : { stroke: "#0284c7", topEdge: "#38bdf8", fill: "rgba(2, 132, 199, 0.14)", badgeBg: "#0284c7", badgeText: "#ffffff" };
    }
    if (q.status === "OK") return { stroke: isDark ? "rgba(74, 222, 128, 0.72)" : "#16a34a", topEdge: null, fill: "rgba(34, 197, 94, 0.08)", badgeBg: isDark ? "rgba(25, 28, 34, 0.9)" : "rgba(24, 24, 27, 0.82)", badgeText: "#86efac" };
    if (q.status === "CHECK") return { stroke: isDark ? "rgba(251, 191, 36, 0.78)" : "#d97706", topEdge: null, fill: "rgba(245, 158, 11, 0.10)", badgeBg: isDark ? "rgba(25, 28, 34, 0.9)" : "rgba(24, 24, 27, 0.82)", badgeText: "#fde68a" };
    if (q.status === "FAIL") return { stroke: isDark ? "rgba(248, 113, 113, 0.80)" : "#dc2626", topEdge: null, fill: "rgba(239, 68, 68, 0.10)", badgeBg: isDark ? "rgba(25, 28, 34, 0.9)" : "rgba(24, 24, 27, 0.82)", badgeText: "#fca5a5" };
    return { stroke: isDark ? "rgba(148, 163, 184, 0.7)" : "#52525b", topEdge: null, fill: "rgba(148, 163, 184, 0.08)", badgeBg: isDark ? "rgba(25, 28, 34, 0.9)" : "rgba(24, 24, 27, 0.82)", badgeText: "#f4f4f5" };
  }

  render() {
    const ctx = this.ctx;
    const isDark = this.theme === "dark";
    const accent = isDark ? "#38bdf8" : "#0284c7";
    const isCoarse = typeof window !== "undefined" && window.matchMedia?.("(pointer: coarse)").matches;
    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    // Unified theme-matched stage backdrop (gallery light stone / deep neutral slate)
    ctx.fillStyle = isDark ? "#12141a" : "#eae9e4";
    ctx.fillRect(0, 0, this.viewW, this.viewH);

    if (!this.image) {
      ctx.restore();
      return;
    }

    // Subtle elevation shadow & crisp frame around the loaded screenshot
    const dw = this.imgW * this.zoom;
    const dh = this.imgH * this.zoom;
    ctx.save();
    ctx.shadowColor = isDark ? "rgba(0, 0, 0, 0.45)" : "rgba(24, 24, 27, 0.14)";
    ctx.shadowBlur = isDark ? 18 : 14;
    ctx.shadowOffsetY = 4;
    ctx.fillStyle = isDark ? "#0d0f14" : "#ffffff";
    ctx.fillRect(this.panX, this.panY, dw, dh);
    ctx.restore();

    // Draw image
    ctx.imageSmoothingEnabled = this.zoom < 3;
    ctx.drawImage(this.image, this.panX, this.panY, dw, dh);

    // Crisp hairline border around screenshot
    ctx.strokeStyle = isDark ? "rgba(255, 255, 255, 0.1)" : "rgba(24, 24, 27, 0.14)";
    ctx.lineWidth = 1;
    ctx.strokeRect(this.panX + 0.5, this.panY + 0.5, Math.max(1, dw - 1), Math.max(1, dh - 1));

    // Draw quads
    this.quads.forEach((q, idx) => {
      const isSel = q.id === this.selectedId;
      const col = this._quadColor(q, isSel);
      const pts = q.quad.map(([x, y]) => this.imgToScreen(x, y));

      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = col.fill;
      ctx.fill();
      ctx.lineWidth = isSel ? 2.2 : 1.6;
      ctx.strokeStyle = col.stroke;
      ctx.stroke();

      // Draw top-edge direction indicator (shows upright reading direction TL -> TR!)
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.lineWidth = isSel ? 3.0 : 1.8;
      ctx.strokeStyle = isSel ? (col.topEdge || accent) : col.stroke;
      ctx.stroke();

      // Line badge near TL corner
      const tag = `L${idx + 1}`;
      ctx.font = "600 11px system-ui, -apple-system, sans-serif";
      const tw = ctx.measureText(tag).width + 10;
      const bx = Math.max(4, Math.min(this.viewW - tw - 4, pts[0][0] - 2));
      const by = Math.max(4, pts[0][1] - 22);
      ctx.fillStyle = col.badgeBg;
      ctx.beginPath();
      ctx.roundRect(bx, by, tw, 18, 4);
      ctx.fill();
      ctx.fillStyle = col.badgeText;
      ctx.textBaseline = "middle";
      ctx.fillText(tag, bx + 5, by + 9.5);

      // Corner handles (slightly larger on touchscreens for effortless finger dragging)
      for (let i = 0; i < 4; i++) {
        const [hx, hy] = pts[i];
        const isHot = this.hoverInfo?.type === "corner" && this.hoverInfo.id === q.id && this.hoverInfo.cornerIdx === i;
        const baseR = isCoarse ? 8.5 : 6.5;
        const r = isSel ? (isHot ? baseR + 1.5 : baseR) : (isCoarse ? 5.5 : 4.5);
        ctx.beginPath();
        ctx.arc(hx, hy, r, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? (isDark ? "#0d1016" : "#ffffff") : col.stroke;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = isSel ? (i === 0 ? accent : col.stroke) : (isDark ? "#12141a" : "#ffffff");
        ctx.stroke();

        if (isSel) {
          ctx.fillStyle = isDark ? "#eef1f6" : "#18181b";
          ctx.font = "700 9px ui-monospace, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(CORNER_LABELS[i], hx, hy + 0.5);
          ctx.textAlign = "left";
        }
      }
    });

    // Active drag-to-rect preview
    if (this.drag?.type === "draw-rect") {
      const [sx0, sy0] = this.imgToScreen(this.drag.startImg[0], this.drag.startImg[1]);
      const [sx1, sy1] = this.imgToScreen(this.drag.currImg[0], this.drag.currImg[1]);
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.fillStyle = isDark ? "rgba(56, 189, 248, 0.16)" : "rgba(2, 132, 199, 0.14)";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([6, 4]);
      ctx.fillRect(Math.min(sx0, sx1), Math.min(sy0, sy1), Math.abs(sx1 - sx0), Math.abs(sy1 - sy0));
      ctx.strokeRect(Math.min(sx0, sx1), Math.min(sy0, sy1), Math.abs(sx1 - sx0), Math.abs(sy1 - sy0));
      ctx.restore();
    }

    // Active 4-point polygon placement preview
    if (this.tool === "quad4" && this.pendingPoints.length > 0) {
      const pts = this.pendingPoints.map(([x, y]) => this.imgToScreen(x, y));
      ctx.save();
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      if (this.cursorImg) {
        const [cx, cy] = this.imgToScreen(this.cursorImg[0], this.cursorImg[1]);
        ctx.lineTo(cx, cy);
      }
      ctx.stroke();

      pts.forEach(([px, py], i) => {
        ctx.beginPath();
        ctx.arc(px, py, 6, 0, Math.PI * 2);
        ctx.fillStyle = accent;
        ctx.fill();
        ctx.fillStyle = isDark ? "#0d1016" : "#ffffff";
        ctx.font = "700 9px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), px, py + 0.5);
      });
      ctx.restore();
    }

    // Precision magnifier loupe while dragging a corner handle
    if (this.drag?.type === "corner") {
      const q = this.quads.find((item) => item.id === this.drag.id);
      if (q) {
        const [ix, iy] = q.quad[this.drag.cornerIdx];
        const [sx, sy] = this.imgToScreen(ix, iy);
        this._drawLoupe(ctx, ix, iy, sx, sy, Boolean(this.drag.isTouch));
      }
    }

    ctx.restore();
  }

  _drawLoupe(ctx, ix, iy, sx, sy, isTouch = false) {
    const isDark = this.theme === "dark";
    const accent = isDark ? "#38bdf8" : "#0284c7";
    const size = 86;
    const half = size / 2;
    const srcSpan = 28; // 28x28 source image pixels -> ~3x zoom
    const offset = isTouch ? 50 : 22;
    const lx = Math.max(half + 10, Math.min(this.viewW - half - 10, sx));
    const ly = sy > size + offset + 10 ? sy - half - offset : sy + half + offset;

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, half, 0, Math.PI * 2);
    ctx.clip();

    ctx.fillStyle = isDark ? "#0d1016" : "#eae9e4";
    ctx.fillRect(lx - half, ly - half, size, size);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(
      this.srcCanvas,
      ix - srcSpan / 2,
      iy - srcSpan / 2,
      srcSpan,
      srcSpan,
      lx - half,
      ly - half,
      size,
      size
    );

    // Crosshair
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(lx - 10, ly);
    ctx.lineTo(lx + 10, ly);
    ctx.moveTo(lx, ly - 10);
    ctx.lineTo(lx, ly + 10);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, half, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = accent;
    ctx.stroke();
    ctx.restore();
  }
}
