/**
 * Pure-JS Geometry, Perspective Homography, Canonical Route-2 Preprocessing,
 * Calibrated CTC Decoding, and DBNet Post-Processing.
 *
 * Zero DOM dependencies — runs identically in browser main thread, Web Worker,
 * and Node.js unit tests. Matches `training/vocab.py` and `src/route2_ocr.py`.
 */

import { BLANK_ID, SPACE_TOKEN } from "./font-meta.js";

// ---------------------------------------------------------------------------
// 1. Exact 8x8 Linear Solver & 4-Point Perspective Homography
// ---------------------------------------------------------------------------

/**
 * Solve Ax = b for an 8x8 dense system via Gaussian elimination with partial pivoting.
 * @param {number[][]} A - 8x8 matrix
 * @param {number[]} b - length-8 RHS vector
 * @returns {number[] | null} solution vector length 8, or null if singular
 */
export function solve8x8(A, b) {
  const n = 8;
  const M = new Array(n);
  for (let i = 0; i < n; i++) {
    M[i] = new Float64Array(n + 1);
    for (let j = 0; j < n; j++) M[i][j] = A[i][j];
    M[i][n] = b[i];
  }

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = row;
      }
    }
    if (maxAbs < 1e-12) return null;

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let row = col + 1; row < n; row++) {
      const factor = M[row][col] / pivot;
      if (factor === 0) continue;
      M[row][col] = 0;
      for (let j = col + 1; j <= n; j++) {
        M[row][j] -= factor * M[col][j];
      }
    }
  }

  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) {
      sum -= M[i][j] * x[j];
    }
    x[i] = sum / M[i][i];
  }
  return x;
}

/**
 * Compute 3x3 projective homography mapping 4 source points -> 4 destination points.
 * Returned as flat 9-element Float64Array `[h0..h7, 1]`.
 * @param {Array<[number, number]>} srcQuad
 * @param {Array<[number, number]>} dstQuad
 * @returns {Float64Array | null}
 */
export function computeHomography(srcQuad, dstQuad) {
  if (!srcQuad || !dstQuad || srcQuad.length !== 4 || dstQuad.length !== 4) {
    return null;
  }
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [sx, sy] = srcQuad[i];
    const [dx, dy] = dstQuad[i];
    A.push([sx, sy, 1, 0, 0, 0, -dx * sx, -dx * sy]);
    b.push(dx);
    A.push([0, 0, 0, sx, sy, 1, -dy * sx, -dy * sy]);
    b.push(dy);
  }
  const h = solve8x8(A, b);
  if (!h) return null;
  return new Float64Array([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0]);
}

/**
 * Apply 3x3 homography H to point (x, y).
 */
export function applyHomography(H, x, y) {
  const denom = H[6] * x + H[7] * y + H[8];
  if (Math.abs(denom) < 1e-12) return [0, 0];
  return [
    (H[0] * x + H[1] * y + H[2]) / denom,
    (H[3] * x + H[4] * y + H[5]) / denom,
  ];
}

/**
 * Order 4 arbitrary 2D points clockwise starting from top-left: [TL, TR, BR, BL].
 * Matches OpenCV / RapidOCR `order_points_clockwise`.
 * @param {Array<[number, number]>} pts
 * @returns {Array<[number, number]>}
 */
export function orderQuadClockwise(pts) {
  const sortedByX = pts.map((p) => [Number(p[0]), Number(p[1])]).sort((a, b) => a[0] - b[0]);
  const left = sortedByX.slice(0, 2).sort((a, b) => a[1] - b[1]);
  const right = sortedByX.slice(2, 4).sort((a, b) => a[1] - b[1]);
  const [tl, bl] = left;
  const [tr, br] = right;
  return [tl, tr, br, bl];
}

/**
 * Compute bounding box `[x, y, w, h]` of a 4-point quad clamped to image bounds.
 */
export function quadToBBox(quad, imgW, imgH) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of quad) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  const x0 = Math.max(0, Math.min(imgW - 1, Math.floor(minX)));
  const y0 = Math.max(0, Math.min(imgH - 1, Math.floor(minY)));
  const x1 = Math.max(x0, Math.min(imgW - 1, Math.ceil(maxX)));
  const y1 = Math.max(y0, Math.min(imgH - 1, Math.ceil(maxY)));
  return [x0, y0, Math.max(1, x1 - x0 + 1), Math.max(1, y1 - y0 + 1)];
}

/**
 * Sort quads in natural top-to-bottom, left-to-right reading order.
 */
export function sortQuadsReadingOrder(quads) {
  const annotated = quads.map((q, idx) => {
    const cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25;
    const cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25;
    const h = Math.max(
      4,
      Math.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]),
      Math.hypot(q[2][0] - q[1][0], q[2][1] - q[1][1])
    );
    return { q, idx, cx, cy, h };
  });
  annotated.sort((a, b) => {
    const rowTol = Math.min(a.h, b.h) * 0.55;
    if (Math.abs(a.cy - b.cy) > rowTol) return a.cy - b.cy;
    return a.cx - b.cx;
  });
  return annotated.map((a) => a.q);
}

/**
 * Estimate crisp rectified strip size `(width, height)` for a 4-point quad.
 * Preserves aspect ratio; upscales tiny crops to `minHeight` so UI strips look sharp.
 */
export function estimateRectifiedSize(quad, { minHeight = 56, maxHeight = 96, minWidth = 32, maxWidth = 8192, maxVerticalHeight = 2048 } = {}) {
  const topW = Math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]);
  const botW = Math.hypot(quad[2][0] - quad[3][0], quad[2][1] - quad[3][1]);
  const leftH = Math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]);
  const rightH = Math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]);
  const rawW = Math.max(1, Math.max(topW, botW));
  const rawH = Math.max(1, Math.max(leftH, rightH));

  const dimensions = { rawW, rawH, rawWidth: rawW, rawHeight: rawH, isVertical: rawH > 1.45 * rawW };
  if (dimensions.isVertical) {
    const width = Math.max(48, Math.min(160, Math.round(rawW)));
    const height = Math.min(maxVerticalHeight, Math.round(rawH * width / rawW));
    return { width, height, ...dimensions };
  }

  let dstH = Math.round(rawH);
  if (dstH < minHeight) dstH = minHeight;
  if (dstH > maxHeight) dstH = maxHeight;
  const scale = dstH / rawH;
  let dstW = Math.round(rawW * scale);
  dstW = Math.max(minWidth, Math.min(maxWidth, dstW));
  return { width: dstW, height: dstH, ...dimensions };
}

/**
 * Inverse-mapped bilinear perspective rectification from a source RGBA buffer
 * and a 4-point quad `[TL, TR, BR, BL]` into a crisp upright horizontal strip.
 *
 * @param {Uint8ClampedArray | Uint8Array} srcRGBA
 * @param {number} srcW
 * @param {number} srcH
 * @param {Array<[number, number]>} quad - `[TL, TR, BR, BL]` in source pixel coords
 * @param {number} dstW
 * @param {number} dstH
 * @returns {Uint8ClampedArray}
 */
export function warpPerspectiveRGBA(srcRGBA, srcW, srcH, quad, dstW, dstH) {
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  const dstQuad = [
    [0, 0],
    [dstW - 1, 0],
    [dstW - 1, dstH - 1],
    [0, dstH - 1],
  ];
  // Compute inverse mapping: destination strip -> source image
  const Hinv = computeHomography(dstQuad, quad);
  if (!Hinv) {
    // Degenerate quad fallback: fill neutral dark gray
    for (let i = 0; i < out.length; i += 4) {
      out[i] = 128; out[i + 1] = 128; out[i + 2] = 128; out[i + 3] = 255;
    }
    return out;
  }

  const h0 = Hinv[0], h1 = Hinv[1], h2 = Hinv[2];
  const h3 = Hinv[3], h4 = Hinv[4], h5 = Hinv[5];
  const h6 = Hinv[6], h7 = Hinv[7], h8 = Hinv[8];
  const maxX = srcW - 1;
  const maxY = srcH - 1;

  for (let dy = 0; dy < dstH; dy++) {
    const rowOff = dy * dstW * 4;
    const baseNumX = h1 * dy + h2;
    const baseNumY = h4 * dy + h5;
    const baseDen = h7 * dy + h8;

    for (let dx = 0; dx < dstW; dx++) {
      const den = h6 * dx + baseDen;
      const sx = (h0 * dx + baseNumX) / den;
      const sy = (h3 * dx + baseNumY) / den;

      // Clamp to border (replicate edge pixels like cv2.BORDER_REPLICATE)
      const cx = sx < 0 ? 0 : sx > maxX ? maxX : sx;
      const cy = sy < 0 ? 0 : sy > maxY ? maxY : sy;

      const x0 = Math.floor(cx);
      const y0 = Math.floor(cy);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const y1 = y0 < maxY ? y0 + 1 : maxY;
      const fx = cx - x0;
      const fy = cy - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;
      const o = rowOff + dx * 4;

      out[o]     = Math.round(srcRGBA[i00]     * w00 + srcRGBA[i10]     * w10 + srcRGBA[i01]     * w01 + srcRGBA[i11]     * w11);
      out[o + 1] = Math.round(srcRGBA[i00 + 1] * w00 + srcRGBA[i10 + 1] * w10 + srcRGBA[i01 + 1] * w01 + srcRGBA[i11 + 1] * w11);
      out[o + 2] = Math.round(srcRGBA[i00 + 2] * w00 + srcRGBA[i10 + 2] * w10 + srcRGBA[i01 + 2] * w01 + srcRGBA[i11 + 2] * w11);
      out[o + 3] = 255;
    }
  }
  return out;
}

// Catmull-Rom weights for the four taps at floor(x) + [-1, 0, 1, 2].
function cubicWeights(t, weights) {
  weights[0] = -0.5 * t * (1 - t) ** 2;
  weights[1] = 1 + t * t * (1.5 * t - 2.5);
  weights[2] = t * (0.5 + t * (2 - 1.5 * t));
  weights[3] = -0.5 * t * t * (1 - t);
}

export function warpPerspectiveRGBABicubic(src, srcW, srcH, quad, dstW, dstH) {
  const m = computeHomography([[0, 0], [dstW - 1, 0], [dstW - 1, dstH - 1], [0, dstH - 1]], quad);
  if (!m) return warpPerspectiveRGBA(src, srcW, srcH, quad, dstW, dstH);
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  const wx = new Float64Array(4), wy = new Float64Array(4);
  const cols = new Int32Array(4);
  for (let y = 0, o = 0; y < dstH; y++) {
    for (let x = 0; x < dstW; x++, o += 4) {
      const den = m[6] * x + m[7] * y + m[8];
      const sx = (m[0] * x + m[1] * y + m[2]) / den;
      const sy = (m[3] * x + m[4] * y + m[5]) / den;
      const ix = Math.floor(sx), iy = Math.floor(sy);
      cubicWeights(sx - ix, wx);
      cubicWeights(sy - iy, wy);
      for (let k = 0; k < 4; k++) cols[k] = 4 * Math.min(srcW - 1, Math.max(0, ix + k - 1));
      let r = 0, g = 0, b = 0;
      for (let j = 0; j < 4; j++) {
        const row = 4 * srcW * Math.min(srcH - 1, Math.max(0, iy + j - 1));
        for (let k = 0; k < 4; k++) {
          const i = row + cols[k], weight = wx[k] * wy[j];
          r += weight * src[i];
          g += weight * src[i + 1];
          b += weight * src[i + 2];
        }
      }
      out[o] = r;
      out[o + 1] = g;
      out[o + 2] = b;
      out[o + 3] = 255;
    }
  }
  return out;
}

// Constrain sharpening to the local range so that stroke edges don't acquire halos.
export function applyMildUnsharpRGBA(rgba, w, h, amount = 0.45) {
  const out = new Uint8ClampedArray(rgba);
  const stride = w * 4;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      for (let c = 0; c < 3; c++) {
        const i = y * stride + x * 4 + c;
        const a = rgba[i - stride], b = rgba[i + stride], l = rgba[i - 4], r = rgba[i + 4];
        const v = rgba[i], sharp = v + amount * (v - (a + b + l + r) / 4);
        out[i] = Math.min(Math.max(v, a, b, l, r), Math.max(Math.min(v, a, b, l, r), sharp));
      }
    }
  }
  return out;
}

function rotateQuarterTurn(rgba, w, h, clockwise) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const o = 4 * (clockwise ? x * h + h - 1 - y : (w - 1 - x) * h + y);
      for (let c = 0; c < 4; c++) out[o + c] = rgba[i + c];
    }
  }
  return out;
}

export function rotateRGBA90CW(rgba, w, h) {
  return rotateQuarterTurn(rgba, w, h, true);
}

export function rotateRGBA90CCW(rgba, w, h) {
  return rotateQuarterTurn(rgba, w, h, false);
}

function percentileBin(hist, count, fraction) {
  let remaining = Math.ceil(count * fraction);
  for (let i = 0; i < hist.length; i++) {
    remaining -= hist[i];
    if (remaining <= 0) return i;
  }
  return hist.length - 1;
}

function luminance(rgba, i) {
  return Math.round(0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]);
}

function smoothRows(values, radius) {
  return values.map((_, y) => {
    const start = Math.max(0, y - radius), end = Math.min(values.length, y + radius + 1);
    let sum = 0;
    for (let i = start; i < end; i++) sum += values[i];
    return sum / (end - start);
  });
}

// Bands are half-open [top, bottom), including when the stroke touches the last row.
function activeBands(rows, threshold, minGap) {
  const bands = [];
  for (let y = 0; y < rows.length;) {
    if (rows[y] < threshold) {
      y++;
      continue;
    }
    const start = y;
    while (y < rows.length && rows[y] >= threshold) y++;
    const last = bands[bands.length - 1];
    if (last && start - last[1] < minGap) last[1] = y;
    else bands.push([start, y]);
  }
  return bands;
}

export function repackVerticalStackedRGBA(rgba, w, h) {
  if (w < 2 || h < 8) return null;
  const x0 = w >= 24 ? Math.round(0.11 * w) : 0, roiW = w - 2 * x0;
  const gray = new Uint8Array(roiW * h);
  const hist = new Uint32Array(256);
  const border = Array.from({ length: 3 }, () => new Uint32Array(256));
  let count = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < roiW; x++) {
      const i = 4 * (y * w + x0 + x);
      const v = luminance(rgba, i);
      gray[y * roiW + x] = v;
      hist[v]++;
      if (x === 0 || x === roiW - 1 || y === 0 || y === h - 1) {
        for (let c = 0; c < 3; c++) border[c][rgba[i + c]]++;
        count++;
      }
    }
  }
  const med = percentileBin(hist, gray.length, 0.5);
  hist.fill(0);
  for (const v of gray) hist[Math.abs(v - med)]++;
  const threshold = Math.max(8, percentileBin(hist, gray.length, 0.86));
  // If one polarity dominates the core, reject opposite-polarity bezel and shadow details.
  let bright = 0, dark = 0;
  for (const v of gray) {
    if (v - med >= threshold) bright++;
    if (med - v >= threshold) dark++;
  }
  const core = new Uint8Array(gray.length);
  const rows = new Float32Array(h);
  for (let i = 0; i < gray.length; i++) {
    const diff = gray[i] - med;
    if ((diff >= threshold && bright * 2 >= dark) || (diff <= -threshold && dark * 2 >= bright)) {
      core[i] = 1;
      rows[Math.floor(i / roiW)]++;
    }
  }

  const density = smoothRows(rows, 2);
  const bands = [];
  function splitBand(top, bottom) {
    const size = bottom - top;
    if (size < Math.max(4, roiW * 0.22)) return;
    if (size > 1.55 * roiW) {
      const margin = Math.ceil(size * 0.22);
      let cut = Math.floor((top + bottom) / 2);
      for (let y = top + margin; y < bottom - margin; y++) {
        if (density[y] < density[cut]) cut = y;
      }
      splitBand(top, cut);
      splitBand(cut, bottom);
    } else {
      bands.push([top, bottom]);
    }
  }
  for (const [top, bottom] of activeBands(density, Math.max(1, roiW * 0.032), 2)) splitBand(top, bottom);

  const glyphs = [];
  const cellH = 64, padX = 12, height = cellH + 16;
  let width = padX;
  for (const [top, bottom] of bands) {
    const cols = new Uint16Array(roiW);
    for (let y = top; y < bottom; y++) {
      for (let x = 0; x < roiW; x++) cols[x] += core[y * roiW + x];
    }
    const minCount = Math.max(2, (bottom - top) * 0.04);
    let left = 0, right = roiW;
    while (left < right && cols[left] < minCount) left++;
    while (right > left && cols[right - 1] < minCount) right--;
    if (right <= left) continue;
    left = Math.max(0, left + x0 - 4);
    right = Math.min(w, right + x0 + 4);
    const dstW = Math.max(2, Math.round(cellH * (right - left) / (bottom - top)));
    glyphs.push({ top, bottom, left, right, dstW });
    width += dstW + padX;
    if (width > 8192) return null;
  }
  if (glyphs.length < 2) return null;
  const out = new Uint8ClampedArray(width * height * 4);
  const bg = [...border.map(channel => percentileBin(channel, count, 0.5)), 255];
  for (let i = 0; i < out.length; i += 4) out.set(bg, i);
  let cursor = padX;
  for (const { top, bottom, left, right, dstW } of glyphs) {
    const quad = [[left, top], [right - 1, top], [right - 1, bottom - 1], [left, bottom - 1]];
    const cell = warpPerspectiveRGBA(rgba, w, h, quad, dstW, cellH);
    for (let y = 0; y < cellH; y++) {
      out.set(cell.subarray(y * dstW * 4, (y + 1) * dstW * 4), ((y + 8) * width + cursor) * 4);
    }
    cursor += dstW + padX;
  }
  return { rgba: out, width, height, glyphCount: glyphs.length };
}

// Use row-local contrast to tolerate backgrounds with a vertical brightness gradient.
export function detectHorizontalLineBandsRGBA(rgba, w, h) {
  if (w < 12 || h < 10) return [];
  const margin = Math.floor(w * 0.015), n = w - 2 * margin;
  const row = new Uint8Array(n), hist = new Uint32Array(256);
  const scores = new Float32Array(h), spans = new Uint32Array(h);
  for (let y = 0; y < h; y++) {
    hist.fill(0);
    for (let x = 0; x < n; x++) {
      row[x] = luminance(rgba, (y * w + x + margin) * 4);
      hist[row[x]]++;
    }
    const med = percentileBin(hist, n, 0.5);
    hist.fill(0);
    for (let x = 0; x < n; x++) {
      row[x] = Math.abs(row[x] - med);
      hist[row[x]]++;
    }
    const peak = percentileBin(hist, n, 0.95);
    const threshold = Math.max(8, 0.6 * peak);
    let count = 0, first = n, last = -1;
    for (let x = 0; x < n; x++) {
      if (row[x] < threshold) continue;
      first = Math.min(x, first);
      last = x;
      count++;
    }
    if (count >= Math.max(3, 0.04 * n)) {
      scores[y] = peak * Math.sqrt(count / n);
      spans[y] = last - first + 1;
    }
  }
  const sorted = scores.slice().sort();
  const baseline = sorted[Math.floor(h * 0.15)];
  const density = smoothRows(scores.map(v => Math.max(0, v - baseline)), 1);
  const peak = Math.max(...density);
  if (peak < 3) return [];
  const candidates = activeBands(density, 0.22 * peak, 2);
  const bands = [];
  for (let [top, bottom] of candidates) {
    // Remove artificial shoulders introduced by smoothing, especially on 7px micro-text.
    while (top < bottom && scores[top] <= baseline + peak * 0.18) top++;
    while (bottom > top && scores[bottom - 1] <= baseline + peak * 0.18) bottom--;
    const size = bottom - top;
    if (size < 4 || Math.max(...spans.subarray(top, bottom)) < Math.max(size * 2, n * 0.18)) continue;
    const localPeak = Math.max(...density.subarray(top, bottom));
    const prev = bands[bands.length - 1];
    if (prev) {
      const valley = Math.min(...density.subarray(prev.bottom, top));
      if (valley >= 0.25 * Math.min(prev.peak, localPeak)) {
        prev.bottom = bottom;
        prev.peak = Math.max(prev.peak, localPeak);
        continue;
      }
    }
    bands.push({ top, bottom, peak: localPeak });
  }
  if (bands.length < 2) return [];
  return bands.map(({ top, bottom }, i) => {
    const pad = 0.18 * (bottom - top);
    const lo = i ? (bands[i - 1].bottom + top) / 2 : 0;
    const hi = i + 1 < bands.length ? (bottom + bands[i + 1].top) / 2 : h;
    return [Math.max(lo, top - pad) / h, Math.min(hi, bottom + pad) / h];
  });
}

/**
 * Rotate an RGBA strip 180 degrees in-place-safe copy (for upside-down rescue).
 */
export function rotateRGBA180(rgba, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  const total = w * h;
  for (let i = 0; i < total; i++) {
    const src = (total - 1 - i) * 4;
    const dst = i * 4;
    out[dst] = rgba[src];
    out[dst + 1] = rgba[src + 1];
    out[dst + 2] = rgba[src + 2];
    out[dst + 3] = rgba[src + 3];
  }
  return out;
}

/**
 * Horizontal affine deshear of an RGBA strip for extreme 2D PV oblique paper rescue.
 * Matches `src/route2_ocr.py:_try_deshear_rescue`: `dst_x = src_x + shear * (y - h/2)`
 * -> inverse map `src_x = dst_x - shear * (y - h/2)` with edge replication.
 * Expands width by `abs(shear) * h` so outer slanted strokes are never clipped.
 */
export function deshearRGBA(rgba, w, h, shear) {
  const padX = Math.ceil(Math.abs(shear) * h * 0.5) + 2;
  const outW = w + 2 * padX;
  const out = new Uint8ClampedArray(outW * h * 4);
  const halfH = h * 0.5;
  const maxX = w - 1;

  for (let y = 0; y < h; y++) {
    const shift = shear * (y - halfH);
    const rowOff = y * outW * 4;
    const srcRow = y * w * 4;
    for (let dx = 0; dx < outW; dx++) {
      let sx = dx - padX - shift;
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;
      const x0 = Math.floor(sx);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const fx = sx - x0;
      const w0 = 1 - fx;
      const i0 = srcRow + x0 * 4;
      const i1 = srcRow + x1 * 4;
      const o = rowOff + dx * 4;
      out[o]     = Math.round(rgba[i0]     * w0 + rgba[i1]     * fx);
      out[o + 1] = Math.round(rgba[i0 + 1] * w0 + rgba[i1 + 1] * fx);
      out[o + 2] = Math.round(rgba[i0 + 2] * w0 + rgba[i1 + 2] * fx);
      out[o + 3] = 255;
    }
  }
  return { rgba: out, width: outW, height: h };
}

/**
 * Fast percentile contrast stretch (2%..98%) on an RGBA image for dark-ink-on-dark-paper
 * DBNet fallback detection (pure JS, zero OpenCV dependency).
 */
export function enhanceLowContrastRGBA(rgba, w, h) {
  const n = w * h;
  const hist = new Uint32Array(256);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const lum = Math.round(0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]);
    hist[lum < 0 ? 0 : lum > 255 ? 255 : lum]++;
  }
  const lowTarget = Math.floor(n * 0.02);
  const highTarget = Math.ceil(n * 0.98);
  let acc = 0, lo = 0, hi = 255;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= lowTarget) { lo = v; break; }
  }
  acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc >= highTarget) { hi = v; break; }
  }
  const span = Math.max(12, hi - lo);
  const scale = 255 / span;
  const out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    out[o]     = Math.max(0, Math.min(255, Math.round((rgba[o]     - lo) * scale)));
    out[o + 1] = Math.max(0, Math.min(255, Math.round((rgba[o + 1] - lo) * scale)));
    out[o + 2] = Math.max(0, Math.min(255, Math.round((rgba[o + 2] - lo) * scale)));
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Stitch overlapping sliding-window CTC decodes into a single unified CTC result
 * for ultra-wide strips (`w / h > 14`). Matches `src/route2_ocr.py:run_rec_onnx_long_line`.
 *
 * @param {Array<{ x0: number, x1: number, ctc: any }>} windows
 * @param {number} totalW
 * @param {number} stripH
 */
export function mergeLongLineCtc(windows, totalW, stripH) {
  const merged = [];
  for (let wi = 0; wi < windows.length; wi++) {
    const win = windows[wi];
    const leftCut = wi === 0 ? -1 : Math.floor((windows[wi - 1].x1 + win.x0) * 0.5);
    const rightCut = wi === windows.length - 1 ? totalW + 1 : Math.floor((win.x1 + windows[wi + 1].x0) * 0.5);

    for (const ch of win.ctc.chars) {
      const gx0 = Math.max(0, Math.min(totalW - 1, win.x0 + ch.x_span[0]));
      const gx1 = Math.max(gx0, Math.min(totalW - 1, win.x0 + ch.x_span[1]));
      const cx = (gx0 + gx1) * 0.5;
      if (cx < leftCut || cx >= rightCut) continue;
      if (ch.is_space && merged.length && merged[merged.length - 1].is_space) continue;
      merged.push({
        ...ch,
        x_span: [gx0, gx1],
        x_span_norm: [
          Number((gx0 / Math.max(1, totalW)).toFixed(4)),
          Number((gx1 / Math.max(1, totalW)).toFixed(4)),
        ],
        bbox: [gx0, ch.bbox[1], Math.max(1, gx1 - gx0 + 1), ch.bbox[3]],
      });
    }
  }

  // Trim edge spaces and re-index `pos`
  let s = 0, e = merged.length;
  while (s < e && merged[s].is_space) s++;
  while (e > s && merged[e - 1].is_space) e--;
  const finalChars = merged.slice(s, e);

  const nonSpaceProbs = [];
  let posCounter = 0;
  for (const c of finalChars) {
    if (!c.is_space) {
      posCounter++;
      c.pos = posCounter;
      nonSpaceProbs.push(c.prob);
    } else {
      c.pos = 0;
    }
  }

  let confidence = 0, meanCharProb = 0, minCharProb = 0;
  if (nonSpaceProbs.length) {
    let logSum = 0, sum = 0, minP = 1;
    for (const p of nonSpaceProbs) {
      logSum += Math.log(Math.max(p, 1e-7));
      sum += p;
      if (p < minP) minP = p;
    }
    confidence = Math.exp(logSum / nonSpaceProbs.length);
    meanCharProb = sum / nonSpaceProbs.length;
    minCharProb = minP;
  }

  const text = finalChars.map((c) => c.ch).join("");
  return {
    text,
    raw_text: text,
    chars: finalChars,
    confidence: Number(confidence.toFixed(5)),
    mean_char_prob: Number(meanCharProb.toFixed(5)),
    min_char_prob: Number(minCharProb.toFixed(5)),
    num_frames: windows.reduce((acc, w) => acc + (w.ctc.num_frames || 0), 0),
    temperature: windows[0]?.ctc?.temperature ?? 1.0,
    long_line_windows: windows.length,
  };
}

// ---------------------------------------------------------------------------
// 2. Canonical Image Preprocessing (Exact Parity with training/vocab.py)
// ---------------------------------------------------------------------------

/**
 * Bilinear resize of RGBA buffer matching Pillow `Image.Resampling.BILINEAR`
 * pixel-center mapping `(x + 0.5) * srcW / dstW - 0.5`.
 * Returns packed RGB float32 `[dstH * dstW * 3]` in `[0, 255]` range.
 */
export function resizeRGBABilinearToRGBFloat(srcRGBA, srcW, srcH, dstW, dstH) {
  const out = new Float32Array(dstW * dstH * 3);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  const maxX = srcW - 1;
  const maxY = srcH - 1;

  for (let dy = 0; dy < dstH; dy++) {
    let sy = (dy + 0.5) * scaleY - 0.5;
    if (sy < 0) sy = 0;
    else if (sy > maxY) sy = maxY;
    const y0 = Math.floor(sy);
    const y1 = y0 < maxY ? y0 + 1 : maxY;
    const fy = sy - y0;
    const wy0 = 1 - fy;

    for (let dx = 0; dx < dstW; dx++) {
      let sx = (dx + 0.5) * scaleX - 0.5;
      if (sx < 0) sx = 0;
      else if (sx > maxX) sx = maxX;
      const x0 = Math.floor(sx);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const fx = sx - x0;
      const wx0 = 1 - fx;

      const w00 = wx0 * wy0;
      const w10 = fx * wy0;
      const w01 = wx0 * fy;
      const w11 = fx * fy;

      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;
      const o = (dy * dstW + dx) * 3;

      out[o]     = srcRGBA[i00]     * w00 + srcRGBA[i10]     * w10 + srcRGBA[i01]     * w01 + srcRGBA[i11]     * w11;
      out[o + 1] = srcRGBA[i00 + 1] * w00 + srcRGBA[i10 + 1] * w10 + srcRGBA[i01 + 1] * w01 + srcRGBA[i11 + 1] * w11;
      out[o + 2] = srcRGBA[i00 + 2] * w00 + srcRGBA[i10 + 2] * w10 + srcRGBA[i01 + 2] * w01 + srcRGBA[i11 + 2] * w11;
    }
  }
  return out;
}

/**
 * Router preprocessing: exact parity with `training/vocab.py:preprocess_router_image`.
 * - RGB, `x / 127.5 - 1.0`, CHW Float32Array `[3, targetH, targetW]` (default `[3, 48, 256]`)
 * - Pad value = `0.0` (neutral gray in `[-1, 1]`).
 */
export function preprocessRouterRGBA(
  rgba,
  w,
  h,
  { targetH = 48, targetW = 256, minHForWide = 32 } = {}
) {
  const plane = targetH * targetW;
  const tensor = new Float32Array(3 * plane); // initialized to 0.0 (pad_value)
  if (h <= 0 || w <= 0) return tensor;

  let scale = targetH / h;
  if (w * scale > targetW) {
    scale = Math.max(minHForWide / h, targetW / w);
  }
  const nwFull = Math.max(1, Math.round(w * scale));
  const nh = Math.max(1, Math.min(targetH, Math.round(h * scale)));

  const resized = resizeRGBABilinearToRGBFloat(rgba, w, h, nwFull, nh);
  const cropX0 = nwFull > targetW ? Math.floor((nwFull - targetW) / 2) : 0;
  const nw = Math.min(nwFull, targetW);
  const y0 = Math.floor((targetH - nh) / 2);

  for (let y = 0; y < nh; y++) {
    const dstY = y0 + y;
    for (let x = 0; x < nw; x++) {
      const srcIdx = (y * nwFull + (cropX0 + x)) * 3;
      const dstOff = dstY * targetW + x;
      tensor[dstOff]             = resized[srcIdx]     / 127.5 - 1.0;
      tensor[plane + dstOff]     = resized[srcIdx + 1] / 127.5 - 1.0;
      tensor[2 * plane + dstOff] = resized[srcIdx + 2] / 127.5 - 1.0;
    }
  }
  return tensor;
}

/**
 * Recognizer preprocessing: exact parity with `training/vocab.py:preprocess_rec_image`.
 * - Fixed height `48`, dynamic width aligned to `4` (`minW = 64`, `maxW = 640`), right-padded `0.0`.
 * - RGB, `x / 127.5 - 1.0`, CHW Float32Array `[3, 48, wPad]`.
 */
export function preprocessRecRGBA(
  rgba,
  w,
  h,
  { targetH = 48, minW = 64, maxW = 640, align = 4 } = {}
) {
  if (h <= 0 || w <= 0) {
    const wPad = Math.max(align, Math.ceil(minW / align) * align);
    return {
      tensor: new Float32Array(3 * targetH * wPad),
      width: wPad,
      height: targetH,
      validW: align,
    };
  }

  const scale = targetH / h;
  let nw = Math.max(align, Math.round(w * scale));
  if (maxW != null && nw > maxW) nw = maxW;
  const wPad = Math.max(minW, Math.ceil(nw / align) * align);

  const resized = resizeRGBABilinearToRGBFloat(rgba, w, h, nw, targetH);
  const plane = targetH * wPad;
  const tensor = new Float32Array(3 * plane); // 0.0 right-padding

  for (let y = 0; y < targetH; y++) {
    for (let x = 0; x < nw; x++) {
      const srcIdx = (y * nw + x) * 3;
      const dstOff = y * wPad + x;
      tensor[dstOff]             = resized[srcIdx]     / 127.5 - 1.0;
      tensor[plane + dstOff]     = resized[srcIdx + 1] / 127.5 - 1.0;
      tensor[2 * plane + dstOff] = resized[srcIdx + 2] / 127.5 - 1.0;
    }
  }
  return { tensor, width: wPad, height: targetH, validW: nw };
}

// ---------------------------------------------------------------------------
// 3. Temperature-Scaled Softmax & Calibrated CTC Greedy Decoder
// ---------------------------------------------------------------------------

/**
 * Numerically stable temperature-scaled softmax over a 1D slice of logits.
 */
export function softmaxWithTemperature(logits, temperature = 1.0) {
  const temp = Math.max(Number(temperature) || 1.0, 1e-4);
  const n = logits.length;
  const out = new Float32Array(n);
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / temp;
    if (v > maxVal) maxVal = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] / temp - maxVal);
    out[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / Math.max(1, n);
  for (let i = 0; i < n; i++) out[i] *= inv;
  return out;
}

export function charStatusFromProbs(prob, top2Prob) {
  const margin = Math.max(0, prob - top2Prob);
  if (prob >= 0.90 && margin >= 0.15) return { status: "OK", margin };
  if (prob >= 0.55) return { status: "CHECK", margin };
  return { status: "FAIL", margin };
}

/**
 * Extract a rectangular sub-crop from an RGBA buffer (for wide-strip multi-crop routing).
 */
export function cropRGBA(srcRGBA, srcW, srcH, x0, y0, cw, ch) {
  const rx0 = Math.max(0, Math.min(srcW - 1, Math.floor(x0)));
  const ry0 = Math.max(0, Math.min(srcH - 1, Math.floor(y0)));
  const rw = Math.max(1, Math.min(srcW - rx0, Math.floor(cw)));
  const rh = Math.max(1, Math.min(srcH - ry0, Math.floor(ch)));
  const out = new Uint8ClampedArray(rw * rh * 4);
  for (let y = 0; y < rh; y++) {
    const srcStart = ((ry0 + y) * srcW + rx0) * 4;
    const dstStart = y * rw * 4;
    out.set(srcRGBA.subarray(srcStart, srcStart + rw * 4), dstStart);
  }
  return { rgba: out, width: rw, height: rh };
}

/**
 * Decode single-line CTC logits `[T, V]` (flat Float32Array) into text + per-char
 * `prob`, `top3: [{ch, prob}]`, `x_span: [x0_px, x1_px]`, `bbox`, and `status`.
 * Matches `training/vocab.py:decode_ctc_greedy` + `src/route2_ocr.py:_build_neural_line_record`.
 */
export function decodeCtcGreedy(
  logitsFlat,
  T,
  V,
  tokens,
  {
    temperature = 1.0,
    topK = 3,
    stride = 4,
    validFrames = null,
    validW = null,
    stripW = null,
    stripH = 48,
    stripEdgeSpaces = true,
  } = {}
) {
  if (!tokens || tokens.length !== V) {
    throw new Error(`CTC decode vocab mismatch: logits V=${V}, tokens=${tokens?.length}`);
  }
  const totalT = validFrames != null ? Math.max(1, Math.min(T, Math.floor(validFrames))) : T;
  const temp = Math.max(Number(temperature) || 1.0, 1e-4);

  // Compute temperature-scaled probs [totalT, V] and argmax [totalT]
  const probs = new Float32Array(totalT * V);
  const bestIds = new Int32Array(totalT);
  for (let t = 0; t < totalT; t++) {
    const base = t * V;
    let maxScaled = -Infinity;
    for (let v = 0; v < V; v++) {
      const sv = logitsFlat[base + v] / temp;
      if (sv > maxScaled) maxScaled = sv;
    }
    let sum = 0;
    for (let v = 0; v < V; v++) {
      const e = Math.exp(logitsFlat[base + v] / temp - maxScaled);
      probs[base + v] = e;
      sum += e;
    }
    let bestV = 0;
    let bestP = -1;
    const inv = sum > 0 ? 1 / sum : 1 / V;
    for (let v = 0; v < V; v++) {
      const p = probs[base + v] * inv;
      probs[base + v] = p;
      if (p > bestP) {
        bestP = p;
        bestV = v;
      }
    }
    bestIds[t] = bestV;
  }

  const kFetch = Math.max(1, Math.min(topK + 1, V - 1));
  const rawChars = [];
  let t = 0;
  while (t < totalT) {
    const tid = bestIds[t];
    let tEnd = t + 1;
    while (tEnd < totalT && bestIds[tEnd] === tid) tEnd++;

    if (tid !== BLANK_ID) {
      let peakFrame = t;
      let peakProb = -1;
      let sumProb = 0;
      for (let f = t; f < tEnd; f++) {
        const p = probs[f * V + tid];
        sumProb += p;
        if (p > peakProb) {
          peakProb = p;
          peakFrame = f;
        }
      }
      const meanProb = sumProb / (tEnd - t);
      const blankProb = probs[peakFrame * V + BLANK_ID];

      // Gather top non-blank candidates at peakFrame
      const cands = [];
      const pBase = peakFrame * V;
      for (let v = 1; v < V; v++) {
        cands.push({ v, p: probs[pBase + v] });
      }
      cands.sort((a, b) => b.p - a.p);
      const topRaw = cands.slice(0, kFetch).map((c) => ({
        ch: tokens[c.v],
        prob: Number(c.p.toFixed(4)),
      }));

      rawChars.push({
        char: tokens[tid],
        tokenId: tid,
        prob: peakProb,
        meanProb,
        blankProb,
        frameStart: t,
        frameEnd: tEnd,
        peakFrame,
        xSpanNorm: [t / totalT, tEnd / totalT],
        xSpanRecPx: [t * stride, tEnd * stride],
        topRaw,
      });
    }
    t = tEnd;
  }

  const rawText = rawChars.map((c) => c.char).join("");

  let chars = rawChars;
  if (stripEdgeSpaces) {
    let s = 0;
    let e = chars.length;
    while (s < e && chars[s].char === SPACE_TOKEN) s++;
    while (e > s && chars[e - 1].char === SPACE_TOKEN) e--;
    chars = chars.slice(s, e);
  }

  // Collapse consecutive spaces
  const collapsed = [];
  for (const c of chars) {
    if (c.char === SPACE_TOKEN && collapsed.length && collapsed[collapsed.length - 1].char === SPACE_TOKEN) {
      continue;
    }
    collapsed.push(c);
  }

  const text = collapsed.map((c) => c.char).join("");
  const effValidW = Math.max(1, validW ?? totalT * stride);
  const sw = Math.max(1, stripW ?? effValidW);
  const sh = Math.max(1, stripH ?? 48);
  const xScale = sw / effValidW;
  const cy0 = Math.max(0, Math.round(0.08 * sh));
  const cy1 = Math.max(cy0 + 1, Math.min(sh - 1, Math.round(0.92 * sh)));
  const minVisW = Math.max(4, Math.round(0.18 * sh));

  const latticeChars = [];
  const nonSpaceProbs = [];
  let posCounter = 0;

  for (const dc of collapsed) {
    const isSpace = dc.char === SPACE_TOKEN;
    const rx0 = dc.xSpanRecPx[0];
    const rx1 = dc.xSpanRecPx[1];
    let x0 = Math.max(0, Math.min(sw - 1, Math.round(rx0 * xScale)));
    let x1 = Math.max(x0, Math.min(sw - 1, Math.round(rx1 * xScale) - 1));
    if (!isSpace && x1 - x0 + 1 < minVisW) {
      const mid = Math.floor((x0 + x1) / 2);
      const half = Math.floor(minVisW / 2);
      x0 = Math.max(0, mid - half);
      x1 = Math.min(sw - 1, x0 + minVisW - 1);
    }

    // Filter SPACE_TOKEN from non-space character top3 alternatives
    let top3 = dc.topRaw
      .filter((o) => (isSpace ? true : o.ch !== SPACE_TOKEN))
      .slice(0, topK);
    if (!top3.length || top3[0].ch !== dc.char) {
      top3 = [
        { ch: dc.char, prob: Number(dc.prob.toFixed(4)) },
        ...top3.filter((o) => o.ch !== dc.char).slice(0, topK - 1),
      ];
    }

    const prob = Number(dc.prob.toFixed(4));
    const top2Prob = top3.length >= 2 ? top3[1].prob : 0;
    const { status, margin } = isSpace ? { status: "OK", margin: 1 } : charStatusFromProbs(prob, top2Prob);

    if (!isSpace) {
      nonSpaceProbs.push(dc.prob);
      posCounter++;
    }

    latticeChars.push({
      pos: isSpace ? 0 : posCounter,
      ch: dc.char,
      label: dc.char,
      is_space: isSpace,
      prob,
      mean_prob: Number(dc.meanProb.toFixed(4)),
      margin: Number(margin.toFixed(4)),
      top3,
      x_span: [x0, x1],
      x_span_norm: [Number(dc.xSpanNorm[0].toFixed(4)), Number(dc.xSpanNorm[1].toFixed(4))],
      bbox: [x0, cy0, Math.max(1, x1 - x0 + 1), Math.max(1, cy1 - cy0 + 1)],
      status,
    });
  }

  let confidence = 0;
  let meanCharProb = 0;
  let minCharProb = 0;
  if (nonSpaceProbs.length > 0) {
    let logSum = 0;
    let sum = 0;
    let minP = 1;
    for (const p of nonSpaceProbs) {
      logSum += Math.log(Math.max(p, 1e-7));
      sum += p;
      if (p < minP) minP = p;
    }
    confidence = Math.exp(logSum / nonSpaceProbs.length);
    meanCharProb = sum / nonSpaceProbs.length;
    minCharProb = minP;
  }

  return {
    text,
    raw_text: rawText,
    chars: latticeChars,
    confidence: Number(confidence.toFixed(5)),
    mean_char_prob: Number(meanCharProb.toFixed(5)),
    min_char_prob: Number(minCharProb.toFixed(5)),
    num_frames: totalT,
    temperature: temp,
  };
}

// ---------------------------------------------------------------------------
// 4. Optional DBNet (ch_PP-OCRv4_det_infer.onnx) Pre/Post-Processing
// ---------------------------------------------------------------------------

/**
 * Preprocess an arbitrary RGBA image for RapidOCR `ch_PP-OCRv4_det_infer.onnx`:
 * - Resize keeping aspect ratio so max side <= `maxSideLen` (and dimensions are multiples of 32).
 * - BGR order, `(x / 255.0 - 0.5) / 0.5 = x / 127.5 - 1.0`, CHW Float32Array.
 */
export function preprocessDetRGBA(rgba, w, h, { maxSideLen = 1536, minSideLen = 32 } = {}) {
  let ratio = 1.0;
  const maxDim = Math.max(w, h);
  if (maxDim > maxSideLen) {
    ratio = maxSideLen / maxDim;
  }
  const resizeW = Math.max(minSideLen, Math.round((w * ratio) / 32) * 32);
  const resizeH = Math.max(minSideLen, Math.round((h * ratio) / 32) * 32);

  const resized = resizeRGBABilinearToRGBFloat(rgba, w, h, resizeW, resizeH);
  const plane = resizeW * resizeH;
  const tensor = new Float32Array(3 * plane);

  // RapidOCR feeds OpenCV BGR into ch_PP-OCRv4_det_infer.onnx
  for (let i = 0; i < plane; i++) {
    const r = resized[i * 3];
    const g = resized[i * 3 + 1];
    const b = resized[i * 3 + 2];
    tensor[i]             = b / 127.5 - 1.0;
    tensor[plane + i]     = g / 127.5 - 1.0;
    tensor[2 * plane + i] = r / 127.5 - 1.0;
  }
  return { tensor, width: resizeW, height: resizeH };
}

function convexHull2D(points) {
  if (points.length <= 2) return points.slice();
  const pts = points.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

/**
 * Exact minimum-area oriented bounding rectangle of a 2D convex hull,
 * expanded outward by DBNet `unclipRatio`.
 */
function minAreaRectUnclipped(hull, unclipRatio = 1.6) {
  const n = hull.length;
  if (n < 3) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const [x, y] of hull) {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
    return [
      [minX, minY],
      [maxX, minY],
      [maxX, maxY],
      [minX, maxY],
    ];
  }

  let bestArea = Infinity;
  let bestRect = null;

  for (let i = 0; i < n; i++) {
    const p0 = hull[i];
    const p1 = hull[(i + 1) % n];
    const ex = p1[0] - p0[0];
    const ey = p1[1] - p0[1];
    const len = Math.hypot(ex, ey);
    if (len < 1e-6) continue;
    const ux = ex / len;
    const uy = ey / len;
    const vx = -uy;
    const vy = ux;

    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (let j = 0; j < n; j++) {
      const px = hull[j][0];
      const py = hull[j][1];
      const u = px * ux + py * uy;
      const v = px * vx + py * vy;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const rw = Math.max(1e-3, maxU - minU);
    const rh = Math.max(1e-3, maxV - minV);
    const area = rw * rh;
    if (area < bestArea) {
      bestArea = area;
      bestRect = { ux, uy, vx, vy, minU, maxU, minV, maxV, rw, rh };
    }
  }

  if (!bestRect) return null;
  const { ux, uy, vx, vy, minU, maxU, minV, maxV, rw, rh } = bestRect;
  // Exact pyclipper unclip distance for a rectangle: distance = area * ratio / perimeter
  const dist = (rw * rh * unclipRatio) / (2 * (rw + rh));
  const u0 = minU - dist;
  const u1 = maxU + dist;
  const v0 = minV - dist;
  const v1 = maxV + dist;

  const corners = [
    [u0 * ux + v0 * vx, u0 * uy + v0 * vy],
    [u1 * ux + v0 * vx, u1 * uy + v0 * vy],
    [u1 * ux + v1 * vx, u1 * uy + v1 * vy],
    [u0 * ux + v1 * vx, u0 * uy + v1 * vy],
  ];
  return orderQuadClockwise(corners);
}

/**
 * Pure-JS DBNet probability-map post-processor:
 * Threshold -> optional 2x2 dilation -> 8-connected components -> box score filtering ->
 * convex hull + oriented minAreaRect + unclip expansion -> clockwise quads in reading order.
 *
 * @param {Float32Array} probMap - flat [mapH * mapW] probabilities in [0, 1]
 * @param {number} mapW
 * @param {number} mapH
 * @param {number} origW
 * @param {number} origH
 * @returns {Array<{ quad: Array<[number, number]>, score: number }>}
 */
export function dbnetPostProcess(
  probMap,
  mapW,
  mapH,
  origW,
  origH,
  {
    thresh = 0.28,
    boxThresh = 0.32,
    unclipRatio = 1.75,
    minSize = 4,
    maxCandidates = 120,
    useDilation = true,
  } = {}
) {
  const total = mapW * mapH;
  const bin = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (probMap[i] > thresh) bin[i] = 1;
  }

  let mask = bin;
  if (useDilation) {
    // 2x2 dilation matching RapidOCR `np.array([[1,1],[1,1]])`
    mask = new Uint8Array(total);
    for (let y = 0; y < mapH; y++) {
      const y1 = Math.min(mapH - 1, y + 1);
      for (let x = 0; x < mapW; x++) {
        if (!bin[y * mapW + x]) continue;
        const x1 = Math.min(mapW - 1, x + 1);
        mask[y * mapW + x] = 1;
        mask[y * mapW + x1] = 1;
        mask[y1 * mapW + x] = 1;
        mask[y1 * mapW + x1] = 1;
      }
    }
  }

  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  const scaleX = origW / mapW;
  const scaleY = origH / mapH;
  const results = [];

  for (let start = 0; start < total; start++) {
    if (!mask[start] || visited[start]) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = start;
    visited[start] = 1;

    let probSum = 0;
    let count = 0;
    let minX = mapW, maxX = 0, minY = mapH, maxY = 0;
    const boundaryPts = [];

    while (head < tail) {
      const idx = queue[head++];
      const py = Math.floor(idx / mapW);
      const px = idx - py * mapW;

      probSum += probMap[idx];
      count++;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;

      let isBorder = px === 0 || py === 0 || px === mapW - 1 || py === mapH - 1;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = py + dy;
        if (ny < 0 || ny >= mapH) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = px + dx;
          if (nx < 0 || nx >= mapW) continue;
          const nIdx = ny * mapW + nx;
          if (!mask[nIdx]) {
            isBorder = true;
          } else if (!visited[nIdx]) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
      }
      if (isBorder) boundaryPts.push([px, py]);
    }

    if (count < 8) continue;
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    if (Math.min(bw, bh) < minSize) continue;

    const meanScore = probSum / count;
    if (meanScore < boxThresh) continue;

    const hull = convexHull2D(boundaryPts.length >= 3 ? boundaryPts : [[minX, minY], [maxX, minY], [maxX, maxY], [minX, maxY]]);
    const rawQuad = minAreaRectUnclipped(hull, unclipRatio);
    if (!rawQuad) continue;

    // Scale to original image space and clamp
    const scaled = rawQuad.map(([x, y]) => [
      Math.max(0, Math.min(origW - 1, Number((x * scaleX).toFixed(1)))),
      Math.max(0, Math.min(origH - 1, Number((y * scaleY).toFixed(1)))),
    ]);
    const ordered = orderQuadClockwise(scaled);

    const wEst = Math.hypot(ordered[1][0] - ordered[0][0], ordered[1][1] - ordered[0][1]);
    const hEst = Math.hypot(ordered[3][0] - ordered[0][0], ordered[3][1] - ordered[0][1]);
    if (wEst < 6 || hEst < 6) continue;

    results.push({ quad: ordered, score: Number(meanScore.toFixed(4)) });
    if (results.length >= maxCandidates) break;
  }

  // Sort results in reading order
  const orderedQuads = sortQuadsReadingOrder(results.map((r) => r.quad));
  const scoreMap = new Map(results.map((r) => [r.quad, r.score]));
  return orderedQuads.map((quad) => ({ quad, score: scoreMap.get(quad) ?? 0.5 }));
}
