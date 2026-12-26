/**
 * Persistent IndexedDB ONNX Model Cache & Multi-Mirror Streaming Fetcher.
 *
 * - Supports configurable ordered `modelBaseUrls` (e.g. `./models/` + CDN/GitHub Pages mirrors).
 * - Lazily downloads & caches ONLY requested models (`font_cls.onnx`, optional `det.onnx`,
 *   and individual `rec_<font>.onnx`).
 * - Tracks per-file streaming download progress and cache invalidation via `manifest.updated_at`.
 */

const DB_NAME = "wuwa-font-ocr-models-v1";
const DB_VERSION = 1;
const STORE_MODELS = "models";
const STORE_META = "meta";

function normalizeBaseUrl(url) {
  if (!url) return "./models/";
  const trimmed = String(url).trim();
  return trimmed.endsWith("/") ? trimmed : `${trimmed}/`;
}

function joinUrl(base, file) {
  const cleanFile = String(file).replace(/^\/+/, "");
  return `${normalizeBaseUrl(base)}${cleanFile}`;
}

function openDB() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      resolve(null);
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_MODELS)) {
        db.createObjectStore(STORE_MODELS, { keyPath: "key" });
      }
      if (!db.objectStoreNames.contains(STORE_META)) {
        db.createObjectStore(STORE_META, { keyPath: "key" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB"));
  });
}

function idbGet(db, storeName, key) {
  return new Promise((resolve, reject) => {
    if (!db) { resolve(null); return; }
    const tx = db.transaction(storeName, "readonly");
    const req = tx.objectStore(storeName).get(key);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

function idbPut(db, storeName, record) {
  return new Promise((resolve, reject) => {
    if (!db) { resolve(false); return; }
    const tx = db.transaction(storeName, "readwrite");
    const req = tx.objectStore(storeName).put(record);
    req.onsuccess = () => resolve(true);
    req.onerror = () => reject(req.error);
  });
}

function idbGetAll(db, storeName) {
  return new Promise((resolve, reject) => {
    if (!db) { resolve([]); return; }
    const tx = db.transaction(storeName, "readonly");
    const req = tx.objectStore(storeName).getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

function idbClear(db, storeName) {
  return new Promise((resolve, reject) => {
    if (!db) { resolve(false); return; }
    const tx = db.transaction(storeName, "readwrite");
    const req = tx.objectStore(storeName).clear();
    req.onsuccess = () => resolve(true);
    req.onerror = () => reject(req.error);
  });
}

async function fetchWithProgress(url, onProgress, signal) {
  const resp = await fetch(url, { mode: "cors", cache: "default", signal });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} for ${url}`);
  }
  const contentLengthHeader = resp.headers.get("content-length");
  const totalBytes = contentLengthHeader ? parseInt(contentLengthHeader, 10) : 0;

  if (!resp.body || typeof resp.body.getReader !== "function") {
    const buf = await resp.arrayBuffer();
    if (onProgress) onProgress(buf.byteLength, totalBytes || buf.byteLength);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress(loaded, totalBytes || loaded);
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged.buffer;
}

export class ModelCache {
  /**
   * @param {string[]} modelBaseUrls - Ordered list of base URLs (local first, then mirrors)
   */
  constructor(modelBaseUrls = ["./models/"]) {
    this.setBaseUrls(modelBaseUrls);
    this.db = null;
    this.activeBaseUrl = null;
    this.manifest = null;
    this.manifestVersion = null;
  }

  setBaseUrls(urls) {
    const list = (Array.isArray(urls) ? urls : [urls])
      .filter(Boolean)
      .map(normalizeBaseUrl);
    this.baseUrls = list.length ? list : ["./models/"];
  }

  async ensureDB() {
    if (!this.db) {
      try {
        this.db = await openDB();
      } catch {
        this.db = null;
      }
    }
    return this.db;
  }

  /**
   * Load `models_manifest.json` from the first reachable mirror, falling back to
   * cached manifest in IndexedDB when offline!
   */
  async loadManifest() {
    const db = await this.ensureDB();
    const errors = [];

    for (const base of this.baseUrls) {
      const url = joinUrl(base, "models_manifest.json");
      try {
        const resp = await fetch(url, { mode: "cors", cache: "no-cache" });
        if (!resp.ok) {
          errors.push(`${url} -> HTTP ${resp.status}`);
          continue;
        }
        const manifest = await resp.json();
        this.activeBaseUrl = base;
        this.manifest = manifest;
        this.manifestVersion = manifest.updated_at || String(manifest.schema_version || "1");
        try {
          await idbPut(db, STORE_META, {
            key: "manifest",
            manifest,
            activeBaseUrl: base,
            savedAt: Date.now(),
          });
        } catch {
          // Ignore quota errors on meta write
        }
        return { manifest, source: "network", baseUrl: base };
      } catch (err) {
        errors.push(`${url} -> ${err?.message || err}`);
      }
    }

    // Offline fallback: read last known manifest from IndexedDB
    const cached = await idbGet(db, STORE_META, "manifest").catch(() => null);
    if (cached?.manifest) {
      this.manifest = cached.manifest;
      this.activeBaseUrl = cached.activeBaseUrl || this.baseUrls[0];
      this.manifestVersion = cached.manifest.updated_at || String(cached.manifest.schema_version || "1");
      return { manifest: cached.manifest, source: "cache", baseUrl: this.activeBaseUrl };
    }

    throw new Error(`无法加载 models_manifest.json（已尝试 ${errors.join("; ")}）`);
  }

  /**
   * Check whether a model file is already present in IndexedDB (matching current manifest version).
   */
  async hasCachedModel(filename) {
    const db = await this.ensureDB();
    const rec = await idbGet(db, STORE_MODELS, filename).catch(() => null);
    if (!rec || !rec.buffer) return false;
    if (this.manifestVersion && rec.manifestVersion && rec.manifestVersion !== this.manifestVersion) {
      return false;
    }
    return true;
  }

  /**
   * Probe whether an optional model file (such as `det.onnx`) exists on the active mirror or in cache.
   */
  async probeOptionalModel(filename) {
    if (await this.hasCachedModel(filename)) {
      return { available: true, cached: true, url: null };
    }
    const orderedBases = this.activeBaseUrl
      ? [this.activeBaseUrl, ...this.baseUrls.filter((b) => b !== this.activeBaseUrl)]
      : this.baseUrls;

    for (const base of orderedBases) {
      const url = joinUrl(base, filename);
      try {
        const resp = await fetch(url, { method: "HEAD", mode: "cors", cache: "default" });
        if (resp.ok) {
          const size = parseInt(resp.headers.get("content-length") || "0", 10) || 0;
          return { available: true, cached: false, url, size };
        }
      } catch {
        // Some static hosts block HEAD; ignore and continue
      }
    }
    return { available: false, cached: false, url: null, size: 0 };
  }

  /**
   * Retrieve ONNX model `ArrayBuffer` from IndexedDB cache or download lazily across mirrors.
   *
   * @param {string} filename - e.g. `font_cls.onnx`, `rec_federation.onnx`, `det.onnx`
   * @param {(info: {file: string, loaded: number, total: number, fromCache: boolean, mirror?: string}) => void} [onProgress]
   * @returns {Promise<{ buffer: ArrayBuffer, fromCache: boolean, size: number }>}
   */
  async getOrFetchModel(filename, onProgress) {
    const db = await this.ensureDB();
    const cached = await idbGet(db, STORE_MODELS, filename).catch(() => null);

    const versionMatches =
      !this.manifestVersion ||
      !cached?.manifestVersion ||
      cached.manifestVersion === this.manifestVersion;

    if (cached?.buffer && versionMatches) {
      const size = cached.buffer.byteLength;
      if (onProgress) onProgress({ file: filename, loaded: size, total: size, fromCache: true });
      return { buffer: cached.buffer, fromCache: true, size };
    }

    const orderedBases = this.activeBaseUrl
      ? [this.activeBaseUrl, ...this.baseUrls.filter((b) => b !== this.activeBaseUrl)]
      : this.baseUrls;

    const errors = [];
    for (const base of orderedBases) {
      const url = joinUrl(base, filename);
      try {
        const buffer = await fetchWithProgress(url, (loaded, total) => {
          if (onProgress) onProgress({ file: filename, loaded, total, fromCache: false, mirror: base });
        });
        // Persist in IndexedDB for offline instant startup next time
        try {
          await idbPut(db, STORE_MODELS, {
            key: filename,
            filename,
            buffer,
            size: buffer.byteLength,
            manifestVersion: this.manifestVersion || "1",
            sourceUrl: url,
            cachedAt: Date.now(),
          });
        } catch {
          // Storage quota exceeded -> still usable in-memory
        }
        return { buffer, fromCache: false, size: buffer.byteLength };
      } catch (err) {
        errors.push(`${url} -> ${err?.message || err}`);
      }
    }

    // If network failed but we had a stale cached version, prefer working offline over crashing
    if (cached?.buffer) {
      const size = cached.buffer.byteLength;
      if (onProgress) onProgress({ file: filename, loaded: size, total: size, fromCache: true });
      return { buffer: cached.buffer, fromCache: true, size };
    }

    throw new Error(`下载模型 ${filename} 失败：${errors.join("; ")}`);
  }

  /**
   * Return cache status summary for UI badge ("已缓存，离线秒开" + cached model list).
   */
  async getCacheSummary() {
    const db = await this.ensureDB();
    const rows = await idbGetAll(db, STORE_MODELS).catch(() => []);
    let totalBytes = 0;
    const files = [];
    for (const r of rows) {
      const sz = r.size || r.buffer?.byteLength || 0;
      totalBytes += sz;
      files.push({
        filename: r.filename || r.key,
        size: sz,
        cachedAt: r.cachedAt || 0,
      });
    }
    return {
      count: files.length,
      totalBytes,
      files,
      hasRouter: files.some((f) => f.filename.includes("font_cls")),
      hasDet: files.some((f) => f.filename.includes("det")),
      cachedFonts: files
        .map((f) => f.filename.match(/^rec_([a-z0-9-]+?)(?:_fp32)?\.onnx$/i)?.[1])
        .filter(Boolean),
    };
  }

  /**
   * Clear all cached ONNX models and manifest metadata from IndexedDB.
   */
  async clearAll() {
    const db = await this.ensureDB();
    await idbClear(db, STORE_MODELS).catch(() => false);
    await idbClear(db, STORE_META).catch(() => false);
  }
}
