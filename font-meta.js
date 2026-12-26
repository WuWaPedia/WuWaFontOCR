/**
 * Canonical Wuthering Waves font metadata & deterministic CTC vocabularies.
 * Exact parity with upstream/assets/fonts.json and training/vocab.py.
 */

export const LATTICE_SCHEMA_VERSION = "1.0";

export const BLANK_TOKEN = "<blank>";
export const SPACE_TOKEN = " ";
export const BLANK_ID = 0;
export const SPACE_ID = 1;

export const WIKI_LINKS = Object.freeze({
  home: "https://wuwa.huijiwiki.com/",
  mappingPage: "https://wuwa.huijiwiki.com/p/830",
  converterPage: "https://wuwa.huijiwiki.com/p/13817",
  converterRepo: "https://github.com/WuWaPedia/WuWaFontConverter",
});

/**
 * Exact class order of `font_cls.onnx` (training/vocab.py ROUTER_CLASSES).
 */
export const FONT_IDS = Object.freeze([
  "solaris",
  "ragunna",
  "septimont",
  "lahai-roi",
  "federation",
  "digitaltube",
  "oldfont",
]);

export const OOD_CLASSES = Object.freeze(["normal_ui", "pseudo_ood"]);

export const ROUTER_CLASSES = Object.freeze([...FONT_IDS, ...OOD_CLASSES]);

/**
 * UI display order in the Font Selector Bar (recommended auto first,
 * followed by high-frequency wiki scripts).
 */
export const FONT_UI_ORDER = Object.freeze([
  "federation",
  "solaris",
  "lahai-roi",
  "ragunna",
  "septimont",
  "digitaltube",
  "oldfont",
]);

export const UNMAPPED_SCRIPTS = Object.freeze([
  { name: "瑝珑文字", note: "瑝珑地区及部分共鸣者，暂无对照关系" },
  { name: "稷廷文字", note: "稷廷场景物件，重复度高，暂无对照关系" },
  { name: "隧者 / 隧群 / 辛吉勒姆机体文字", note: "暂无对照关系" },
  { name: "几何方块文字", note: "七丘、拉海洛装饰字符，无实际语义" },
  { name: "苇原文字", note: "穗波市与夜之城，暂无可靠对照" },
]);

export const FONTS = Object.freeze({
  solaris: Object.freeze({
    id: "solaris",
    name: "索拉里斯通用体",
    shortName: "索拉里斯",
    en: "WuWa Solaris Universal",
    cssFamily: "WuWa-solaris",
    fontFile: "solaris.ttf",
    sampleGlyph: "W",
    demoText: "SOLARIS",
    wikiDesc: "索拉里斯星球通用的文字，最早见于今州。",
    wikiCharset: "A–Z、, . : ; / ( ) [ ]（35 字符）",
    canonChars: "ABCDEFGHIJKLMNOPQRSTUVWXYZ,.:;/()[]",
    overrides: {},
    notes: [
      "部分文本中句号“.”可能写作“A”的字形，逐字转写时请结合上下文判断。",
    ],
  }),
  ragunna: Object.freeze({
    id: "ragunna",
    name: "拉古那花体",
    shortName: "拉古那花体",
    en: "WuWa Ragunna Decorated",
    cssFamily: "WuWa-ragunna",
    fontFile: "ragunna.ttf",
    sampleGlyph: "R",
    demoText: "RAGUNNA",
    wikiDesc: "黎那汐塔地区通用文字，H 有两种写法。",
    wikiCharset: "A–Z，其中 H 有两种写法（27 字符）",
    canonChars: "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    overrides: { h: "H" },
    notes: [
      "H 有大写 H 与小写 h 两种花体写法，对应现实文字均为 H。",
    ],
  }),
  septimont: Object.freeze({
    id: "septimont",
    name: "七丘文字",
    shortName: "七丘文字",
    en: "WuWa Septimont Digital",
    cssFamily: "WuWa-septimont",
    fontFile: "septimont.ttf",
    sampleGlyph: "S",
    demoText: "SEPTIMONT",
    wikiDesc: "七丘地区所使用的文字（游戏中未出现 J、Z）。",
    wikiCharset: "A–Z 除去 J、Z（24 字符）",
    canonChars: "ABCDEFGHIKLMNOPQRSTUVWXY",
    overrides: {},
    notes: [
      "游戏中未出现七丘文字的 J、Z 写法；若含拉古那 J/Z 字形应归类为拉古那花体。",
    ],
  }),
  "lahai-roi": Object.freeze({
    id: "lahai-roi",
    name: "拉海洛文字",
    shortName: "拉海洛",
    en: "WuWa Lahai-Roi Regular",
    cssFamily: "WuWa-lahai-roi",
    fontFile: "lahai-roi.ttf",
    sampleGlyph: "L",
    demoText: "LAHAI 01",
    wikiDesc: "拉海洛地区文字，含数字、部分希腊字母及偏微分符号 ∂。",
    wikiCharset: "0–9、A–Z、% .、Δ Θ Μ Π Σ Φ Ψ、∂、𝑋（47 字符）",
    canonChars: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ%.ΔΘΜΠΣΦΨ∂𝑋",
    overrides: {
      δ: "Δ",
      θ: "Θ",
      μ: "Μ",
      π: "Π",
      σ: "Σ",
      φ: "Φ",
      ψ: "Ψ",
      "𝑥": "𝑋",
    },
    notes: [
      "拉丁字母 X 与数学变量 𝑋 字形不同，输出时数学变量写作 𝑋。",
      "小写希腊字母 δ θ μ π σ φ ψ 与大写同形，统一输出大写。",
    ],
  }),
  federation: Object.freeze({
    id: "federation",
    name: "联邦文字",
    shortName: "联邦文字",
    en: "WuWa Federation",
    cssFamily: "WuWa-federation",
    fontFile: "federation.ttf",
    sampleGlyph: "F",
    demoText: "FEDERATION",
    wikiDesc: "新联邦及旧联邦所使用的文字。",
    wikiCharset: "A–Z、句点 .（27 字符）",
    canonChars: "ABCDEFGHIJKLMNOPQRSTUVWXYZ.",
    overrides: {},
    notes: [
      "《鸣潮百科》对照表涵盖 A–Z 与句点 .；字体内 0–9 仅作排版补位。",
    ],
  }),
  digitaltube: Object.freeze({
    id: "digitaltube",
    name: "鸣潮数码管",
    shortName: "数码管",
    en: "WuWa Digital Tube",
    cssFamily: "WuWa-digitaltube",
    fontFile: "digitaltube.ttf",
    sampleGlyph: "8",
    demoText: "202604",
    wikiDesc: "《鸣潮》数码管数字字体，用于倒计时与装饰编号。",
    wikiCharset: "0–9（10 字符）",
    canonChars: "0123456789",
    overrides: {},
    notes: [
      "仅包含数字 0–9，6 与 8、5 与 6 笔画相近，请放大对比逐段差异。",
    ],
  }),
  oldfont: Object.freeze({
    id: "oldfont",
    name: "鸣潮旧体",
    shortName: "鸣潮旧体",
    en: "WW Old Font",
    cssFamily: "WuWa-oldfont",
    fontFile: "oldfont.ttf",
    sampleGlyph: "W",
    demoText: "WUTHERING",
    wikiDesc: "内测时期文字，当前版本无音区、讨伐强敌等处仍在使用。",
    wikiCharset: "A–Z 及 \" ' , - . :",
    canonChars: "ABCDEFGHIJKLMNOPQRSTUVWXYZ\"',-.:",
    overrides: {},
    notes: [
      "小写与大写字形完全相同。",
    ],
  }),
});

/**
 * Build deterministic CTC token list `[ "<blank>", " ", ...canonChars ]`
 * using Unicode code-point iteration (crucial for surrogate-pair glyphs like 𝑋 U+1D44B!).
 */
export function buildDefaultTokens(fontId) {
  const meta = FONTS[fontId];
  if (!meta) return [BLANK_TOKEN, SPACE_TOKEN];
  return [BLANK_TOKEN, SPACE_TOKEN, ...Array.from(meta.canonChars)];
}

export function getFontMeta(fontId) {
  return FONTS[fontId] || null;
}

export function getFontDisplayName(fontId) {
  if (fontId === "auto") return "自动识别（推荐）";
  if (fontId === "normal_ui") return "普通界面文字";
  if (fontId === "pseudo_ood") return "未破译 / 装饰文字";
  return FONTS[fontId]?.name || fontId || "未知字体";
}

/**
 * Normalize user input string into glyph-renderable text for Reverse-TTF display.
 * Keeps spaces & unknown characters visible while uppercasing ASCII letters and
 * applying font-specific overrides (e.g. Greek lowercase -> uppercase in Lahai-Roi).
 */
export function formatTextForReverseTTF(fontId, text) {
  const meta = FONTS[fontId];
  if (!text) return "";
  const overrides = meta?.overrides || {};
  const out = [];
  for (const rawCh of Array.from(text)) {
    // Ragunna has a distinct lowercase 'h' glyph (H2) — preserve it so editors can compare both H styles
    if (fontId === "ragunna" && rawCh === "h") {
      out.push("h");
      continue;
    }
    let ch = overrides[rawCh] ?? rawCh;
    if (ch >= "a" && ch <= "z") {
      ch = ch.toUpperCase();
      ch = overrides[ch] ?? ch;
    }
    out.push(ch);
  }
  return out.join("");
}

/**
 * Resolve URL query parameter `?font=...` safely.
 */
export function resolveFontParam(raw) {
  if (!raw) return "auto";
  const norm = String(raw).trim().toLowerCase();
  if (norm === "auto" || norm === "all") return "auto";
  if (FONTS[norm]) return norm;
  const aliases = {
    lahai: "lahai-roi",
    lahairoi: "lahai-roi",
    "lahai_roi": "lahai-roi",
    fed: "federation",
    digital: "digitaltube",
    tube: "digitaltube",
    old: "oldfont",
    sol: "solaris",
    rag: "ragunna",
    sep: "septimont",
  };
  return aliases[norm] || "auto";
}
