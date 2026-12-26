# 鸣潮文字识别台 · WuWaFontOCR

零后端服务器、浏览器本地推理的《鸣潮》架空文字 OCR 识别与反向 TTF 实时校对网页工具，由 **《[鸣潮百科](https://wuwa.huijiwiki.com/)》协作组** 出品，专为独立在线使用与灰机 Wiki `<iframe>` 嵌入设计。

- **在线使用（GitHub Pages）**：[wuwapedia.github.io/WuWaFontOCR](https://wuwapedia.github.io/WuWaFontOCR/)
- **Wiki 页面**：《[鸣潮百科](https://wuwa.huijiwiki.com/)》[文字对照表](https://wuwa.huijiwiki.com/p/830) · [文字转换器](https://wuwa.huijiwiki.com/p/13817) · [字体考据分类](https://wuwa.huijiwiki.com/p/1382)
- **姊妹项目**：
  - [WuWaFontConverter](https://github.com/WuWaPedia/WuWaFontConverter)（[在线转换器](https://wuwapedia.github.io/WuWaFontConverter/)）
  - [WuWaFontOCR-skill](https://github.com/WuWaPedia/WuWaFontOCR-skill)（AI Agent 专用 Skill，同步搭载 Route 2.5 模型）

---

## 界面预览

| 桌面浅色模式 | 桌面深色模式（与 Wiki 同步） | 移动端触控适配 |
| --- | --- | --- |
| ![桌面浅色模式](preview_live_webgpu.png) | ![桌面深色模式](preview_dark.png) | ![移动端深色模式](preview_mobile.png) |

---

## 核心特性

- **统一浅色 / 灰机风深色双主题（与 Wiki 实时同步）**：浅色模式采用柔和画廊浅石底画布 + 纯白校对纸面，深色模式采用灰机风格中性炭黑面板 + 深岩画布，反向 TTF 预览条随主题自动适配；支持 `?theme=light|dark|auto`、顶栏一键切换、`⚙` 三态选择（`跟随 Wiki / 浅色 / 深色`）、同源父页面类名监听，以及 `postMessage({ type: 'wuwa-ocr-theme', theme })` 跨源无刷新同步。
- **零后端 · 本地隐私极速推理**：内置离线 `onnxruntime-web@1.20.1`（`vendor/ort/`）与多镜像 CDN 回退，默认以 **WASM SIMD** 推理（适配 0.9–1.5 MB INT8 轻量模型，热启 ~1.0s、双行识别 ~105 ms；支持 `?ep=webgpu` 按需切换 WebGPU），图片全程保留在本地浏览器，不上传服务器。
- **超轻首屏 + IndexedDB 离线缓存**：启动仅拉取 ~0.94 MB 字体路由器 `font_cls.onnx`（9 类：7 套鸣潮文字 + 普通 UI + 暂无对照伪文字），各语系识别专家模型 `rec_<font>.onnx` 按需懒加载并持久化到 IndexedDB（按 `manifest.updated_at` 自动刷新版本）。
- **自动检测 + 手动 4 点透视拉平 + Route 2.5 极难场景救援**：
  - 内置 `det.onnx` 一键自动检出文本框；暗底低对比度拉伸与 2×2 重叠分块微缩字检测自动兜底；
  - 针对大角度斜体 2D PV 纸张（`-35°..+35°`）自动触发去斜 TTA，针对超宽微缩长行（`w/h > 14`）自动触发滑动窗口 CTC 拼接；
  - 面对倾斜路牌或异形铭文，可直接拖拽 **4 点透视选框 + 精确 Homography 拉平**（带角点放大镜）。
- **逐字置信晶格 + Top-3 纠错 + 反向 TTF 实时对照**：
  - 每字按校准置信度标记（绿 `≥90%` / 琥珀 `55–90%` / 红 `<55%`），`wuwa_prob < 0.50` 时弹出未破译/普通 UI 预警；
  - 点击任意字块或矫正原图，弹出单字放大图 + Top-3 候选与对应鸣潮 `.ttf` 字形；
  - 译文输入框与下方反向 TTF 预览条双向同步，支持一键复制纯文本、Markdown 对照表与 Character Lattice JSON。
- **移动端触控适配**：窄屏自动切换为 3 行易点顶栏、画布下方双排无横滑工具条、双指捏合缩放/平移、24px 大热区角点拖拽与底部弹出式 Top-3 核对抽屉。

---

## 支持的 7 套鸣潮文字

| ID | 中文名 | 英文名 | 对照字符集 |
| --- | --- | --- | --- |
| `solaris` | 索拉里斯通用体 | WuWa Solaris Universal | `A–Z`、`, . : ; / ( ) [ ]` |
| `ragunna` | 拉古那花体 | WuWa Ragunna Decorated | `A–Z`（含 `H/h` 双字形） |
| `septimont` | 七丘文字 | WuWa Septimont Digital | `A–Z`（不含 `J`、`Z`） |
| `lahai-roi` | 拉海洛文字 | WuWa Lahai-Roi Regular | `0–9`、`A–Z`、`% .`、`Δ Θ Μ Π Σ Φ Ψ`、`∂`、`𝑋` |
| `federation` | 联邦文字 | WuWa Federation | `A–Z`、`.` |
| `digitaltube` | 鸣潮数码管 | WuWa Digital Tube | `0–9` |
| `oldfont` | 鸣潮旧体 | WW Old Font | `A–Z` 及常用标点 |

> 对瑝珑、稷廷、隧者/隧群、几何方块、苇原等《鸣潮百科》标注为**暂无对照关系**的文字，路由器会自动提示低置信预警，请勿强行猜词。

---

## URL 查询参数

| 参数 | 说明 | 示例 |
| --- | --- | --- |
| `?embed=1` | 启用紧凑型灰机 Wiki `<iframe>` 嵌入布局，并通过 `postMessage({ type: 'wuwa-ocr-height', height })` 自动同步高度 | `?embed=1` |
| `?theme=<mode>` | 指定主题（`auto` 跟随 Wiki/系统、`light` 浅色、`dark` 深色，兼容 `day/night` 与 `?dark=1`） | `?theme=dark` |
| `?font=<id>` | 预设目标字体（`auto`、`federation`、`solaris`、`lahai-roi`、`ragunna`、`septimont`、`digitaltube`、`oldfont`） | `?font=federation` |
| `?models=<url>` | 指定自定义 ONNX 模型目录或 CDN 镜像（英文逗号分隔多个备用镜像） | `?models=./models/` |
| `?ort=<url>` | 可选，自定义 `onnxruntime-web` 静态目录（默认内置 `./vendor/ort/`） | `?ort=./vendor/ort/` |
| `?ep=<backend>` | 可选，指定推理后端（默认 `wasm` 秒开最快；可传 `webgpu` 启用 WebGPU） | `?ep=webgpu` |
| `?sample=<id>` | 页面载入后自动生成一张带透视倾角的测试示例图 | `?sample=federation` |

---

## 灰机 Wiki `<iframe>` 嵌入代码（高度 + 深浅主题自动同步）

将下方片段复制到支持 `<iframe>` 的灰机 Wiki 页面或 Widget，即可自动适配当前浅色/深色主题并在切换时无刷新同步：

```html
<iframe
  id="wuwa-font-ocr-frame"
  src="https://wuwapedia.github.io/WuWaFontOCR/?embed=1&font=auto&theme=auto"
  title="鸣潮文字识别台"
  style="width:100%; min-height:560px; border:0; border-radius:10px; background:transparent;"
  allow="clipboard-read; clipboard-write"
  loading="lazy"
></iframe>
<script>
  (function () {
    var frame = document.getElementById("wuwa-font-ocr-frame");
    if (!frame) return;

    function detectWikiTheme() {
      var r = document.documentElement, b = document.body;
      var cls = (r.className || "") + " " + ((b && b.className) || "");
      var dt = (r.getAttribute("data-theme") || r.getAttribute("data-bs-theme") || "").toLowerCase();
      if (dt === "dark" || dt === "night" || /\b(skin-theme-clientpref-night|theme-dark|huiji-dark|dark-mode|dark)\b/i.test(cls)) {
        return "dark";
      }
      if (dt === "light" || dt === "day" || /\b(skin-theme-clientpref-day|theme-light|light-mode)\b/i.test(cls)) {
        return "light";
      }
      var bg = getComputedStyle(b || r).backgroundColor || "";
      var m = bg.match(/\d+/g);
      if (m && m.length >= 3) {
        var lum = 0.299 * Number(m[0]) + 0.587 * Number(m[1]) + 0.114 * Number(m[2]);
        return lum < 128 ? "dark" : "light";
      }
      return "auto";
    }

    function syncTheme() {
      if (!frame.contentWindow) return;
      frame.contentWindow.postMessage({ type: "wuwa-ocr-theme", theme: detectWikiTheme() }, "*");
    }

    frame.addEventListener("load", syncTheme);
    if (typeof MutationObserver !== "undefined") {
      new MutationObserver(syncTheme).observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["class", "data-theme", "data-bs-theme", "style"]
      });
    }

    window.addEventListener("message", function (e) {
      if (!e.data || e.data.type !== "wuwa-ocr-height") return;
      if (Number(e.data.height) > 200) {
        frame.style.height = Math.ceil(Number(e.data.height)) + "px";
      }
    });
  })();
</script>
```

---

## 本地开发与预览

```bash
python -m http.server 8080
# 浏览器打开 http://127.0.0.1:8080/
```

---

## 致谢与协议

- 7 套鸣潮文字对照表与字体文件来自 **《[鸣潮百科](https://wuwa.huijiwiki.com/)》协作组** 与 [WuWaFontConverter](https://github.com/WuWaPedia/WuWaFontConverter)（字体分享来源：言语关系、鸟居枫）。
- 本项目代码采用 [MIT License](LICENSE) 开源。
