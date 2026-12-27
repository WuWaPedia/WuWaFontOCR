# 鸣潮文字识别台 · WuWaFontOCR

零后端服务器、浏览器本地推理的《鸣潮》架空文字 OCR 识别与反向 TTF 实时校对网页工具，由 **《[鸣潮百科](https://wuwa.huijiwiki.com/)》[协作组](https://github.com/WuWaPedia)** 开发，专为独立在线使用设计。

- **[鸣潮百科](https://wuwa.huijiwiki.com/)**：[文字对照表](https://wuwa.huijiwiki.com/p/830) · [文字转换器](https://wuwa.huijiwiki.com/p/13817) · [文字识别台](https://wuwa.huijiwiki.com/p/39079) · [字体考据](https://wuwa.huijiwiki.com/p/1382)
- **GitHub Pages**：[wuwapedia.github.io/WuWaFontOCR](https://wuwapedia.github.io/WuWaFontOCR/)
- **姊妹项目**：
  - [WuWaFontConverter](https://github.com/WuWaPedia/WuWaFontConverter)（[GitHub Pages](https://wuwapedia.github.io/WuWaFontConverter/)）
  - [WuWaFontOCR-skill](https://github.com/WuWaPedia/WuWaFontOCR-skill)（AI Agent 专用 Skill，同步搭载 Route 2.5 模型）

---

## 界面预览

| 桌面浅色模式 | 桌面深色模式（与[鸣潮百科](https://wuwa.huijiwiki.com/)同步） | 移动端触控适配 |
| --- | --- | --- |
| ![桌面浅色模式](preview_live_webgpu.png) | ![桌面深色模式](preview_dark.png) | ![移动端深色模式](preview_mobile.png) |

---

## 核心特性

- **统一浅色 / 深色双主题**：浅色模式采用柔和画廊浅石底画布 + 纯白校对纸面，深色模式采用灰机风格中性炭黑面板 + 深岩画布，反向 TTF 预览条随主题自动适配；支持 `?theme=light|dark|auto`、顶栏一键切换、`⚙` 三态选择（`跟随系统 / 浅色 / 深色`）、同源父页面类名监听，以及 `postMessage({ type: 'wuwa-ocr-theme', theme })` 跨源无刷新同步。
- **零后端 · 本地隐私极速推理**：内置离线 `onnxruntime-web@1.20.1`（`vendor/ort/`）与多镜像 CDN 回退，默认以 **WASM SIMD** 推理（适配 0.9–1.5 MB INT8 轻量模型，热启 ~1.0s、双行识别 ~105 ms；支持 `?ep=webgpu` 按需切换 WebGPU），图片全程保留在本地浏览器，不上传服务器。
- **超轻首屏 + IndexedDB 离线缓存**：启动仅拉取 ~0.94 MB 字体路由器 `font_cls.onnx`（9 类：7 套鸣潮文字 + 普通 UI + 暂无对照伪文字），各语系识别专家模型 `rec_<font>.onnx` 按需懒加载并持久化到 IndexedDB（按 `manifest.updated_at` 自动刷新版本）。
- **自动检测 + 手动 4 点透视拉平 + Route 2.5 极难场景救援**：
  - 内置 `det.onnx` 一键自动检出文本框；暗底低对比度拉伸与 2×2 重叠分块微缩字检测自动兜底；
  - 针对大角度斜体 2D PV 纸张（`-35°..+35°`）自动触发去斜 TTA，针对超宽微缩长行（最高 `8192px`、`w/h > 14`）自动触发滑动窗口 CTC 拼接，并对 `<14px` 极小字提供双三次插值 + 限幅锐化增强（可在 `⚙` 中开关）；
  - **竖排文字自动识别 + 多行段落一键「拆行」**：自动判别自上而下正立竖排灯牌与 ±90° 旋转竖字并重组水平对照条；框选多行说明文字后点击底部 `拆行` 可自动按行切分；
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

> 对瑝珑、稷廷、隧者/隧群、几何方块、苇原等《[鸣潮百科](https://wuwa.huijiwiki.com/)》标注为 **暂无对照关系** 的文字，路由器会自动提示低置信预警，请勿强行猜词。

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

## 本地开发与预览

```bash
python -m http.server 8080
# 浏览器打开 http://127.0.0.1:8080/
```

---

## 致谢与协议

- 文字转换架构出自 **《[鸣潮百科](https://wuwa.huijiwiki.com/)》[协作组](https://github.com/WuWaPedia)**（[WuWaFontConverter](https://github.com/WuWaPedia/WuWaFontConverter)），字体文件来自[鸟居枫](https://space.bilibili.com/10599)、[言语关系](https://space.bilibili.com/379335206)。
- 本项目代码采用 [MIT License](LICENSE) 开源。
<hr>
<p align="center">
  <strong>欢迎关注<a href="https://wuwa.huijiwiki.com/wiki/首页">《鸣潮百科》灰机wiki</a></strong><br>
  <a href="https://wuwa.huijiwiki.com/wiki/首页">
    <img src="https://raw.githubusercontent.com/WuWaPedia/.github/refs/heads/main/profile/MCBK-Shurikenmaru.png" alt="鸣潮百科">
  </a>
</p>
<p align="center"><strong>玩家共建的百科全书 · 索拉里斯的<a href="https://wuwa.huijiwiki.com/wiki/分类:杂谈" title="分类:杂谈">杂学</a>中心</strong></p>
