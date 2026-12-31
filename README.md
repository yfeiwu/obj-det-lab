# obj-det-lab · 识物实验室

[中文](#中文) · [English](#english)

一个写给初学者的单页互动教学网站：既用真实模型演示**目标检测**，也把“一张图里有什么、在哪里、有多大把握”这件事拆开讲清楚——把 8400 个候选框一路看到最终几个干净的检测结果。支持**中英双语**切换，语言选择保存在本地浏览器。

所有推理都在浏览器本地完成（ONNX Runtime Web；YOLOv8n / SSDLite320 / Faster R-CNN 三种检测模型可随时切换对比），图片不会上传到任何服务器。

## 中文

### 快速开始

```bash
npm install
npm run dev        # 本地开发，默认 http://127.0.0.1:5174
npm run build      # 构建到 dist/（含离线模型、ONNX Runtime、字体、示例图）
npm run preview    # 预览构建产物 http://127.0.0.1:4174
npm run qa         # 冒烟测试（需先启动 preview，参见下文「测试」）
```

> 构建脚本采用 `vite build && node scripts/copy-public.mjs`：`vite.config.js` 设置了 `publicDir: false`，静态资源在构建后由跨平台 Node 脚本复制进 `dist/`，不依赖 POSIX `cp`；开发模式下由 `servePublicInDev` 中间件托管 `public/`（并补齐 `.wasm`、`.onnx`、`.mjs` 的 MIME 类型）。站点内全部资源使用相对路径、`base` 为 `'./'`，`dist/` 放在域名根目录或任意子路径下都可以。
>
> ONNX Runtime 的胶水代码里带有一句 `new URL('ort-wasm-simd-threaded.wasm', import.meta.url)`，Vite 会把它当成资源再产出一份带 hash 的 wasm；运行时实际从 `public/vendor/ort/` 加载（见 `src/detector.js` 的 `wasmPaths`），所以 `vite.config.js` 里的 `dropBundledOrtWasm` 插件会把这份多余副本从产物中剔除。

### 在线演示（GitHub Pages）

仓库已配置 `.github/workflows/deploy.yml`：推送到 `main` 分支后，GitHub Actions 会自动执行 `npm ci && npm run build`，并把 `dist/` 发布到 GitHub Pages。

- 首次使用前，在仓库 **Settings → Pages → Build and deployment** 中把 **Source** 设为 **GitHub Actions**（如果已通过 API 开启则可跳过）。
- 发布完成后，演示地址为：`https://yfeiwu.github.io/obj-det-lab/`
- 也可以在 Actions 页面手动触发 `workflow_dispatch` 重新部署。

### 页面上有什么

| 小节 | 内容 |
| --- | --- |
| 语言切换 | 顶栏「中 / EN」按钮，整站静态文案与交互反馈即时切换，并记忆到 `localStorage`（键名 `obj-det-lab-lang`） |
| 首屏 | 标题、主行动按钮、在示例图上叠加的检测框（人 90% / 雨伞 73% / 卡车 29%）、检测结果浮卡与四项关键数字（80 类、8400 个候选框、3.2M 参数、0 张图上传） |
| 01 检测控制台 | 上传照片或点选 8 张离线示例 → 真实推理（模型栏可在 **YOLOv8n / SSDLite320 / Faster R-CNN** 间切换，同一张图重跑推理对比）：原图画布叠加检测框与置信度、与模型输入同尺寸的 letterbox 输入预览（展示补边填充）、**置信度阈值**与 **IoU 阈值**滑块、**NMS 开关**（关闭后直接看到过阈值的全部候选框叠加）、结果列表与画面点选联动（显示候选框编号、来自哪张网格的第几行第几列、原图坐标）、**“模型的视力测试”**（原图 / 马赛克 32×32 / 黑白 / 模糊，重跑推理对比变化），以及把一次检测拆成“缩放补边 → 一次前向 → 扣扳机 → NMS 去重”四步 |
| 02 核心概念 | 分类 / 检测 / 分割三张任务卡对比（回答的问题、输出什么、示例）、IoU 公式，以及四张事实卡（框的表示 `x1, y1, x2, y2`、类别编号 `0–79`、置信度 `0–1`、输出维度 `× 8400`） |
| 03 网格与尺度 | 当前输入“在模型眼里的样子”：640×640 输入上叠加 80×80、40×40、20×20 三种网格，鼠标悬停任一格显示行、列、格子的像素大小与格子中心坐标，并解释 8400 = 6400 + 1600 + 400 的来源与三种尺度的分工 |
| 04 NMS 实验室 | **IoU 计算器**：拖动 A、B 两个框，实时显示交集面积、并集面积、IoU 读数与“是否会被抑制”的判定；**NMS 逐步演练**：5 个分数不同的候选框，每点一次“下一步”保留当前最高分框并抑制与它 IoU 超阈值的框，右侧同步输出每一步的比较日志与最终汇总；两个模块共用同一个 IoU 阈值滑块 |
| 05 小测 | 5 道选择题，作答即给出解释，统计答对题数并给出分档反馈 |
| 06 术语表 | 8 条初学者常见术语的可折叠解释 |

### 跨站联动 · AI 视觉三站

本页与另外两个实验室同属「AI 视觉三站」，页面最上方的深色系列条可随时互相跳转：

| 站点 | 实验室 | 回答的问题 |
| --- | --- | --- |
| [img-cls-lab](https://yfeiwu.github.io/img-cls-lab/) | 识相实验室（分类） | 它是什么 |
| [obj-det-lab](https://yfeiwu.github.io/obj-det-lab/) | 识物实验室（检测） | 它在哪里 |
| [seg-lab](https://yfeiwu.github.io/seg-lab/) | 像素实验室（分割） | 精确到像素 |

结果区底部的「同一张图，换个实验室接着看」会把当前图片一起带到目标站，并用那一站的模型重新处理：

- 示例图或已经存在于网址里的图片：通过 `?img=<绝对地址>&from=<来源站>` 传递，目标页 `fetch` 成 blob 后加载；
- 本地上传的图片：压缩为长边 ≤ 1280 的 JPEG data URL，写入 `localStorage`（键 `vision-labs:handoff`，同一浏览器、同一域名下三站共享），目标页读取后立即删除——全程不经过服务器；
- 当前语言用 `?lang=en` 随链接传递；到达后演示区上方会出现“这张图片来自 ×× 实验室”的横幅，可一键换回默认示例。

实现集中在各仓库的 `src/labs.js`（系列条高亮、接力链接拼装、上传图交接、到达横幅），`index.html` 只增加顶部系列条、到达横幅与结果区的两个接力链接。

### 目录结构

```
index.html                    单页结构（含内联 SVG 图示与 data-i18n 标注）
.github/workflows/deploy.yml  GitHub Pages 自动构建与部署
src/
  i18n.js                     中英双语词典与运行时（localStorage 记忆、语言切换事件）
  main.js                     页面外壳（导航高亮、滚动显现）与各模块启动
  labs.js                     跨站联动（系列条高亮、同图接力链接、上传图 localStorage 交接、到达横幅）
  models.js                   模型注册表（三个检测模型的权重、输入尺寸、补边颜色、归一化与文案 key）
  detector.js                 模型加载与切换、letterbox 预处理、推理、解码、NMS、结果渲染、示例切换与上传
  grid.js                     网格与尺度实验室（80 / 40 / 20 三种网格叠加与悬停查询）
  nms.js                      IoU 计算器与 NMS 逐步演练
  quiz.js                     小测
  utils.js                    通用工具（toast、图片读取、canvas 适配等）
  data/coco-classes.js        80 个 COCO 类别的中英文名称与配色
  style.css                   全套样式（含响应式断点 1180 / 1040 / 980 / 860 / 760 / 560 与英文排版适配）
public/
  model/yolov8n.onnx          YOLOv8n 的 ONNX 导出（离线加载，12.8 MB）
  model/ssdlite320.onnx       TorchVision SSDLite320（MobileNetV3-Large）导出，13.8 MB
  model/frcnn-mnv3-448.rpn.onnx   Faster R-CNN 主干 + FPN + RPN，5.2 MB
  model/frcnn-mnv3-448.roi.onnx   Faster R-CNN RoI 头（分类 + 回归），13.8 MB
  vendor/ort/                 ONNX Runtime Web 的 wasm 与胶水脚本（离线加载，约 15 MB 中的 14.8 MB wasm）
  samples/                    8 张示例照片（COCO val2017，已裁切压缩）
  fonts/                      得意黑、思源黑体可变字体、Space Grotesk、Instrument Serif（全部本地化）
  favicon.svg
scripts/
  copy-public.mjs             跨平台静态资源复制脚本（构建时调用）
  qa.mjs                      Playwright 冒烟测试脚本（覆盖桌面端完整流程）
  qa-models.mjs               Playwright 模型动物园测试（三模型切换、文案与流程、切回复用会话）
```

字体说明：`@fontsource/*` 仅用于获取 woff2 文件，运行时全部从 `public/fonts/` 离线加载，因此没有保留为 npm 依赖。

### 模型与实现说明

模型动物园（`src/models.js`）：三个模型共用同一个控制台、同一张输入图和同一套阈值 / NMS 控件；切换模型会重新加载对应权重并在同一张图上重跑推理，切回已加载过的模型直接复用内存里的会话。

| 模型 | 类型 / 来源 | 参数 | COCO box mAP | 权重 | 输入 | 浏览器实测推理 |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8n | 单阶段 · 无锚框 · Ultralytics | 3.2M | 37.3 | 12.8 MB | 640 | 约 0.4–1.0 s |
| SSDLite320 | 单阶段 · 锚框 · TorchVision（MobileNetV3-Large 主干） | 3.4M | 21.3 | 13.8 MB | 320 | 约 0.3 s |
| Faster R-CNN | 两阶段 · TorchVision（MobileNetV3-Large-FPN 主干） | 19.4M | 32.8 | RPN 5.2 MB + RoI 头 13.8 MB | 448 | RPN 约 0.5–0.7 s + RoI 头约 0.3–0.5 s（含 JS NMS 端到端约 1.6 s） |

- SSDLite320：TorchVision `ssdlite320_mobilenet_v3_large(COCO_V1)` 导出。输入 320，按 ImageNet 均值 `[0.485,0.456,0.406]` / 标准差 `[0.229,0.224,0.225]` 逐通道归一化，空边按 TorchVision 的做法补零（等价于先用均值色 `[124,116,104]` 补边再归一化）；输出 `boxes [3234,4]` 与 `scores [3234,80]`（已去掉背景类），页面侧只做阈值过滤、类内 NMS 与坐标还原。
- Faster R-CNN：TorchVision `fasterrcnn_mobilenet_v3_large_fpn(COCO_V1)` 拆成两个 ONNX 文件。`frcnn-mnv3-448.rpn.onnx` 是主干 + FPN + RPN，输出 `proposals`、`objectness [N]` 与 5 个尺度的 `feat0..4 [1,256,h,w]`；`frcnn-mnv3-448.roi.onnx` 接收特征图与动态数量的 `boxes [B,4]`，输出 `boxes_out [B,80,4]` 与 `scores_out [B,80]`。页面侧按 TorchVision 默认超参串联：objectness > 0.01 取前 2000 → 类无关 NMS（IoU 0.7）→ 留 200 个候选区域 → RoI 头 → 每个（区域, 类别）组合过置信度阈值 → 类内 NMS → 最多保留 100 个框。拆成两个文件是因为送进 RoI 头的区域数是动态的，在浏览器里用 JS 做类无关 NMS 最直接。
- YOLOv8n（COCO 80 类，默认模型），经 Ultralytics 以 `YOLO('yolov8n.pt').export(format='onnx', imgsz=640, opset=12)` 本地导出；输入 `images [1, 3, 640, 640]`，输出 `output0 [1, 84, 8400]`（`cx, cy, w, h` + 80 个类别分数，**没有** objectness 通道；解码时兼容 `[1, 8400, 84]` 的转置布局）。
- 预处理：letterbox——等比缩放到模型输入的长边（YOLOv8n 640、SSDLite320 320、Faster R-CNN 448），空出的地方按模型补边（YOLOv8n 用灰色 `#727272`，两个 TorchVision 模型用 ImageNet 均值色 `[124,116,104]`）；随后 YOLOv8n 直接除以 255，SSDLite320 / Faster R-CNN 按 ImageNet 均值与标准差逐通道归一化，统一写成 Float32 NCHW `[1, 3, S, S]`（S 为模型输入尺寸）。变换参数（`scale, padX, padY`）保留下来用于把框映射回原图坐标。“视力测试”的三种变体都在这一步用 canvas 预先处理：32×32 马赛克、灰度、模糊。
- 解码：8400 个 anchor 各自取 80 类里分数最高的一类（`ix` 数组保存 `cx, cy, w, h, score, cls`）→ 置信度阈值过滤 → 按分数降序 → 类内贪心 NMS（与已保留同类框 `IoU > 阈值` 即抑制，开启时最多保留 100 个框；关闭时直接展示过阈值的前 120 个候选框）。
- 8400 的来源：80×80（步长 8，6400 个）+ 40×40（步长 16，1600 个）+ 20×20（步长 32，400 个）。`anchorToCell(anchor)` 可以把任一候选框反查回网格尺寸、行列号与格子中心，用于点选检测框后显示“来自 20×20 网格 · 第 10 行第 10 列”。
- 推理与后处理分离：置信度 / IoU 滑块与 NMS 开关只重算后处理（`computeDetections()` + `refreshAll()`），不会重跑模型；切换图片或切换“视力测试”模式才会重新推理（`runInference()` 内做了忙状态与排队，避免并发推理互相覆盖）。
- 运行时：`onnxruntime-web`（v1.31，`onnxruntime-web/wasm` 入口）的 WASM 后端，`numThreads = 1`、`proxy = false`，`wasmPaths` 指向 `vendor/ort/`——单线程不需要 `SharedArrayBuffer`，所以站点在 GitHub Pages 这类没有 COOP / COEP 跨源隔离头的环境下也能直接运行。
- 双语机制：`src/i18n.js` 维护 `zh` / `en` 两套完整文案；`index.html` 通过 `data-i18n`、`data-i18n-html`、`data-i18n-attr` 标注静态节点；各模块监听 `obj-det-lab:lang` 事件重渲染动态文案与 canvas（不重新加载模型）。检测结果按语言切换主 / 副类别名，保留中英对照。

### 测试

```bash
npm run build
npm run preview                      # 终端 A：http://127.0.0.1:4174
npm run qa                           # 终端 B：默认测 http://127.0.0.1:4174
QA_URL=http://127.0.0.1:5174/ npm run qa   # 也可以测 dev 服务器
```

`scripts/qa-models.mjs`（`node scripts/qa-models.mjs`，同样需要先启动 preview）额外覆盖模型动物园 13 项：默认 YOLO、切 SSDLite320 与 Faster R-CNN、文案 / 统计标签 / 流程切换、点选来源（锚框 / RPN 候选）、滑块只重算后处理、切回复用会话、英文同步与零报错。

`scripts/qa.mjs` 用 Playwright 真实打开页面，检查 18 项：模型加载与首次推理、8 张示例图、置信度阈值只减不增、NMS 开关、点选联动、示例切换、视力测试重跑、网格悬停、IoU 拖拽、NMS 逐步演练与汇总、小测、中英切换、占位符替换、资源相对路径、页面零报错；截图写入 `test-results/`。首次使用需要 `npx playwright install chromium`，本机已有 Chromium 时可用 `CHROME_EXE` 指向可执行文件。

### 素材与致谢

- 模型：Ultralytics YOLOv8n 权重（AGPL-3.0），仓库内 `public/model/yolov8n.onnx` 为该权重的 ONNX 导出产物；SSDLite320 与 Faster R-CNN 权重来自 TorchVision（BSD-3-Clause，`SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`、`FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1`），仓库内为本地导出的 ONNX 产物。
- 运行时：onnxruntime-web（MIT）。
- 示例照片：COCO val2017 数据集图片（仅作教学演示，原图版权归各自 Flickr 作者所有）。
- 字体：得意黑 Smiley Sans（SIL OFL）、Noto Sans SC Variable、Space Grotesk（SIL OFL）、Instrument Serif（SIL OFL）。

### 许可

- 本仓库源码以 MIT 许可发布，见 `LICENSE`。
- `public/model/yolov8n.onnx` 由 Ultralytics YOLOv8n 导出，该模型权重及其衍生产物受 AGPL-3.0 约束：若整体再分发本站，请遵守 AGPL-3.0，或换成你有权分发的模型权重。
- `public/model/ssdlite320.onnx`、`public/model/frcnn-mnv3-448.rpn.onnx`、`public/model/frcnn-mnv3-448.roi.onnx` 由 TorchVision 预训练权重（BSD-3-Clause）导出，再分发时请保留其版权与许可声明。

### 说明

- 演示的目的是帮助理解原理，不追求“检测得最准”：低阈值、关闭 NMS 或马赛克模式下出现的一大片候选框、漏检与误检，页面都会如实展示，这本身也是关于模型局限性的教材。
- 首次打开默认加载 YOLOv8n（约 12.8 MB 模型 + 约 14.8 MB wasm）；切到 SSDLite320 或 Faster R-CNN 时才下载对应权重（13.8 MB / 19 MB）。没有 GPU 时单次推理约 0.3–1 秒（Faster R-CNN 含 JS NMS 约 1–2 秒），之后调整阈值不重新推理，即时响应。

---

## English

A single-page interactive teaching site for beginners: it demonstrates real **object detection** in the browser and unpacks what “what is in this image, where is it, and how confident is the model” really means — following 8,400 candidate boxes all the way down to the few clean detections that survive. The entire site supports **Chinese / English** switching, remembered locally in the browser.

All inference runs locally in your browser (ONNX Runtime Web, with three switchable detectors — YOLOv8n, SSDLite320 and Faster R-CNN); images are never uploaded to any server.

### Quick start

```bash
npm install
npm run dev        # local dev server at http://127.0.0.1:5174
npm run build      # build to dist/ (offline model, ONNX Runtime, fonts, samples)
npm run preview    # preview the build at http://127.0.0.1:4174
npm run qa         # smoke test (start preview first — see “Testing” below)
```

> The build script is `vite build && node scripts/copy-public.mjs`. Because `vite.config.js` sets `publicDir: false`, static assets are copied into `dist/` by a cross-platform Node script rather than POSIX `cp`; in development, the `servePublicInDev` middleware serves `public/` (and supplies MIME types for `.wasm`, `.onnx`, `.mjs`). All resources use relative paths with `base: './'`, so `dist/` works both at a domain root and under any subpath.
>
> ONNX Runtime’s glue code contains `new URL('ort-wasm-simd-threaded.wasm', import.meta.url)`, which Vite treats as an asset and emits again with a hash. At runtime the wasm is loaded from `public/vendor/ort/` instead (see `wasmPaths` in `src/detector.js`), so the `dropBundledOrtWasm` plugin in `vite.config.js` removes that redundant copy from the build output.

### Live demo (GitHub Pages)

`.github/workflows/deploy.yml` builds and publishes `dist/` on every push to `main` via `npm ci && npm run build`.

- Demo URL: `https://yfeiwu.github.io/obj-det-lab/`
- If needed, set **Settings → Pages → Build and deployment → Source** to **GitHub Actions**.
- You can also trigger `workflow_dispatch` manually in the Actions tab.

### What is on the page

| Section | Content |
| --- | --- |
| Language switch | 「中 / EN」 in the header toggles all UI copy and interaction feedback instantly, persisted in `localStorage` (key `obj-det-lab-lang`) |
| Hero | Title, primary CTA, detection boxes overlaid on a sample photo (person 90% / umbrella 73% / truck 29%), a detection result card, and four key numbers (80 classes, 8,400 candidates, 3.2M parameters, 0 images uploaded) |
| 01 Live Demo | Upload a photo or pick one of 8 offline samples → real inference (a model bar switches between **YOLOv8n / SSDLite320 / Faster R-CNN** and re-runs on the same image): boxes and confidences drawn over the original image, a letterbox input preview at the model’s input size (showing the padding), **confidence** and **IoU** threshold sliders, an **NMS toggle** (switching it off reveals every candidate above the threshold at once), a results list linked to the canvas (candidate index, which grid cell it came from, original-image coordinates), **Model Vision Test** (original / 32×32 mosaic / grayscale / blur, rerunning inference), and a four-step breakdown of one detection: letterbox → one forward pass → thresholding → NMS |
| 02 Concepts | Classification / detection / segmentation cards (the question each answers, what it outputs, an example), the IoU formula, and four fact cards (box format `x1, y1, x2, y2`, class ids `0–79`, confidence `0–1`, output shape `× 8400`) |
| 03 Grid & Scale | How the current input looks **to the model**: 80×80, 40×40 and 20×20 grids overlaid on the 640×640 input, with hover showing row, column, cell pixel size and cell-centre coordinates, plus why 8400 = 6400 + 1600 + 400 and what each scale is responsible for |
| 04 NMS Lab | **IoU calculator**: drag boxes A and B and watch intersection, union, the IoU readout and the keep/suppress verdict update live; **step-by-step NMS**: five boxes with different scores, each “Next step” keeps the current top box and suppresses boxes whose IoU with it exceeds the threshold, with a running log and final summary; both share one IoU threshold slider |
| 05 Quiz | Five multiple-choice questions with instant explanations, score tracking and tiered feedback |
| 06 Glossary | Eight collapsible plain-language explanations of beginner terms |

### Cross-lab bridge · AI Vision Labs

This page is part of a three-lab computer-vision series; the dark strip at the very top links to the other two at any time:

| Site | Lab | Question |
| --- | --- | --- |
| [img-cls-lab](https://yfeiwu.github.io/img-cls-lab/) | Image classification | What is it? |
| [obj-det-lab](https://yfeiwu.github.io/obj-det-lab/) | Object detection | Where is it? |
| [seg-lab](https://yfeiwu.github.io/seg-lab/) | Instance segmentation | Which pixels? |

The "same image, another lab" links at the bottom of the result pane carry the current image across and re-run it with that lab's model:

- Sample images, or images already reachable by URL, are passed as `?img=<absolute-url>&from=<lab>`; the target page fetches them as a blob before loading.
- Locally uploaded images are compressed to a JPEG data URL (long side ≤ 1280) and written to `localStorage` (key `vision-labs:handoff`, shared by the three sites on the same origin); the target page consumes and removes it immediately — nothing is sent to a server.
- The language follows via `?lang=en`; on arrival a banner above the demo names the source lab and offers a one-click reset to the default sample.

The logic lives in each repo's `src/labs.js`; the page HTML only adds the top series strip, the arrival banner and the two bridge links.

### Project structure

```
index.html                    Single-page markup (inline SVG diagrams + data-i18n annotations)
.github/workflows/deploy.yml  GitHub Pages build & deploy workflow
src/
  i18n.js                     zh/en dictionaries and runtime (localStorage + language-change event)
  main.js                     Page chrome (nav highlighting, scroll reveal) and module bootstrap
  labs.js                     Cross-lab bridge (series strip, same-image links, localStorage handoff, arrival banner)
  models.js                   Model registry (weights, input size, pad colour, normalisation and copy keys for the three detectors)
  detector.js                 Model loading and switching, letterbox preprocessing, inference, decoding, NMS, rendering, samples, upload
  grid.js                     Grid & scale lab (80 / 40 / 20 grids and hover lookup)
  nms.js                      IoU calculator and step-by-step NMS
  quiz.js                     Quiz
  utils.js                    Utilities (toast, file reading, canvas fitting)
  data/coco-classes.js        Names and colours for the 80 COCO classes
  style.css                   Full stylesheet (responsive breakpoints + English typography)
public/
  model/yolov8n.onnx          YOLOv8n ONNX export (offline, 12.8 MB)
  model/ssdlite320.onnx       TorchVision SSDLite320 (MobileNetV3-Large) export, 13.8 MB
  model/frcnn-mnv3-448.rpn.onnx   Faster R-CNN backbone + FPN + RPN, 5.2 MB
  model/frcnn-mnv3-448.roi.onnx   Faster R-CNN RoI head (classification + regression), 13.8 MB
  vendor/ort/                 ONNX Runtime Web wasm and glue script (offline, 14.8 MB wasm)
  samples/                    8 sample photos (COCO val2017, cropped and compressed)
  fonts/                      Smiley Sans, Noto Sans SC Variable, Space Grotesk, Instrument Serif
  favicon.svg
scripts/
  copy-public.mjs             Cross-platform static asset copy used by build
  qa.mjs                      Playwright smoke test (desktop end-to-end flow)
  qa-models.mjs               Playwright model-zoo test (switching, copy and pipeline, cached switch-back)
```

Fonts: `@fontsource/*` is used only to obtain woff2 files; everything is loaded offline from `public/fonts/` at runtime, so these packages are not kept as npm dependencies.

### Model & implementation notes

Model zoo (`src/models.js`): the three models share one console, one input image and one set of threshold / NMS controls. Switching reloads the needed weights and re-runs inference on the same image; switching back to a model already loaded reuses its in-memory session.

| Model | Type / source | Params | COCO box mAP | Weights | Input | Measured in browser |
| --- | --- | --- | --- | --- | --- | --- |
| YOLOv8n | One-stage · anchor-free · Ultralytics | 3.2M | 37.3 | 12.8 MB | 640 | about 0.4–1.0 s |
| SSDLite320 | One-stage · anchors · TorchVision (MobileNetV3-Large backbone) | 3.4M | 21.3 | 13.8 MB | 320 | about 0.3 s |
| Faster R-CNN | Two-stage · TorchVision (MobileNetV3-Large-FPN backbone) | 19.4M | 32.8 | RPN 5.2 MB + RoI head 13.8 MB | 448 | RPN 0.5–0.7 s + RoI head 0.3–0.5 s (~1.6 s end to end with JS NMS) |

- SSDLite320 is exported from TorchVision `ssdlite320_mobilenet_v3_large(COCO_V1)`: input 320, per-channel normalization with ImageNet mean `[0.485,0.456,0.406]` / std `[0.229,0.224,0.225]`, padding zeros as TorchVision does (equivalent to padding with the mean colour `[124,116,104]` before normalizing); outputs `boxes [3234,4]` and `scores [3234,80]` (background already dropped), so the page only thresholds, applies per-class NMS and maps boxes back.
- Faster R-CNN is TorchVision `fasterrcnn_mobilenet_v3_large_fpn(COCO_V1)` split into two ONNX files: `frcnn-mnv3-448.rpn.onnx` (backbone + FPN + RPN, outputs `proposals`, `objectness [N]` and five scales of `feat0..4 [1,256,h,w]`) and `frcnn-mnv3-448.roi.onnx` (features + dynamic `boxes [B,4]` → `boxes_out [B,80,4]` and `scores_out [B,80]`). The page chains them with TorchVision defaults: objectness > 0.01 top 2,000 → class-agnostic NMS (IoU 0.7) → keep 200 proposals → RoI head → threshold every (proposal, class) score → per-class NMS → top 100. Two files are needed because the number of RoIs fed to the head is dynamic, and doing the class-agnostic NMS in JS is the most direct option in a browser.
- YOLOv8n (80 COCO classes, the default model), exported locally with Ultralytics via `YOLO('yolov8n.pt').export(format='onnx', imgsz=640, opset=12)`. Input `images [1, 3, 640, 640]`, output `output0 [1, 84, 8400]` (`cx, cy, w, h` + 80 class scores; there is **no** objectness channel; decoding also accepts the transposed `[1, 8400, 84]` layout).
- Preprocessing: letterbox — scale the longer side to the model input (YOLOv8n 640, SSDLite320 320, Faster R-CNN 448), pad the rest per model (grey `#727272` for YOLOv8n, ImageNet mean colour `[124,116,104]` for the two TorchVision models); YOLOv8n then divides by 255 while SSDLite320 / Faster R-CNN normalize per channel with the ImageNet mean and std, all written as Float32 NCHW `[1, 3, S, S]` (S = model input size). The transform (`scale, padX, padY`) is kept so boxes can be mapped back to original-image coordinates. The three Vision Test variants are applied on the canvas at this stage: 32×32 mosaic, grayscale, blur.
- Decoding: each of the 8,400 anchors takes its highest-scoring class (`ix` stores `cx, cy, w, h, score, cls`) → confidence threshold → descending sort → per-class greedy NMS (suppress a same-class box when `IoU > threshold` with an already-kept box; at most 100 kept when NMS is on; when off, the top 120 candidates above the threshold are shown as-is).
- Where 8,400 comes from: 80×80 (stride 8, 6,400) + 40×40 (stride 16, 1,600) + 20×20 (stride 32, 400). `anchorToCell(anchor)` maps any candidate back to grid size, row/column and cell centre, which powers “20×20 grid · row 10 · column 10” when a detection is selected.
- Inference and post-processing are separated: the confidence / IoU sliders and the NMS toggle only recompute post-processing (`computeDetections()` + `refreshAll()`) without rerunning the model; switching images or Vision Test modes reruns inference (`runInference()` guards against overlapping runs so concurrent results cannot overwrite each other).
- Runtime: `onnxruntime-web` (v1.31, `onnxruntime-web/wasm` entry) on the WASM backend with `numThreads = 1` and `proxy = false`, `wasmPaths` pointing at `vendor/ort/`. Single-threaded wasm needs no `SharedArrayBuffer`, so the site runs fine on GitHub Pages without COOP / COEP headers.
- i18n: `src/i18n.js` holds complete `zh` / `en` dictionaries. `index.html` marks static nodes with `data-i18n`, `data-i18n-html` and `data-i18n-attr`; modules listen for `obj-det-lab:lang` to re-render dynamic copy and canvases without reloading the model. Detection results swap primary and secondary class names by language, keeping bilingual labels.

### Testing

```bash
npm run build
npm run preview                            # terminal A: http://127.0.0.1:4174
npm run qa                                 # terminal B: tests http://127.0.0.1:4174 by default
QA_URL=http://127.0.0.1:5174/ npm run qa   # or point it at the dev server
```

`scripts/qa-models.mjs` (`node scripts/qa-models.mjs`, with preview running) adds 13 model-zoo checks: default YOLO, switching to SSDLite320 and Faster R-CNN, copy / stat labels / pipeline switching, selection source (anchor / RPN proposal), sliders only re-running post-processing, cached switch-back on reused sessions, English sync and zero errors.

`scripts/qa.mjs` drives a real browser through 18 checks: model load and first inference, 8 samples, confidence threshold is monotonic, NMS toggle, selection linkage, sample switching, Vision Test rerun, grid hover, IoU drag, step-by-step NMS and summary, quiz, zh/en switch, placeholder substitution, relative asset paths, and zero page errors; screenshots go to `test-results/`. Run `npx playwright install chromium` first, or point `CHROME_EXE` at a local Chromium/Chrome executable.

### Credits

- Models: Ultralytics YOLOv8n weights (AGPL-3.0), with `public/model/yolov8n.onnx` as their ONNX export; SSDLite320 and Faster R-CNN weights come from TorchVision (BSD-3-Clause, `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1` and `FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1`), shipped here as locally exported ONNX files.
- Runtime: onnxruntime-web (MIT).
- Sample photos: COCO val2017 images, for teaching purposes only; original photos remain copyright of their respective Flickr authors.
- Fonts: Smiley Sans / 得意黑 (SIL OFL), Noto Sans SC Variable, Space Grotesk (SIL OFL), Instrument Serif (SIL OFL).

### License

- The source code in this repository is released under the MIT License (see `LICENSE`).
- `public/model/yolov8n.onnx` is exported from Ultralytics YOLOv8n, whose weights and derivatives are subject to AGPL-3.0: if you redistribute the whole site, comply with AGPL-3.0 or substitute model weights you are entitled to redistribute.
- `public/model/ssdlite320.onnx`, `public/model/frcnn-mnv3-448.rpn.onnx` and `public/model/frcnn-mnv3-448.roi.onnx` are exported from TorchVision pretrained weights (BSD-3-Clause); keep their copyright and licence notices when redistributing.

### Note

- This demo is built for understanding, not for maximum accuracy: the wall of candidates at low thresholds, with NMS off, or under the mosaic mode, along with misses and false positives, is shown as-is — a useful lesson about model limitations.
- The first load uses YOLOv8n (about 12.8 MB of model plus 14.8 MB of wasm); SSDLite320 or Faster R-CNN weights (13.8 MB / 19 MB) are only downloaded when you switch to them. Without a GPU a single inference takes about 0.3–1 s (Faster R-CNN with JS NMS takes about 1–2 s), after which threshold changes are instant because the model is not rerun.
