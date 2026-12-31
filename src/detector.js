import * as ort from 'onnxruntime-web/wasm';
import { COCO_CLASSES, classColor } from './data/coco-classes.js';
import { $, $$, clamp, formatPct, toast, loadImage, wait, readFileAsDataURL, fitCanvas } from './utils.js';
import { t, getLang } from './i18n.js';
import { initLabs, takeArrival, fetchArrivalImage, makeShareDataUrl, labLabel, clearArrivalUrl } from './labs.js';
import { DET_MODELS, DEFAULT_MODEL_ID, getModel } from './models.js';

/* --------------------------------------------------------------------------
 * 常量
 * -------------------------------------------------------------------------- */
const NUM_CLASSES = 80;
const NUM_ANCHORS = 8400; // YOLOv8n: 80×80 + 40×40 + 20×20
const HEADS = [
  { n: 80, stride: 8, offset: 0 },
  { n: 40, stride: 16, offset: 6400 },
  { n: 20, stride: 32, offset: 8000 },
];
const DEFAULT_CONF = 0.25;
const DEFAULT_IOU = 0.45;
const MAX_KEEP = 100; // NMS 开启时最多保留的框数
const MAX_DRAW = 120; // NMS 关闭时最多展示的候选框数
const MAX_ROWS = 60; // 列表最多渲染的行数

// ImageNet 归一化（TorchVision 检测模型的标注预处理）
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

// 两阶段模型的固定超参（与 TorchVision Faster R-CNN 默认值一致）
const RPN_PRE_NMS = 2000; // objectness > 0.01 的候选里取前 2000
const RPN_POSITIVE_THR = 0.01;
const RPN_NMS_IOU = 0.7;

const SAMPLES = [
  { id: 'street', file: 'samples/street.jpg', nameKey: 'dyn.sampleStreet' },
  { id: 'dining', file: 'samples/dining.jpg', nameKey: 'dyn.sampleDining' },
  { id: 'dog', file: 'samples/dog.jpg', nameKey: 'dyn.sampleDog' },
  { id: 'living', file: 'samples/living.jpg', nameKey: 'dyn.sampleLiving' },
  { id: 'bedroom', file: 'samples/bedroom.jpg', nameKey: 'dyn.sampleBedroom' },
  { id: 'tennis', file: 'samples/tennis.jpg', nameKey: 'dyn.sampleTennis' },
  { id: 'crowd', file: 'samples/crowd.jpg', nameKey: 'dyn.sampleCrowd' },
  { id: 'baseball', file: 'samples/baseball.jpg', nameKey: 'dyn.sampleBaseball' },
];

/* --------------------------------------------------------------------------
 * 状态
 * -------------------------------------------------------------------------- */
const state = {
  modelId: DEFAULT_MODEL_ID,
  model: getModel(DEFAULT_MODEL_ID),
  rt: null, // 当前模型的运行时：{ kind, session(s), 输入输出名 }
  models: new Map(), // 已加载过的模型运行时（切回来不用重新下载）
  ready: false,
  switching: false,
  pendingModel: null,
  busy: false,
  pendingInfer: false,
  imageSeq: 0, // 图片 / 模型切换时自增，用来丢弃过期的推理结果

  image: null,
  tagKind: 'sample',
  tagSample: SAMPLES[0],
  bridgeFrom: null, // 跨站带入的来源实验室 id
  share: null, // 当前图片如何传给另外两站：{kind:'url',url} | {kind:'data',dataUrl} | null
  variant: 'normal',
  letterbox: { scale: 1, padX: 0, padY: 0, drawW: 640, drawH: 640 },
  timing: { pre: 0, infer: 0 },

  work: null,
  workCtx: null,
  inputData: null,

  // YOLOv8n：每个候选框（8400 个）各取分数最高的那一类
  ix: null,
  // 当前模型最近一次前向的原始输出，用来在拖动阈值时只重算后处理
  raw: null,
  // 两阶段模型的中间统计（RPN 锚框数、RoI 区域数）
  frcnn: { rpnAnchors: 0, roiCount: 0 },

  params: { conf: DEFAULT_CONF, iou: DEFAULT_IOU, nms: true },

  stats: { rawKey: 'demo.statRaw', rawValue: NUM_ANCHORS, filterKey: 'demo.statFilter', keepKey: 'demo.statKeep' },
  filteredCount: 0,
  detections: [], // 最终展示的框（NMS 开启 = 保留框；关闭 = 过阈值的前 MAX_DRAW 个）
  selected: -1,

  subscribers: [],
};

let labsCtl = null; // 跨站联动控制器，在 initDetector() 里赋值

/* --------------------------------------------------------------------------
 * 模型状态与错误
 * -------------------------------------------------------------------------- */
function setModelBadge(kind) {
  const badge = $('#modelBadge');
  const text = $('#modelStatusText');
  const pill = $('#navModelPill');
  const pillText = $('#navModelText');
  const keyMap = {
    loading: 'nav.modelLoading',
    ready: 'nav.modelReady',
    running: 'nav.modelRunning',
    error: 'nav.modelError',
  };
  if (badge) badge.dataset.state = kind;
  if (pill) pill.dataset.state = kind;
  const label = t(keyMap[kind] || keyMap.loading);
  if (text) text.textContent = label;
  if (pillText) pillText.textContent = label;
}

function showError(message) {
  $('#resultLoading').hidden = true;
  $('#resultLive').hidden = true;
  const errorBox = $('#resultError');
  errorBox.hidden = false;
  $('#errorText').textContent = message;
}

function showLive() {
  $('#resultLoading').hidden = true;
  $('#resultError').hidden = true;
  $('#resultLive').hidden = false;
}

function showLoading() {
  $('#resultError').hidden = true;
  $('#resultLive').hidden = true;
  $('#resultLoading').hidden = false;
}

/* --------------------------------------------------------------------------
 * 模型加载（onnxruntime-web / wasm 后端）
 * -------------------------------------------------------------------------- */
let ortConfigured = false;
function configureOrt() {
  if (ortConfigured) return;
  ortConfigured = true;
  ort.env.logLevel = 'error';
  ort.env.wasm.numThreads = 1; // 单线程：无需跨源隔离头（GitHub Pages 默认没有 COOP/COEP）
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = new URL('vendor/ort/', document.baseURI).href;
}

async function fetchSession(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`model fetch failed: ${url} HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  return ort.InferenceSession.create(buf, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
}

async function loadRuntime(model) {
  configureOrt();
  if (model.kind === 'frcnn') {
    // 两阶段模型拆成 RPN 与 RoI 头两个文件：先跑 RPN 提候选，再按候选数动态喂给 RoI 头
    const [rpn, roi] = await Promise.all([fetchSession(model.rpn), fetchSession(model.roi)]);
    const featNames = roi.inputNames.filter((n) => n.startsWith('feat'));
    return {
      kind: 'frcnn',
      rpn,
      roi,
      rpnInput: rpn.inputNames[0],
      featNames,
      roiBoxesName: 'boxes_out',
      roiScoresName: 'scores_out',
      input: model.input,
    };
  }
  const session = await fetchSession(model.files[0]);
  if (model.kind === 'ssd') {
    return {
      kind: 'ssd',
      session,
      inputName: session.inputNames[0],
      boxesName: 'boxes',
      scoresName: 'scores',
      input: model.input,
    };
  }
  return {
    kind: 'yolo',
    session,
    inputName: session.inputNames[0],
    outputName: session.outputNames[0],
    input: model.input,
  };
}

async function ensureModel(id) {
  if (state.models.has(id)) return state.models.get(id);
  const model = getModel(id);
  const rt = await loadRuntime(model);
  state.models.set(id, rt);
  return rt;
}

/* --------------------------------------------------------------------------
 * 工作画布：尺寸随模型输入而变（640 / 448 / 320）
 * -------------------------------------------------------------------------- */
function setupWorkBuffers(model) {
  const S = model.input;
  if (state.work.width !== S || state.work.height !== S) {
    state.work.width = S;
    state.work.height = S;
  }
  state.workCtx = state.work.getContext('2d', { willReadFrequently: true });
  state.inputData = new Float32Array(3 * S * S);
  const lb = $('#letterboxCanvas');
  if (lb && (lb.width !== S || lb.height !== S)) {
    lb.width = S;
    lb.height = S;
  }
  state.letterbox = { scale: 1, padX: 0, padY: 0, drawW: S, drawH: S };
}

/* --------------------------------------------------------------------------
 * 预处理：letterbox → S×S → NCHW Float32
 * 不同模型的差别只有三处：输入边长 S、补边颜色、归一化方式
 * -------------------------------------------------------------------------- */
function prepareInput(model) {
  const S = model.input;
  const img = state.image;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const scale = Math.min(S / w, S / h);
  const drawW = Math.max(1, Math.round(w * scale));
  const drawH = Math.max(1, Math.round(h * scale));
  const padX = Math.floor((S - drawW) / 2);
  const padY = Math.floor((S - drawH) / 2);

  const ctx = state.workCtx;
  ctx.filter = 'none';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = `rgb(${model.pad[0]}, ${model.pad[1]}, ${model.pad[2]})`;
  ctx.fillRect(0, 0, S, S);

  if (state.variant === 'blur') ctx.filter = 'blur(5px)';
  if (state.variant !== 'pixel') {
    ctx.drawImage(img, padX, padY, drawW, drawH);
    ctx.filter = 'none';
  } else {
    ctx.filter = 'none';
    // 马赛克：先缩到 32×32，再放大回补边后的区域
    const tiny = document.createElement('canvas');
    tiny.width = 32;
    tiny.height = 32;
    const tctx = tiny.getContext('2d');
    tctx.imageSmoothingEnabled = true;
    tctx.drawImage(img, 0, 0, 32, 32);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tiny, 0, 0, 32, 32, padX, padY, drawW, drawH);
    ctx.imageSmoothingEnabled = true;
  }

  if (state.variant === 'gray') {
    const region = ctx.getImageData(padX, padY, drawW, drawH);
    const d = region.data;
    for (let i = 0; i < d.length; i += 4) {
      const g = Math.round(0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]);
      d[i] = g;
      d[i + 1] = g;
      d[i + 2] = g;
    }
    ctx.putImageData(region, padX, padY);
  }

  // 读出像素 → NCHW
  const rgba = ctx.getImageData(0, 0, S, S).data;
  const out = state.inputData;
  const plane = S * S;
  if (model.norm === 'imagenet') {
    const [mr, mg, mb] = IMAGENET_MEAN;
    const [sr, sg, sb] = IMAGENET_STD;
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      out[i] = (rgba[p] / 255 - mr) / sr;
      out[plane + i] = (rgba[p + 1] / 255 - mg) / sg;
      out[2 * plane + i] = (rgba[p + 2] / 255 - mb) / sb;
    }
  } else {
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      out[i] = rgba[p] / 255;
      out[plane + i] = rgba[p + 1] / 255;
      out[2 * plane + i] = rgba[p + 2] / 255;
    }
  }
  return { scale, padX, padY, drawW, drawH };
}

/* --------------------------------------------------------------------------
 * YOLOv8n 解码：输出 [1, 84, 8400] → 每个候选框的 (cx, cy, w, h, 最高类别, 分数)
 * -------------------------------------------------------------------------- */
function decodeOutput(data, dims) {
  const channelFirst = dims.length === 3 && dims[1] === 4 + NUM_CLASSES;
  const chStride = channelFirst ? dims[2] : 1; // 跨一个通道的步长
  const anStride = channelFirst ? 1 : 4 + NUM_CLASSES; // 跨一个候选框的步长
  const anchors = channelFirst ? dims[2] : dims[1];
  const count = Math.min(anchors, NUM_ANCHORS);

  const ix = state.ix;
  for (let i = 0; i < count; i++) {
    const base = i * anStride;
    ix.cx[i] = data[base];
    ix.cy[i] = data[base + chStride];
    ix.w[i] = data[base + 2 * chStride];
    ix.h[i] = data[base + 3 * chStride];
    let bestCls = 0;
    let bestScore = -1;
    for (let c = 0; c < NUM_CLASSES; c++) {
      const s = data[base + (4 + c) * chStride];
      if (s > bestScore) {
        bestScore = s;
        bestCls = c;
      }
    }
    ix.score[i] = bestScore;
    ix.cls[i] = bestCls;
  }
  for (let i = count; i < NUM_ANCHORS; i++) ix.score[i] = 0;
  state.raw = { kind: 'yolo' };
}

/* --------------------------------------------------------------------------
 * SSDLite 解码：boxes [N, 4]（320 输入坐标）+ scores [N, 80]（已过 softmax，去掉了背景类）
 * -------------------------------------------------------------------------- */
function decodeSsd(result, rt) {
  const boxes = result[rt.boxesName];
  const scores = result[rt.scoresName];
  const n = boxes.dims[0];
  const c = scores.dims[1];
  state.raw = { kind: 'ssd', boxes: boxes.data, scores: scores.data, n, c };
}

/* --------------------------------------------------------------------------
 * Faster R-CNN 两阶段推理：
 *   1) RPN 一次前向 → 每个锚框的 objectness 与 proposal 坐标
 *   2) JS 里按 objectness 取前 2000 → 类无关 NMS(0.7) → 留 200 个 RoI
 *   3) RoI 头对 200 个区域做 RoIAlign → 80 类分类 + 边框回归
 * -------------------------------------------------------------------------- */
function iouXYXY(a, b) {
  const xx1 = Math.max(a[0], b[0]);
  const yy1 = Math.max(a[1], b[1]);
  const xx2 = Math.min(a[2], b[2]);
  const yy2 = Math.min(a[3], b[3]);
  const w = Math.max(0, xx2 - xx1);
  const h = Math.max(0, yy2 - yy1);
  const inter = w * h;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

async function runFrcnn(rt, model, tensor) {
  const ro = await rt.rpn.run({ [rt.rpnInput]: tensor });
  const proposals = ro.proposals;
  const objectness = ro.objectness;
  const props = proposals.data;
  const obj = objectness.data;
  const N = obj.length;
  state.frcnn.rpnAnchors = N;

  // 1) objectness 过阈值 → 取前 2000
  const cand = [];
  for (let i = 0; i < N; i++) if (obj[i] > RPN_POSITIVE_THR) cand.push(i);
  cand.sort((a, b) => obj[b] - obj[a]);
  if (cand.length > RPN_PRE_NMS) cand.length = RPN_PRE_NMS;

  // 2) 类无关 NMS（所有类别共用一套候选框，IoU 0.7）→ 留 postNms 个
  const kept = [];
  for (const i of cand) {
    const b = [props[i * 4], props[i * 4 + 1], props[i * 4 + 2], props[i * 4 + 3]];
    let dup = false;
    for (const k of kept) {
      if (iouXYXY(b, k.b) > RPN_NMS_IOU) {
        dup = true;
        break;
      }
    }
    if (!dup) {
      kept.push({ b });
      if (kept.length >= model.postNms) break;
    }
  }
  state.frcnn.roiCount = kept.length;

  if (!kept.length) {
    state.raw = { kind: 'frcnn', boxes: new Float32Array(0), scores: new Float32Array(0), b: 0, c: NUM_CLASSES };
    return;
  }

  // 3) RoI 头：喂入 FPN 特征 + 候选区域
  const B = kept.length;
  const boxesIn = new Float32Array(B * 4);
  kept.forEach((k, j) => boxesIn.set(k.b, j * 4));
  const feeds = { boxes: new ort.Tensor('float32', boxesIn, [B, 4]) };
  for (const name of rt.featNames) feeds[name] = ro[name];
  const bo = await rt.roi.run(feeds);
  const boxesOut = bo[rt.roiBoxesName]; // [B, 80, 4] 每个区域 × 每个类别的回归框（输入坐标）
  const scoresOut = bo[rt.roiScoresName]; // [B, 80] 每个区域 × 每个类别的 softmax 概率
  state.raw = {
    kind: 'frcnn',
    boxes: boxesOut.data,
    scores: scoresOut.data,
    b: boxesOut.dims[0],
    c: boxesOut.dims[1],
  };
}

/* --------------------------------------------------------------------------
 * 锚点索引 → 所属网格（80/40/20）与行列（仅 YOLOv8n 使用）
 * -------------------------------------------------------------------------- */
export function anchorToCell(anchor) {
  for (const head of HEADS) {
    if (anchor < head.offset + head.n * head.n) {
      const local = anchor - head.offset;
      return { n: head.n, stride: head.stride, row: Math.floor(local / head.n), col: local % head.n };
    }
  }
  return null;
}

/* --------------------------------------------------------------------------
 * 过滤 + NMS（同类之间比较 IoU）
 * 三个模型共用同一套「后处理」：先按置信度过阈值，再按类别做 NMS
 * -------------------------------------------------------------------------- */
function iouXYWH(a, b) {
  const ax1 = a.cx - a.w / 2;
  const ay1 = a.cy - a.h / 2;
  const ax2 = a.cx + a.w / 2;
  const ay2 = a.cy + a.h / 2;
  const bx1 = b.cx - b.w / 2;
  const by1 = b.cy - b.h / 2;
  const bx2 = b.cx + b.w / 2;
  const by2 = b.cy + b.h / 2;
  const iw = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const ih = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, ax2 - ax1) * Math.max(0, ay2 - ay1);
  const areaB = Math.max(0, bx2 - bx1) * Math.max(0, by2 - by1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function filterYolo(conf) {
  const ix = state.ix;
  const filtered = [];
  for (let i = 0; i < NUM_ANCHORS; i++) {
    if (ix.score[i] >= conf) {
      filtered.push({ anchor: i, cls: ix.cls[i], score: ix.score[i], cx: ix.cx[i], cy: ix.cy[i], w: ix.w[i], h: ix.h[i] });
    }
  }
  return filtered;
}

function filterSsd(conf) {
  const { boxes, scores, n, c } = state.raw;
  const filtered = [];
  // 每个锚框有 80 个类别分数（softmax），逐类过阈值
  for (let cls = 0; cls < c; cls++) {
    for (let i = 0; i < n; i++) {
      const s = scores[i * c + cls];
      if (s >= conf) {
        const x1 = boxes[i * 4];
        const y1 = boxes[i * 4 + 1];
        const x2 = boxes[i * 4 + 2];
        const y2 = boxes[i * 4 + 3];
        filtered.push({ anchor: i, cls, score: s, cx: (x1 + x2) / 2, cy: (y1 + y2) / 2, w: x2 - x1, h: y2 - y1 });
      }
    }
  }
  return filtered;
}

function filterFrcnn(conf) {
  const { boxes, scores, b, c } = state.raw;
  const filtered = [];
  // 每个 RoI × 每个类别 一个分数与一个回归框
  for (let j = 0; j < b; j++) {
    for (let cls = 0; cls < c; cls++) {
      const s = scores[j * c + cls];
      if (s >= conf) {
        const o = (j * c + cls) * 4;
        const x1 = boxes[o];
        const y1 = boxes[o + 1];
        const x2 = boxes[o + 2];
        const y2 = boxes[o + 3];
        filtered.push({ roi: j, cls, score: s, cx: (x1 + x2) / 2, cy: (y1 + y2) / 2, w: x2 - x1, h: y2 - y1 });
      }
    }
  }
  return filtered;
}

function computeDetections() {
  const { conf, iou, nms } = state.params;
  const model = state.model;
  if (!state.raw) return;
  let filtered;
  if (model.kind === 'yolo') filtered = filterYolo(conf);
  else if (model.kind === 'ssd') filtered = filterSsd(conf);
  else filtered = filterFrcnn(conf);
  filtered.sort((a, b) => b.score - a.score);

  let kept;
  if (nms) {
    kept = [];
    const byClass = new Map();
    for (const cand of filtered) {
      const prev = byClass.get(cand.cls);
      let duplicate = false;
      if (prev) {
        for (const k of prev) {
          if (iouXYWH(cand, k) > iou) {
            duplicate = true;
            break;
          }
        }
      }
      if (duplicate) continue;
      kept.push(cand);
      if (prev) prev.push(cand);
      else byClass.set(cand.cls, [cand]);
      if (kept.length >= MAX_KEEP) break;
    }
  } else {
    kept = filtered.slice(0, MAX_DRAW);
  }

  // 统计栏的标签与原始候选数随模型变化
  const sk = model.statKeys;
  let rawValue = NUM_ANCHORS;
  if (model.kind === 'ssd') rawValue = state.raw.n;
  else if (model.kind === 'frcnn') rawValue = state.frcnn.rpnAnchors;
  state.stats = {
    rawKey: sk.raw,
    rawValue,
    filterKey: sk.filter,
    keepKey: nms ? sk.keep : sk.keepOff,
  };

  state.filteredCount = filtered.length;
  state.detections = kept;
  state.selected = -1;
}

/* --------------------------------------------------------------------------
 * 绘制
 * -------------------------------------------------------------------------- */
function roundRect(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

function className(cls) {
  return getLang() === 'zh' ? COCO_CLASSES[cls][1] : COCO_CLASSES[cls][0];
}

function displayBox(det) {
  const lb = state.letterbox;
  const srcW = state.image.naturalWidth || state.image.width;
  const srcH = state.image.naturalHeight || state.image.height;
  const x1 = clamp((det.cx - det.w / 2 - lb.padX) / lb.scale, 0, srcW);
  const y1 = clamp((det.cy - det.h / 2 - lb.padY) / lb.scale, 0, srcH);
  const x2 = clamp((det.cx + det.w / 2 - lb.padX) / lb.scale, 0, srcW);
  const y2 = clamp((det.cy + det.h / 2 - lb.padY) / lb.scale, 0, srcH);
  return [x1, y1, x2, y2];
}

function renderStage() {
  if (!state.image) return;
  const wrap = $('#stageWrap');
  const canvas = $('#stageCanvas');
  const srcW = state.image.naturalWidth || state.image.width;
  const srcH = state.image.naturalHeight || state.image.height;
  if (!wrap || !canvas || wrap.clientWidth < 10) return;

  let dw = Math.max(200, wrap.clientWidth);
  let dh = dw * (srcH / srcW);
  const maxH = 540;
  if (dh > maxH) {
    dh = maxH;
    dw = maxH * (srcW / srcH);
  }
  const ctx = fitCanvas(canvas, Math.round(dw), Math.round(dh));
  ctx.drawImage(state.image, 0, 0, dw, dh);

  const S = dh / srcH; // 源图坐标 → 显示坐标
  const dets = state.detections;
  const { nms } = state.params;
  const sel = state.selected;

  // 1) 选中了某个检测：先画它的来源网格（仅 YOLOv8n 的候选框绑定在网格上）
  if (sel >= 0 && dets[sel] && state.model.kind === 'yolo' && dets[sel].anchor != null) {
    const cell = anchorToCell(dets[sel].anchor);
    if (cell) {
      const lb = state.letterbox;
      const cx1 = ((cell.col * cell.stride - lb.padX) / lb.scale) * S;
      const cy1 = ((cell.row * cell.stride - lb.padY) / lb.scale) * S;
      const cw = (cell.stride / lb.scale) * S;
      const ch = cw;
      ctx.save();
      ctx.fillStyle = 'rgba(244, 197, 91, 0.22)';
      ctx.strokeStyle = '#F4C55B';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.fillRect(cx1, cy1, cw, ch);
      ctx.strokeRect(cx1, cy1, cw, ch);
      ctx.setLineDash([]);
      const tag = `${cell.n}×${cell.n}`;
      ctx.font = '700 11px "Space Grotesk", sans-serif';
      const tw = ctx.measureText(tag).width + 10;
      roundRect(ctx, cx1, cy1 - 18, tw, 16, 4);
      ctx.fillStyle = '#F4C55B';
      ctx.fill();
      ctx.fillStyle = '#13211F';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, cx1 + 5, cy1 - 9.5);
      ctx.restore();
    }
  }

  // 2) 画检测框（低分在后，高分在前）
  const order = dets.map((_, i) => i);
  for (let k = order.length - 1; k >= 0; k--) {
    const i = order[k];
    const det = dets[i];
    const [x1, y1, x2, y2] = displayBox(det);
    const x = x1 * S;
    const y = y1 * S;
    const w = Math.max(1, (x2 - x1) * S);
    const h = Math.max(1, (y2 - y1) * S);
    const color = classColor(det.cls);
    const isSel = i === sel;
    const isCand = !nms;

    ctx.save();
    ctx.lineWidth = isSel ? 3.4 : isCand ? 1.4 : 2.2;
    ctx.strokeStyle = isSel ? '#F4C55B' : color;
    if (isSel) {
      ctx.shadowColor = 'rgba(244, 197, 91, 0.75)';
      ctx.shadowBlur = 10;
    }
    roundRect(ctx, x, y, w, h, 4);
    ctx.stroke();
    ctx.restore();

    if (isCand && i >= 12) continue; // 候选框只标注前 12 个，避免刷屏
    const label = `${className(det.cls)} ${Math.round(det.score * 100)}%`;
    ctx.font = '700 12px "Space Grotesk", "Noto Sans SC Variable", sans-serif';
    const tw = ctx.measureText(label).width + 14;
    const lh = 20;
    let lx = clamp(x, 2, Math.max(2, dw - tw - 2));
    let ly = y - lh - 3;
    if (ly < 2) ly = y + 3;
    ctx.save();
    roundRect(ctx, lx, ly, tw, lh, 5);
    ctx.fillStyle = isSel ? '#F4C55B' : color;
    ctx.fill();
    ctx.fillStyle = isSel ? '#13211F' : '#FFFFFF';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, lx + 7, ly + lh / 2 + 0.5);
    ctx.restore();
  }
}

function renderLetterbox() {
  const canvas = $('#letterboxCanvas');
  if (!canvas || !state.work) return;
  const S = state.model.input;
  if (canvas.width !== S || canvas.height !== S) {
    canvas.width = S;
    canvas.height = S;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, S, S);
  ctx.drawImage(state.work, 0, 0);
}

/* --------------------------------------------------------------------------
 * 界面更新
 * -------------------------------------------------------------------------- */
function stageTagText() {
  if (state.tagKind === 'sample') {
    const name = t(state.tagSample.nameKey);
    return t('dyn.sampleTag', { name });
  }
  if (state.tagKind === 'bridge') return t('dyn.bridgeTag', { from: labLabel(state.bridgeFrom) });
  return t('dyn.uploadTag');
}

function inputMetaText() {
  const img = state.image;
  if (!img) return '';
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const key = state.tagKind === 'sample' ? 'dyn.sampleMeta' : state.tagKind === 'bridge' ? 'dyn.bridgeMeta' : 'dyn.uploadMeta';
  return t(key, { w, h });
}

function selInfoHTML(i) {
  const det = state.detections[i];
  if (!det) return '';
  const [x1, y1, x2, y2] = displayBox(det);
  const color = classColor(det.cls);
  const zh = COCO_CLASSES[det.cls][1];
  const en = COCO_CLASSES[det.cls][0];
  const kind = state.model.kind;
  let sourceText;
  if (kind === 'yolo') {
    const cell = anchorToCell(det.anchor);
    const gridText = cell ? t('dyn.selGrid', { n: cell.n, row: cell.row, col: cell.col }) : '';
    sourceText = `${t('dyn.selAnchor', { n: det.anchor })} · ${gridText}`;
  } else if (kind === 'ssd') {
    sourceText = t('dyn.selSsd', { n: det.anchor });
  } else {
    sourceText = t('dyn.selRoi', { n: det.roi + 1 });
  }
  return `
    <span class="sel-dot" style="background:${color}"></span>
    <div class="sel-text">
      <b>${zh} <small>${en}</small></b>
      <span>${sourceText}</span>
      <span>${t('dyn.selBox', { x1: Math.round(x1), y1: Math.round(y1), x2: Math.round(x2), y2: Math.round(y2) })} · ${formatPct(det.score, 0)}</span>
    </div>`;
}

function renderList() {
  const list = $('#detList');
  const empty = $('#detEmpty');
  const meta = $('#detCountMeta');
  const selInfo = $('#selInfo');
  const dets = state.detections;
  const nms = state.params.nms;

  list.innerHTML = '';
  const rows = dets.slice(0, MAX_ROWS);
  rows.forEach((det, i) => {
    const li = document.createElement('li');
    li.className = 'det-item' + (i === state.selected ? ' is-active' : '');
    li.dataset.idx = String(i);
    li.tabIndex = 0;
    li.setAttribute('role', 'button');
    li.innerHTML = `
      <span class="det-chip" style="background:${classColor(det.cls)}"></span>
      <span class="det-name"><b>${COCO_CLASSES[det.cls][1]}</b><small>${COCO_CLASSES[det.cls][0]}</small></span>
      <span class="det-pct">${formatPct(det.score, 0)}</span>`;
    list.appendChild(li);
  });

  if (dets.length > rows.length) {
    const li = document.createElement('li');
    li.className = 'det-more';
    li.textContent = t('dyn.detMore', { n: dets.length - rows.length });
    list.appendChild(li);
  }

  empty.hidden = dets.length > 0;
  if (!dets.length) empty.textContent = t(nms ? 'demo.detEmpty' : 'demo.detEmptyCand');
  meta.textContent = t(nms ? 'demo.detCount' : 'demo.detCountCand', { n: dets.length });

  if (state.selected >= 0 && dets[state.selected]) {
    selInfo.hidden = false;
    selInfo.innerHTML = selInfoHTML(state.selected);
  } else {
    selInfo.hidden = true;
  }
}

function renderStats() {
  const { nms, conf, iou } = state.params;
  const nf = (n) => n.toLocaleString('en-US');
  const st = state.stats;
  $('#statRaw').textContent = nf(st.rawValue);
  $('#statFiltered').textContent = nf(state.filteredCount);
  $('#statKept').textContent = nf(state.detections.length);
  $('#statRawLabel').textContent = t(st.rawKey);
  $('#statFilterLabel').textContent = t(st.filterKey);
  $('#statKeepLabel').textContent = t(st.keepKey);
  $('#confValue').textContent = conf.toFixed(2);
  $('#iouValue').textContent = iou.toFixed(2);
  const total = state.timing.infer + state.timing.pre;
  $('#runMeta').textContent = t('demo.runMeta', { s: (total / 1000).toFixed(2), n: state.detections.length });
}

function refreshAll() {
  renderStats();
  renderList();
  renderStage();
  const tag = $('#stageTag');
  if (tag) tag.textContent = stageTagText();
  const meta = $('#inputMeta');
  if (meta && state.image) meta.textContent = inputMetaText();
}

/* --------------------------------------------------------------------------
 * 模型选择器界面
 * -------------------------------------------------------------------------- */
function updateLoadingTexts() {
  const title = $('#loadingTitleText');
  const sub = $('#loadingSubText');
  if (title) title.textContent = t('dyn.loadingModel', { name: state.model.name });
  if (sub) sub.textContent = t('dyn.loadingModelSub', { size: state.model.size });
}

function updateModelUI() {
  const m = state.model;
  $$('#modelChips .model-chip').forEach((b) => {
    const on = b.dataset.model === m.id;
    b.classList.toggle('is-active', on);
    b.setAttribute('aria-checked', on ? 'true' : 'false');
    b.tabIndex = on ? 0 : -1;
  });
  const tag = $('#modelTag');
  if (tag) tag.textContent = t(m.tagKey);
  const desc = $('#modelDesc');
  if (desc) desc.textContent = t(m.descKey);
  const specs = $('#modelSpecs');
  if (specs) {
    specs.textContent = [
      `${t('model.specParams')} ${m.params}`,
      `${t('model.specInput')} ${m.input}×${m.input}`,
      `${t('model.specMap')} ${m.map}`,
      `${t('model.specSize')} ${m.size}`,
    ].join(' · ');
  }
  const seenNote = $('#seenNote');
  if (seenNote) seenNote.textContent = t(m.seenNoteKey);
  const lbSize = $('#letterboxSize');
  if (lbSize) lbSize.textContent = `${m.input} × ${m.input}`;
  // 「刚才发生了什么」四步流程随模型变化
  const pipeKeys = PIPELINES[m.pipelineKey] || PIPELINES.yolo;
  const items = $$('#pipeline > li');
  pipeKeys.forEach((key, i) => {
    const li = items[Math.floor(i / 2)];
    const el = li ? li.querySelector(i % 2 === 0 ? 'b' : 'p') : null;
    if (el) el.textContent = t(key);
  });
  updateLoadingTexts();
}

// 每个模型对应的四步流程（标题、正文交替）
const PIPELINES = {
  yolo: [
    'demo.step1Title',
    'demo.step1Text',
    'demo.step2Title',
    'demo.step2Text',
    'demo.step3Title',
    'demo.step3Text',
    'demo.step4Title',
    'demo.step4Text',
  ],
  ssd: [
    'model.pipeSsd1T',
    'model.pipeSsd1X',
    'model.pipeSsd2T',
    'model.pipeSsd2X',
    'model.pipeSsd3T',
    'model.pipeSsd3X',
    'model.pipeSsd4T',
    'model.pipeSsd4X',
  ],
  frcnn: [
    'model.pipeFrcnn1T',
    'model.pipeFrcnn1X',
    'model.pipeFrcnn2T',
    'model.pipeFrcnn2X',
    'model.pipeFrcnn3T',
    'model.pipeFrcnn3X',
    'model.pipeFrcnn4T',
    'model.pipeFrcnn4X',
  ],
};

function buildModelChips() {
  const holder = $('#modelChips');
  if (!holder) return;
  holder.innerHTML = '';
  DET_MODELS.forEach((m) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'model-chip';
    btn.dataset.model = m.id;
    btn.setAttribute('role', 'radio');
    btn.setAttribute('aria-checked', 'false');
    btn.innerHTML = '<b></b><small></small>';
    btn.querySelector('b').textContent = m.name;
    btn.querySelector('small').textContent = t(m.chipKey);
    btn.addEventListener('click', () => selectModel(m.id));
    holder.appendChild(btn);
  });
}

async function selectModel(id) {
  if (getModel(id).id !== id) return;
  if (id === state.modelId && (state.ready || state.switching)) return;
  if (state.switching || state.busy) {
    state.pendingModel = id;
    return;
  }
  state.switching = true;
  try {
    state.modelId = id;
    state.model = getModel(id);
    state.raw = null;
    state.frcnn = { rpnAnchors: 0, roiCount: 0 };
    state.detections = [];
    state.filteredCount = 0;
    state.selected = -1;
    state.timing = { pre: 0, infer: 0 };
    state.imageSeq += 1;
    state.ready = false;
    setupWorkBuffers(state.model);
    updateModelUI();
    renderLetterboxReset();
    showLoading();
    setModelBadge('loading');
    const rt = await ensureModel(id);
    // 加载期间可能又选了别的模型：以最新的为准
    if (state.modelId !== id) return;
    state.rt = rt;
    state.ready = true;
    setModelBadge('ready');
    if (state.image) {
      await runInference();
    } else {
      refreshAll();
    }
  } catch (err) {
    console.error('[obj-det-lab] model load failed:', err);
    state.ready = false;
    setModelBadge('error');
    showError(t('dyn.errModel'));
  } finally {
    state.switching = false;
    if (state.pendingModel) {
      const next = state.pendingModel;
      state.pendingModel = null;
      if (next !== state.modelId) selectModel(next);
    }
  }
}

/* --------------------------------------------------------------------------
 * 推理
 * -------------------------------------------------------------------------- */
async function runInference() {
  if (!state.ready || !state.image) return;
  if (state.busy) {
    state.pendingInfer = true;
    return;
  }
  state.busy = true;
  state.pendingInfer = false;
  setModelBadge('running');
  document.body.classList.add('is-inferring');
  await wait(30);

  try {
    const model = state.model;
    const rt = state.rt;
    if (!rt) throw new Error('runtime not ready');
    const seq = state.imageSeq;
    const t0 = performance.now();
    state.letterbox = prepareInput(model);
    const t1 = performance.now();
    const S = model.input;
    const tensor = new ort.Tensor('float32', state.inputData, [1, 3, S, S]);
    if (model.kind === 'yolo') {
      const results = await rt.session.run({ [rt.inputName]: tensor });
      const output = results[rt.outputName];
      decodeOutput(output.data, output.dims);
    } else if (model.kind === 'ssd') {
      const results = await rt.session.run({ [rt.inputName]: tensor });
      decodeSsd(results, rt);
    } else {
      await runFrcnn(rt, model, tensor);
    }
    const t2 = performance.now();
    if (seq !== state.imageSeq) return; // 推理期间换了图片或模型：丢弃这次结果
    state.timing = { pre: t1 - t0, infer: t2 - t1 };
    computeDetections();
    showLive();
    refreshAll();
    renderLetterbox();
  } catch (err) {
    console.error('[obj-det-lab] inference failed:', err);
    setModelBadge('ready');
    showError(t('dyn.errInfer'));
  } finally {
    state.busy = false;
    document.body.classList.remove('is-inferring');
    if (!$('#resultError').hidden) {
      /* 保留错误提示，不改回 ready 文案 */
    } else {
      setModelBadge('ready');
      renderStats();
    }
    if (state.pendingModel) {
      const next = state.pendingModel;
      state.pendingModel = null;
      if (next !== state.modelId) selectModel(next);
    } else if (state.pendingInfer) {
      runInference();
    }
  }
}

/* --------------------------------------------------------------------------
 * 图片切换
 * -------------------------------------------------------------------------- */
function notifySubscribers() {
  state.subscribers.forEach((fn) => {
    try {
      fn(state.image, state.variant);
    } catch (err) {
      console.warn('[obj-det-lab] subscriber error', err);
    }
  });
}

function applyImage(img, meta) {
  state.image = img;
  state.imageSeq += 1;
  state.tagKind = meta.kind;
  if (meta.sample) state.tagSample = meta.sample;
  state.bridgeFrom = meta.from || null;
  state.share = meta.share || null;
  state.variant = 'normal';
  state.selected = -1;
  state.detections = [];
  state.filteredCount = 0;
  state.timing = { pre: 0, infer: 0 };
  state.raw = null;

  // 高亮当前示例缩略图
  $$('#sampleStrip .sample-thumb').forEach((b) => {
    b.classList.toggle('is-active', meta.kind === 'sample' && b.dataset.sample === meta.sample.id);
  });

  // 同步“视力测试”分段按钮回原图
  $$('#modeControl .seg-btn').forEach((b) => {
    const active = b.dataset.mode === 'normal';
    b.classList.toggle('is-active', active);
    b.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  const modeDesc = $('#modeDesc');
  if (modeDesc) modeDesc.textContent = t('dyn.modeDescNormal');

  $('#dropPlaceholder').hidden = true;
  $('#stageTag').textContent = stageTagText();
  $('#inputMeta').textContent = inputMetaText();
  notifySubscribers();
  renderStage();
  if (labsCtl) {
    if (meta.kind !== 'bridge') labsCtl.hideArrival();
    labsCtl.refresh();
  }
}

async function loadSample(sample) {
  try {
    const img = await loadImage(sample.file);
    applyImage(img, {
      kind: 'sample',
      sample,
      share: { kind: 'url', url: new URL(sample.file, location.href).href },
    });
    renderLetterboxReset();
    await runInference();
  } catch (err) {
    console.warn('[obj-det-lab] sample failed:', err);
    toast(t('dyn.errSample'));
  }
}

function renderLetterboxReset() {
  const canvas = $('#letterboxCanvas');
  if (!canvas) return;
  const S = state.model.input;
  if (canvas.width !== S || canvas.height !== S) {
    canvas.width = S;
    canvas.height = S;
  }
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#16201e';
  ctx.fillRect(0, 0, S, S);
}

async function handleFile(file) {
  if (!file) return;
  if (!/^image\//.test(file.type)) {
    toast(t('dyn.toastNotImage'));
    return;
  }
  if (file.size > 25 * 1024 * 1024) {
    toast(t('dyn.toastTooLarge'));
    return;
  }
  try {
    const url = await readFileAsDataURL(file);
    const img = await loadImage(url);
    const shared = makeShareDataUrl(img, img.naturalWidth, img.naturalHeight);
    applyImage(img, { kind: 'upload', share: shared ? { kind: 'data', dataUrl: shared } : null });
    renderLetterboxReset();
    await runInference();
  } catch (err) {
    console.warn('[obj-det-lab] upload failed:', err);
    toast(t('dyn.toastUnreadable'));
  }
}

/* ---------- 跨站接力：加载从另外两个实验室带过来的同一张图片 ---------- */
async function loadArrival(arrival) {
  try {
    const img = await fetchArrivalImage(arrival);
    const share =
      arrival.kind === 'url' ? { kind: 'url', url: arrival.url } : { kind: 'data', dataUrl: arrival.url };
    applyImage(img, { kind: 'bridge', from: arrival.from, share });
    renderLetterboxReset();
    return true;
  } catch (err) {
    console.warn('[obj-det-lab] shared image failed:', err);
    return false;
  }
}

/* --------------------------------------------------------------------------
 * 初始化
 * -------------------------------------------------------------------------- */
export function initDetector() {
  // 跨站联动：顶部系列条、结果区「同图接力」与到达横幅
  labsCtl = initLabs({
    getShare: () => state.share,
    getDefault: () => loadSample(SAMPLES[0]),
  });

  // 工作画布与缓冲
  state.work = document.createElement('canvas');
  state.ix = {
    cx: new Float32Array(NUM_ANCHORS),
    cy: new Float32Array(NUM_ANCHORS),
    w: new Float32Array(NUM_ANCHORS),
    h: new Float32Array(NUM_ANCHORS),
    score: new Float32Array(NUM_ANCHORS),
    cls: new Uint8Array(NUM_ANCHORS),
  };
  setupWorkBuffers(state.model);

  /* ---------- 模型选择器 ---------- */
  buildModelChips();
  updateModelUI();
  const chips = $('#modelChips');
  chips?.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const current = document.activeElement?.closest?.('.model-chip');
    if (!current) return;
    e.preventDefault();
    const idx = DET_MODELS.findIndex((x) => x.id === current.dataset.model);
    const next = DET_MODELS[(idx + (e.key === 'ArrowRight' ? 1 : DET_MODELS.length - 1)) % DET_MODELS.length];
    const nextBtn = chips.querySelector(`[data-model="${next.id}"]`);
    if (nextBtn) {
      nextBtn.focus();
      selectModel(next.id);
    }
  });

  /* ---------- 文件选择与拖拽 ---------- */
  const fileInput = $('#fileInput');
  const openPicker = () => fileInput.click();
  $('#uploadBtn')?.addEventListener('click', openPicker);
  $('#heroUploadBtn')?.addEventListener('click', openPicker);
  fileInput.addEventListener('change', () => {
    handleFile(fileInput.files && fileInput.files[0]);
    fileInput.value = '';
  });

  const dropzone = $('#dropzone');
  dropzone.addEventListener('click', (e) => {
    if (e.target.closest('button, a, input')) return;
    openPicker();
  });
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openPicker();
    }
  });
  ['dragenter', 'dragover'].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add('is-dragover');
    })
  );
  ['dragleave', 'drop'].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove('is-dragover');
    })
  );
  dropzone.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  /* ---------- 示例图 ---------- */
  const strip = $('#sampleStrip');
  SAMPLES.forEach((sample) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sample-thumb';
    btn.dataset.sample = sample.id;
    btn.innerHTML = `<img src="${sample.file}" alt="" loading="lazy" width="96" height="72" /><span>${t(sample.nameKey)}</span>`;
    btn.addEventListener('click', () => {
      if (state.busy) return;
      loadSample(sample);
    });
    strip.appendChild(btn);
  });

  /* ---------- 阈值与开关（只重算后处理，不重跑模型） ---------- */
  const confSlider = $('#confSlider');
  const iouSlider = $('#iouSlider');
  const nmsToggle = $('#nmsToggle');

  const onParamChange = () => {
    state.params.conf = clamp(parseFloat(confSlider.value) || DEFAULT_CONF, 0.05, 0.95);
    state.params.iou = clamp(parseFloat(iouSlider.value) || DEFAULT_IOU, 0.1, 0.9);
    state.params.nms = nmsToggle.checked;
    if (state.image && state.raw) {
      computeDetections();
      refreshAll();
    } else {
      renderStats();
    }
    $('#iouRow').classList.toggle('is-muted', !state.params.nms);
  };
  confSlider.addEventListener('input', onParamChange);
  iouSlider.addEventListener('input', onParamChange);
  nmsToggle.addEventListener('change', onParamChange);

  /* ---------- 视力测试 ---------- */
  $$('#modeControl .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = btn.dataset.mode;
      if (!mode || mode === state.variant) return;
      state.variant = mode;
      $$('#modeControl .seg-btn').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      const descKey = {
        normal: 'dyn.modeDescNormal',
        pixel: 'dyn.modeDescPixel',
        gray: 'dyn.modeDescGray',
        blur: 'dyn.modeDescBlur',
      }[mode];
      $('#modeDesc').textContent = t(descKey);
      notifySubscribers();
      runInference();
    });
  });

  /* ---------- 点选检测框（列表与画面联动） ---------- */
  const list = $('#detList');
  const toggleSelect = (idx) => {
    state.selected = state.selected === idx ? -1 : idx;
    renderList();
    renderStage();
  };
  list.addEventListener('click', (e) => {
    const li = e.target.closest('.det-item');
    if (!li) return;
    toggleSelect(parseInt(li.dataset.idx, 10));
  });
  list.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const li = e.target.closest('.det-item');
    if (!li) return;
    e.preventDefault();
    toggleSelect(parseInt(li.dataset.idx, 10));
  });

  const stageCanvas = $('#stageCanvas');
  stageCanvas.addEventListener('click', (e) => {
    if (!state.image || !state.detections.length) return;
    const rect = stageCanvas.getBoundingClientRect();
    const srcW = state.image.naturalWidth || state.image.width;
    const srcH = state.image.naturalHeight || state.image.height;
    const x = (e.clientX - rect.left) * (srcW / rect.width);
    const y = (e.clientY - rect.top) * (srcH / rect.height);
    let hit = -1;
    for (let i = 0; i < state.detections.length; i++) {
      const [x1, y1, x2, y2] = displayBox(state.detections[i]);
      if (x >= x1 && x <= x2 && y >= y1 && y <= y2) {
        hit = i;
        break; // detections 已按分数降序
      }
    }
    if (hit >= 0) toggleSelect(hit);
  });

  /* ---------- 重试与布局 ---------- */
  $('#retryBtn')?.addEventListener('click', async () => {
    $('#resultError').hidden = true;
    $('#resultLoading').hidden = false;
    $('#resultLive').hidden = true;
    try {
      if (!state.ready) {
        state.rt = await ensureModel(state.modelId);
        state.ready = true;
      }
      await runInference();
    } catch {
      /* 已在加载流程中展示错误 */
    }
  });

  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(() => renderStage());
    const wrap = $('#stageWrap');
    if (wrap) ro.observe(wrap);
  } else {
    window.addEventListener('resize', renderStage);
  }

  /* ---------- 语言切换：重绘所有动态文本 ---------- */
  window.addEventListener('obj-det-lab:lang', () => {
    setModelBadge(state.ready ? 'ready' : 'loading');
    if (labsCtl) labsCtl.refresh();
    buildModelChips();
    updateModelUI();
    SAMPLES.forEach((sample) => {
      const btn = strip.querySelector(`[data-sample="${sample.id}"] span`);
      if (btn) btn.textContent = t(sample.nameKey);
    });
    if ($('#resultLive').hidden === false) refreshAll();
    else {
      const tag = $('#stageTag');
      if (tag) tag.textContent = stageTagText();
      const meta = $('#inputMeta');
      if (meta && state.image) meta.textContent = inputMetaText();
      const mode = state.variant;
      const descKey = {
        normal: 'dyn.modeDescNormal',
        pixel: 'dyn.modeDescPixel',
        gray: 'dyn.modeDescGray',
        blur: 'dyn.modeDescBlur',
      }[mode];
      $('#modeDesc').textContent = t(descKey);
    }
  });

  /* ---------- 启动 ---------- */
  renderLetterboxReset();
  setModelBadge('loading');

  (async () => {
    const arrival = takeArrival();
    let arrived = false;
    if (arrival) arrived = await loadArrival(arrival);
    if (arrived) {
      labsCtl.arriveFrom(arrival.from);
    } else {
      if (arrival) {
        toast(t('labs.loadFail'));
        clearArrivalUrl();
      }
      try {
        const img = await loadImage(SAMPLES[0].file);
        applyImage(img, {
          kind: 'sample',
          sample: SAMPLES[0],
          share: { kind: 'url', url: new URL(SAMPLES[0].file, location.href).href },
        });
      } catch (err) {
        console.warn('[obj-det-lab] default sample failed', err);
      }
    }
    try {
      state.rt = await ensureModel(state.modelId);
      state.ready = true;
      setModelBadge('ready');
      if (state.image) await runInference();
    } catch (err) {
      console.error('[obj-det-lab] model load failed:', err);
      state.ready = false;
      setModelBadge('error');
      showError(t('dyn.errModel'));
    }
  })();

  return {
    subscribe(fn) {
      state.subscribers.push(fn);
    },
    getImage() {
      return state.image;
    },
    getVariant() {
      return state.variant;
    },
  };
}
