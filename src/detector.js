import * as ort from 'onnxruntime-web/wasm';
import { COCO_CLASSES, classColor } from './data/coco-classes.js';
import { $, $$, clamp, formatPct, toast, loadImage, wait, readFileAsDataURL, fitCanvas } from './utils.js';
import { t, getLang } from './i18n.js';
import { initLabs, takeArrival, fetchArrivalImage, makeShareDataUrl, labLabel, clearArrivalUrl } from './labs.js';

/* --------------------------------------------------------------------------
 * 常量
 * -------------------------------------------------------------------------- */
const MODEL_URL = 'model/yolov8n.onnx';
const INPUT = 640;
const NUM_CLASSES = 80;
const NUM_ANCHORS = 8400; // 80×80 + 40×40 + 20×20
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
  session: null,
  inputName: 'images',
  outputName: 'output0',
  ready: false,
  busy: false,
  pendingInfer: false,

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

  // 每个候选框（8400 个）各取分数最高的那一类
  ix: null,

  params: { conf: DEFAULT_CONF, iou: DEFAULT_IOU, nms: true },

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

/* --------------------------------------------------------------------------
 * 模型加载（onnxruntime-web / wasm 后端）
 * -------------------------------------------------------------------------- */
async function loadModel() {
  setModelBadge('loading');
  try {
    ort.env.logLevel = 'error';
    ort.env.wasm.numThreads = 1; // 单线程：无需跨源隔离头（GitHub Pages 默认没有 COOP/COEP）
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = new URL('vendor/ort/', document.baseURI).href;

    const res = await fetch(MODEL_URL);
    if (!res.ok) throw new Error('model fetch failed: HTTP ' + res.status);
    const buf = await res.arrayBuffer();
    const session = await ort.InferenceSession.create(buf, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    state.session = session;
    state.inputName = session.inputNames[0];
    state.outputName = session.outputNames[0];
    state.ready = true;
    setModelBadge('ready');
  } catch (err) {
    console.error('[obj-det-lab] model load failed:', err);
    state.ready = false;
    setModelBadge('error');
    showError(t('dyn.errModel'));
    throw err;
  }
}

/* --------------------------------------------------------------------------
 * 预处理：letterbox → 640×640 → NCHW Float32
 * -------------------------------------------------------------------------- */
function prepareInput() {
  const img = state.image;
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const scale = Math.min(INPUT / w, INPUT / h);
  const drawW = Math.max(1, Math.round(w * scale));
  const drawH = Math.max(1, Math.round(h * scale));
  const padX = Math.floor((INPUT - drawW) / 2);
  const padY = Math.floor((INPUT - drawH) / 2);

  const ctx = state.workCtx;
  ctx.filter = 'none';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.fillStyle = '#727272'; // YOLO 官方 letterbox 的补边灰 (114,114,114)
  ctx.fillRect(0, 0, INPUT, INPUT);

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

  // 读出像素 → NCHW，归一化到 [0, 1]
  const rgba = ctx.getImageData(0, 0, INPUT, INPUT).data;
  const out = state.inputData;
  const plane = INPUT * INPUT;
  for (let i = 0, n = plane, p = 0; i < n; i++, p += 4) {
    out[i] = rgba[p] / 255;
    out[n + i] = rgba[p + 1] / 255;
    out[2 * n + i] = rgba[p + 2] / 255;
  }
  return { scale, padX, padY, drawW, drawH };
}

/* --------------------------------------------------------------------------
 * 解码：输出 [1, 84, 8400] → 每个候选框的 (cx, cy, w, h, 最高类别, 分数)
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
}

/* --------------------------------------------------------------------------
 * 锚点索引 → 所属网格（80/40/20）与行列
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

function computeDetections() {
  const { conf, iou, nms } = state.params;
  const ix = state.ix;
  const filtered = [];
  for (let i = 0; i < NUM_ANCHORS; i++) {
    if (ix.score[i] >= conf) {
      filtered.push({
        anchor: i,
        cls: ix.cls[i],
        score: ix.score[i],
        cx: ix.cx[i],
        cy: ix.cy[i],
        w: ix.w[i],
        h: ix.h[i],
      });
    }
  }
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

  // 1) 若选中了某个检测：先画它的来源网格
  if (sel >= 0 && dets[sel]) {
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
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, INPUT, INPUT);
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
  const cell = anchorToCell(det.anchor);
  const [x1, y1, x2, y2] = displayBox(det);
  const color = classColor(det.cls);
  const zh = COCO_CLASSES[det.cls][1];
  const en = COCO_CLASSES[det.cls][0];
  const gridText = cell
    ? t('dyn.selGrid', { n: cell.n, row: cell.row, col: cell.col })
    : '';
  return `
    <span class="sel-dot" style="background:${color}"></span>
    <div class="sel-text">
      <b>${zh} <small>${en}</small></b>
      <span>${t('dyn.selAnchor', { n: det.anchor })} · ${gridText}</span>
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
  $('#statRaw').textContent = nf(NUM_ANCHORS);
  $('#statFiltered').textContent = nf(state.filteredCount);
  $('#statKept').textContent = nf(state.detections.length);
  $('#statFilterLabel').textContent = t('demo.statFilter');
  $('#statKeepLabel').textContent = t(nms ? 'demo.statKeep' : 'demo.statKeepOff');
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
    const t0 = performance.now();
    state.letterbox = prepareInput();
    const t1 = performance.now();
    const tensor = new ort.Tensor('float32', state.inputData, [1, 3, INPUT, INPUT]);
    const results = await state.session.run({ [state.inputName]: tensor });
    const t2 = performance.now();
    const output = results[state.outputName];
    decodeOutput(output.data, output.dims);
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
    if (!$("#resultError").hidden) {
      /* 保留错误提示，不改回 ready 文案 */
    } else {
      setModelBadge('ready');
      renderStats();
    }
    if (state.pendingInfer) runInference();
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
  state.tagKind = meta.kind;
  if (meta.sample) state.tagSample = meta.sample;
  state.bridgeFrom = meta.from || null;
  state.share = meta.share || null;
  state.variant = 'normal';
  state.selected = -1;
  state.detections = [];
  state.filteredCount = 0;
  state.timing = { pre: 0, infer: 0 };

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
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#16201e';
  ctx.fillRect(0, 0, INPUT, INPUT);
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
  state.work.width = INPUT;
  state.work.height = INPUT;
  state.workCtx = state.work.getContext('2d', { willReadFrequently: true });
  state.inputData = new Float32Array(3 * INPUT * INPUT);
  state.ix = {
    cx: new Float32Array(NUM_ANCHORS),
    cy: new Float32Array(NUM_ANCHORS),
    w: new Float32Array(NUM_ANCHORS),
    h: new Float32Array(NUM_ANCHORS),
    score: new Float32Array(NUM_ANCHORS),
    cls: new Uint8Array(NUM_ANCHORS),
  };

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
    if (state.image) {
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
      if (!state.ready) await loadModel();
      await runInference();
    } catch {
      /* 已在 loadModel 中展示错误 */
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
      await loadModel();
      if (state.image) await runInference();
    } catch {
      /* 错误状态已展示 */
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
