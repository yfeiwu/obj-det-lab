import { $, $$, clamp, fitCanvas } from './utils.js';
import { t, getLang } from './i18n.js';

/* --------------------------------------------------------------------------
 * 04 去重实验室：IoU 计算器 + NMS 逐步演练
 * 两者共享同一个 IoU 阈值
 * -------------------------------------------------------------------------- */
const VW = 440;
const VH = 300;

const iouState = {
  thr: 0.45,
  a: { x: 64, y: 62, w: 180, h: 128 },
  b: { x: 148, y: 108, w: 190, h: 128 },
  drag: null,
};

const NMS_BOXES = [
  { id: 'A', score: 0.92, x: 110, y: 60, w: 190, h: 170 },
  { id: 'B', score: 0.87, x: 126, y: 70, w: 178, h: 176 },
  { id: 'C', score: 0.81, x: 96, y: 54, w: 180, h: 160 },
  { id: 'D', score: 0.66, x: 152, y: 82, w: 168, h: 164 },
  { id: 'E', score: 0.58, x: 292, y: 168, w: 120, h: 112 },
];

const nmsState = {
  steps: [],
  applied: 0,
};

/* ---------- 几何 ---------- */
function interArea(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  return Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
}

function iouOf(a, b) {
  const inter = interArea(a, b);
  if (inter <= 0) return 0;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function buildSteps(thr) {
  const sorted = [...NMS_BOXES].sort((x, y) => y.score - x.score);
  const status = new Map(sorted.map((b) => [b.id, 'pending']));
  const steps = [];
  for (const box of sorted) {
    if (status.get(box.id) !== 'pending') continue;
    status.set(box.id, 'kept');
    const comps = [];
    for (const other of sorted) {
      if (other.id === box.id || status.get(other.id) !== 'pending') continue;
      const iou = iouOf(box, other);
      const suppressed = iou > thr;
      if (suppressed) status.set(other.id, 'suppressed');
      comps.push({ id: other.id, iou, suppressed });
    }
    steps.push({ kept: box.id, score: box.score, comps });
  }
  return steps;
}

function statusAfter(applied) {
  const map = new Map(NMS_BOXES.map((b) => [b.id, 'pending']));
  for (let s = 0; s < applied && s < nmsState.steps.length; s++) {
    const step = nmsState.steps[s];
    map.set(step.kept, 'kept');
    step.comps.forEach((c) => {
      if (c.suppressed) map.set(c.id, 'suppressed');
    });
  }
  return map;
}

/* ---------- 绘制工具 ---------- */
function sceneCtx(canvas) {
  const cssW = Math.max(240, canvas.clientWidth || VW);
  const cssH = cssW * (VH / VW);
  const ctx = fitCanvas(canvas, cssW, cssH);
  ctx.save();
  ctx.scale(cssW / VW, cssW / VW);
  return { ctx, cssW, cssH };
}

function drawDotGrid(ctx) {
  ctx.fillStyle = 'rgba(19, 33, 31, 0.14)';
  for (let x = 20; x < VW; x += 20) {
    for (let y = 20; y < VH; y += 20) {
      ctx.beginPath();
      ctx.arc(x, y, 0.9, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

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

function chip(ctx, text, x, y, bg, fg = '#fff', size = 11) {
  ctx.font = `700 ${size}px "Space Grotesk", "Noto Sans SC Variable", sans-serif`;
  const tw = ctx.measureText(text).width + 12;
  roundRect(ctx, x, y, tw, size + 9, 4);
  ctx.fillStyle = bg;
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + 6, y + (size + 9) / 2 + 0.5);
  return tw;
}

/* ---------- IoU 计算器 ---------- */
function drawIou() {
  const canvas = $('#iouCanvas');
  if (!canvas) return;
  const { ctx, cssW } = sceneCtx(canvas);
  ctx.clearRect(0, 0, VW, VH);
  drawDotGrid(ctx);

  const { a, b, thr } = iouState;
  const inter = interArea(a, b);
  const union = a.w * a.h + b.w * b.h - inter;
  const iou = union > 0 ? inter / union : 0;
  const suppressed = iou >= thr;

  // 交集区域
  if (inter > 0) {
    const ix1 = Math.max(a.x, b.x);
    const iy1 = Math.max(a.y, b.y);
    const ix2 = Math.min(a.x + a.w, b.x + b.w);
    const iy2 = Math.min(a.y + a.h, b.y + b.h);
    ctx.save();
    ctx.fillStyle = 'rgba(244, 197, 91, 0.55)';
    ctx.fillRect(ix1, iy1, ix2 - ix1, iy2 - iy1);
    ctx.restore();
  }

  // 两个框
  const drawBox = (box, color, name) => {
    ctx.save();
    ctx.lineWidth = 2.6;
    ctx.strokeStyle = color;
    ctx.fillStyle = color + '1f';
    roundRect(ctx, box.x, box.y, box.w, box.h, 6);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
    chip(ctx, name, box.x + 6, box.y + 6, color);
  };
  drawBox(a, '#FF5B2E', t('nms.boxA'));
  drawBox(b, '#0C8F7B', t('nms.boxB'));

  if (inter > 0) {
    const ix1 = Math.max(a.x, b.x);
    const iy1 = Math.max(a.y, b.y);
    const ix2 = Math.min(a.x + a.w, b.x + b.w);
    const iy2 = Math.min(a.y + a.h, b.y + b.h);
    if (ix2 - ix1 > 46 && iy2 - iy1 > 22) {
      chip(ctx, t('nms.interChip'), (ix1 + ix2) / 2 - 22, (iy1 + iy2) / 2 - 10, 'rgba(19,33,31,0.82)', '#fff', 11);
    }
  }

  // 读数
  $('#iouInter').textContent = Math.round(inter).toLocaleString('en-US');
  $('#iouUnion').textContent = Math.round(union).toLocaleString('en-US');
  $('#iouResult').textContent = iou.toFixed(2);

  const verdict = $('#iouVerdict');
  verdict.dataset.state = suppressed ? 'suppressed' : 'kept';
  verdict.textContent = suppressed
    ? t('nms.verdictSuppress', { iou: iou.toFixed(2), thr: thr.toFixed(2) })
    : t('nms.verdictKeep', { iou: iou.toFixed(2), thr: thr.toFixed(2) });

  // 画布提示（拖动）
  ctx.restore();
}

/* ---------- NMS 演练 ---------- */
function drawNms() {
  const canvas = $('#nmsCanvas');
  if (!canvas) return;
  const { ctx } = sceneCtx(canvas);
  ctx.clearRect(0, 0, VW, VH);
  drawDotGrid(ctx);

  // 背景示意：被重复框住的“物体”
  ctx.save();
  const grad = ctx.createRadialGradient(200, 150, 30, 200, 150, 150);
  grad.addColorStop(0, 'rgba(19, 33, 31, 0.07)');
  grad.addColorStop(1, 'rgba(19, 33, 31, 0)');
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.ellipse(200, 148, 160, 120, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  const status = statusAfter(nmsState.applied);
  const ordered = [...NMS_BOXES].sort((x, y) => x.score - y.score); // 低分先画

  for (const box of ordered) {
    const st = status.get(box.id);
    const color = st === 'kept' ? '#FF5B2E' : st === 'suppressed' ? '#7c8883' : '#13211F';
    ctx.save();
    ctx.lineWidth = st === 'pending' ? 1.6 : 2.6;
    ctx.strokeStyle = color;
    ctx.fillStyle = st === 'kept' ? 'rgba(255, 91, 46, 0.10)' : st === 'suppressed' ? 'rgba(124, 136, 131, 0.08)' : 'rgba(19, 33, 31, 0.03)';
    if (st === 'pending') ctx.setLineDash([6, 4]);
    roundRect(ctx, box.x, box.y, box.w, box.h, 6);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    const label = `${box.id} · ${box.score.toFixed(2)}`;
    const bg = st === 'kept' ? '#FF5B2E' : st === 'suppressed' ? '#9aa5a0' : '#13211F';
    const alpha = st === 'suppressed' ? 0.9 : 1;
    ctx.save();
    ctx.globalAlpha = alpha;
    chip(ctx, label, box.x + 6, box.y + 6, bg);
    if (st === 'suppressed') {
      // 删除线效果：把框压暗
      ctx.strokeStyle = 'rgba(124,136,131,0.85)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(box.x + 8, box.y + box.h - 8);
      ctx.lineTo(box.x + box.w - 8, box.y + 8);
      ctx.stroke();
    }
    ctx.restore();
  }
  ctx.restore();
}

function renderNmsLog() {
  const log = $('#nmsLog');
  const summary = $('#nmsSummary');
  const stepLabel = $('#nmsStepLabel');
  const nextBtn = $('#nmsNext');
  if (!log) return;
  log.innerHTML = '';

  const steps = nmsState.steps;
  const applied = nmsState.applied;

  for (let s = 0; s < applied; s++) {
    const step = steps[s];
    const li = document.createElement('li');
    li.className = 'nms-log-step';
    let html = `<span class="nms-log-tag">${t('nms.stepN', { n: s + 1 })}</span>`;
    html += `<p class="nms-log-keep">${t('nms.logKeep', { id: step.kept, score: step.score.toFixed(2) })}</p>`;
    if (step.comps.length === 0) {
      html += `<p class="nms-log-none">${t('nms.logNone')}</p>`;
    } else {
      html += '<ul class="nms-log-comps">';
      step.comps.forEach((c) => {
        const text = c.suppressed
          ? t('nms.logSuppress', { id: c.id, kept: step.kept, iou: c.iou.toFixed(2), thr: iouState.thr.toFixed(2) })
          : t('nms.logKeepOther', { id: c.id, kept: step.kept, iou: c.iou.toFixed(2), thr: iouState.thr.toFixed(2) });
        html += `<li class="${c.suppressed ? 'is-suppressed' : 'is-pending'}">${text}</li>`;
      });
      html += '</ul>';
    }
    li.innerHTML = html;
    log.appendChild(li);
  }

  if (applied === 0) {
    const hint = document.createElement('li');
    hint.className = 'nms-log-hint';
    hint.textContent = t('nms.logHint');
    log.appendChild(hint);
  }

  // 步骤提示与按钮状态
  if (applied >= steps.length) {
    const status = statusAfter(applied);
    const kept = [...status.entries()].filter(([, v]) => v === 'kept').map(([k]) => k);
    const supp = [...status.entries()].filter(([, v]) => v === 'suppressed').map(([k]) => k);
    if (summary) {
      summary.hidden = false;
      const sep = getLang() === 'zh' ? '、' : ', ';
      summary.innerHTML = t('nms.summaryHtml', { kept: kept.join(sep), n: kept.length, m: supp.length, thr: iouState.thr.toFixed(2) });
    }
    if (stepLabel) stepLabel.textContent = t('nms.stepDone', { total: steps.length });
    if (nextBtn) nextBtn.disabled = true;
  } else {
    if (summary) summary.hidden = true;
    if (stepLabel) stepLabel.textContent = t('nms.stepMeta', { cur: applied, total: steps.length });
    if (nextBtn) nextBtn.disabled = false;
  }
}

/* ---------- 交互 ---------- */
function bindIouDrag() {
  const canvas = $('#iouCanvas');
  if (!canvas) return;

  const toVirtual = (e) => {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * VW,
      y: ((e.clientY - rect.top) / rect.height) * VH,
    };
  };

  canvas.addEventListener('pointerdown', (e) => {
    const p = toVirtual(e);
    const { a, b } = iouState;
    // 先命中 B（画在上层），再命中 A
    const inside = (box) => p.x >= box.x && p.x <= box.x + box.w && p.y >= box.y && p.y <= box.y + box.h;
    let target = null;
    if (inside(b)) target = 'b';
    else if (inside(a)) target = 'a';
    if (!target) return;
    const box = iouState[target];
    iouState.drag = { target, offX: p.x - box.x, offY: p.y - box.y };
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add('is-grabbing');
    e.preventDefault();
  });

  canvas.addEventListener('pointermove', (e) => {
    const drag = iouState.drag;
    if (!drag) {
      // 悬停光标
      const p = toVirtual(e);
      const { a, b } = iouState;
      const inside = (box) => p.x >= box.x && p.x <= box.x + box.w && p.y >= box.y && p.y <= box.y + box.h;
      canvas.classList.toggle('is-grab', inside(a) || inside(b));
      return;
    }
    const p = toVirtual(e);
    const box = iouState[drag.target];
    box.x = clamp(p.x - drag.offX, 0, VW - box.w);
    box.y = clamp(p.y - drag.offY, 0, VH - box.h);
    drawIou();
  });

  const endDrag = (e) => {
    if (!iouState.drag) return;
    iouState.drag = null;
    canvas.classList.remove('is-grabbing');
    if (e && e.pointerId != null && canvas.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
}

function bindLabControls() {
  const slider = $('#labIouSlider');
  if (!slider) return;
  const applyThr = () => {
    iouState.thr = clamp(parseFloat(slider.value) || 0.45, 0.1, 0.9);
    const out = $('#labIouValue');
    if (out) out.textContent = iouState.thr.toFixed(2);
    nmsState.steps = buildSteps(iouState.thr);
    nmsState.applied = 0;
    drawIou();
    drawNms();
    renderNmsLog();
  };
  slider.addEventListener('input', applyThr);

  $('#nmsNext')?.addEventListener('click', () => {
    if (nmsState.applied >= nmsState.steps.length) return;
    nmsState.applied += 1;
    drawNms();
    renderNmsLog();
  });
  $('#nmsReset')?.addEventListener('click', () => {
    nmsState.applied = 0;
    drawNms();
    renderNmsLog();
  });

  nmsState.steps = buildSteps(iouState.thr);
  nmsState.applied = 0;
}

export function initNmsLab() {
  bindLabControls();
  bindIouDrag();
  drawIou();
  drawNms();
  renderNmsLog();

  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(() => {
      drawIou();
      drawNms();
    });
    const a = $('#iouCanvas');
    const b = $('#nmsCanvas');
    if (a) ro.observe(a);
    if (b) ro.observe(b);
  }

  window.addEventListener('obj-det-lab:lang', () => {
    drawIou();
    drawNms();
    renderNmsLog();
  });
}
