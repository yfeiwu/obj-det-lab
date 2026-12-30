import { $, $$, clamp, fitCanvas } from './utils.js';
import { t } from './i18n.js';

/* --------------------------------------------------------------------------
 * 03 网格与尺度：在 640×640 的模型输入上叠加 80 / 40 / 20 三种网格
 * -------------------------------------------------------------------------- */
const SIZE = 640;

export function initGridLab(detector) {
  const canvas = $('#gridCanvas');
  const tabs = $$('#gridTabs .seg-btn');
  const info = $('#gridInfo');
  if (!canvas) return;

  let scaleN = parseInt(tabs.find((b) => b.classList.contains('is-active'))?.dataset.scale || '80', 10);
  let hover = null; // { row, col }
  let image = detector.getImage();

  const cellSize = () => SIZE / scaleN;

  function defaultInfo() {
    if (info) info.textContent = t('grid.infoDefault', { n: scaleN });
  }

  function draw() {
    const cssW = Math.max(260, canvas.clientWidth || 380);
    const ctx = fitCanvas(canvas, cssW, cssW);
    const k = cssW / SIZE;
    ctx.save();
    ctx.scale(k, k);
    ctx.clearRect(0, 0, SIZE, SIZE);

    ctx.fillStyle = '#727272';
    ctx.fillRect(0, 0, SIZE, SIZE);

    if (image) {
      const w = image.naturalWidth || image.width;
      const h = image.naturalHeight || image.height;
      const s = Math.min(SIZE / w, SIZE / h);
      const dw = Math.round(w * s);
      const dh = Math.round(h * s);
      const dx = Math.floor((SIZE - dw) / 2);
      const dy = Math.floor((SIZE - dh) / 2);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(image, dx, dy, dw, dh);
    }

    // 网格线
    const cell = cellSize();
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.38)';
    ctx.lineWidth = scaleN === 20 ? 1.4 : 0.9;
    ctx.beginPath();
    for (let i = 1; i < scaleN; i++) {
      const p = Math.round(i * cell) + 0.5;
      ctx.moveTo(p, 0);
      ctx.lineTo(p, SIZE);
      ctx.moveTo(0, p);
      ctx.lineTo(SIZE, p);
    }
    ctx.stroke();
    ctx.restore();

    // 悬停格子
    if (hover) {
      const x = hover.col * cell;
      const y = hover.row * cell;
      ctx.save();
      ctx.fillStyle = 'rgba(244, 197, 91, 0.55)';
      ctx.fillRect(x, y, cell, cell);
      ctx.strokeStyle = '#F4C55B';
      ctx.lineWidth = Math.max(1.6, cell * 0.12);
      ctx.strokeRect(x, y, cell, cell);
      ctx.restore();
    }

    // 外框
    ctx.strokeStyle = 'rgba(19, 33, 31, 0.6)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(0.75, 0.75, SIZE - 1.5, SIZE - 1.5);
    ctx.restore();
  }

  function bindCanvas() {
    const toGrid = (e) => {
      const rect = canvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * SIZE;
      const y = ((e.clientY - rect.top) / rect.height) * SIZE;
      return {
        col: clamp(Math.floor(x / cellSize()), 0, scaleN - 1),
        row: clamp(Math.floor(y / cellSize()), 0, scaleN - 1),
      };
    };

    canvas.addEventListener('pointermove', (e) => {
      hover = toGrid(e);
      draw();
      if (info) {
        const cell = cellSize();
        const cx = Math.round((hover.col + 0.5) * cell);
        const cy = Math.round((hover.row + 0.5) * cell);
        info.textContent = t('grid.infoCell', {
          n: scaleN,
          row: hover.row,
          col: hover.col,
          stride: Math.round(cell),
          cx,
          cy,
        });
      }
    });
    canvas.addEventListener('pointerleave', () => {
      hover = null;
      draw();
      defaultInfo();
    });
  }

  function bindTabs() {
    tabs.forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = parseInt(btn.dataset.scale, 10);
        if (!next || next === scaleN) return;
        scaleN = next;
        hover = null;
        tabs.forEach((b) => {
          const active = b === btn;
          b.classList.toggle('is-active', active);
          b.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
        draw();
        defaultInfo();
      });
    });
  }

  function updateInfoStatic() {
    const card = $('#gridInfoCard');
    if (card) return; // 静态文案由 data-i18n 负责
  }

  bindCanvas();
  bindTabs();
  defaultInfo();
  draw();

  detector.subscribe((img) => {
    image = img;
    draw();
  });

  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(() => draw());
    ro.observe(canvas);
  }

  window.addEventListener('obj-det-lab:lang', () => {
    if (hover) {
      const cell = cellSize();
      info.textContent = t('grid.infoCell', {
        n: scaleN,
        row: hover.row,
        col: hover.col,
        stride: Math.round(cell),
        cx: Math.round((hover.col + 0.5) * cell),
        cy: Math.round((hover.row + 0.5) * cell),
      });
    } else {
      defaultInfo();
    }
  });
}
