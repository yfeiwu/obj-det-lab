/**
 * 模型动物园 QA：在真实浏览器里逐个切换检测模型，验证加载、推理、后处理与界面联动。
 * 用法：先 npm run preview，再 node scripts/qa-models.mjs
 */
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';

const BASE = process.env.QA_URL || 'http://127.0.0.1:4174/';
const EXE = process.env.CHROME_EXE || undefined;
const OUT = 'test-results';
mkdirSync(OUT, { recursive: true });

const results = [];
const check = (name, ok, detail = '') => {
  results.push({ name, ok: Boolean(ok), detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
};

const errors = [];
const browser = await chromium.launch({ headless: true, ...(EXE ? { executablePath: EXE } : {}) });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
page.on('console', (msg) => {
  if (msg.type() === 'error') errors.push('console: ' + msg.text());
});
page.on('pageerror', (err) => errors.push('pageerror: ' + err.message));

const waitLive = () =>
  page.waitForFunction(
    () => {
      const live = document.querySelector('#resultLive');
      const err = document.querySelector('#resultError');
      return (live && !live.hidden) || (err && !err.hidden);
    },
    null,
    { timeout: 120000 }
  );

const snapshot = () =>
  page.evaluate(() => ({
    tag: document.querySelector('#modelTag')?.textContent || '',
    desc: document.querySelector('#modelDesc')?.textContent || '',
    specs: document.querySelector('#modelSpecs')?.textContent || '',
    active: document.querySelector('.model-chip.is-active')?.dataset.model || '',
    raw: document.querySelector('#statRaw')?.textContent || '',
    rawLabel: document.querySelector('#statRawLabel')?.textContent || '',
    filtered: document.querySelector('#statFiltered')?.textContent || '',
    kept: document.querySelector('#statKept')?.textContent || '',
    items: document.querySelectorAll('#detList .det-item').length,
    meta: document.querySelector('#runMeta')?.textContent || '',
    letterbox: document.querySelector('#letterboxSize')?.textContent || '',
    seenNote: document.querySelector('#seenNote')?.textContent || '',
    pipe2: document.querySelectorAll('#pipeline > li b')[1]?.textContent || '',
    err: document.querySelector('#resultError')?.hidden ? '' : document.querySelector('#errorText')?.textContent || '',
  }));

await page.goto(BASE, { waitUntil: 'domcontentloaded' });
await waitLive();
const s0 = await snapshot();
check('默认模型 YOLOv8n 正常出结果', s0.active === 'yolov8n' && s0.items > 0, `${s0.meta} · ${s0.items} 个物体`);
check('YOLO 统计：候选框 8,400', s0.raw === '8,400', `${s0.rawLabel} ${s0.raw}`);
await page.screenshot({ path: `${OUT}/zoo-yolo.png`, fullPage: false });

/* ---------- SSDLite320 ---------- */
let t = Date.now();
await page.locator('.model-chip[data-model="ssdlite"]').click();
await page.waitForFunction(() => document.querySelector('.model-chip.is-active')?.dataset.model === 'ssdlite' && document.querySelector('#resultLive')?.hidden === false && document.querySelector('#statRaw')?.textContent === '3,234', null, { timeout: 120000 });
await page.waitForTimeout(200);
const tSsd = Date.now() - t;
const s1 = await snapshot();
check('切到 SSDLite320：同一张图重跑并出框', s1.active === 'ssdlite' && s1.items > 0 && s1.raw === '3,234', `${s1.meta} · ${s1.items} 个框 · 切换+推理 ${tSsd}ms`);
check('SSDLite 文案/输入尺寸/流程切换', s1.letterbox === '320 × 320' && /归一化/.test(s1.seenNote) && /锚框/.test(s1.pipe2), `${s1.letterbox} · ${s1.pipe2}`);
await page.screenshot({ path: `${OUT}/zoo-ssd.png`, fullPage: false });

/* 选一个框看来源说明 */
await page.locator('#detList .det-item').first().click();
await page.waitForTimeout(150);
const selSsd = await page.locator('#selInfo').textContent();
check('SSDLite 点选：显示锚框来源', /锚框 #\d+/.test(selSsd), selSsd.replace(/\s+/g, ' ').slice(0, 60));

/* ---------- Faster R-CNN ---------- */
t = Date.now();
await page.locator('.model-chip[data-model="frcnn-mnv3"]').click();
await page.waitForFunction(() => document.querySelector('.model-chip.is-active')?.dataset.model === 'frcnn-mnv3' && document.querySelector('#resultLive')?.hidden === false && document.querySelector('#statKeepLabel')?.textContent && document.querySelector('#statKept')?.textContent !== '0', null, { timeout: 120000 });
await page.waitForTimeout(300);
const tFrcnn = Date.now() - t;
const s2 = await snapshot();
check('切到 Faster R-CNN：两阶段推理出框', s2.active === 'frcnn-mnv3' && s2.items > 0, `${s2.meta} · ${s2.items} 个框 · RPN ${s2.raw} · 切换+推理 ${tFrcnn}ms`);
check('Faster R-CNN 文案/输入尺寸/流程切换', s2.letterbox === '448 × 448' && /RPN/.test(s2.pipe2), `${s2.rawLabel} ${s2.raw} · ${s2.filtered} → ${s2.kept}`);
await page.screenshot({ path: `${OUT}/zoo-frcnn.png`, fullPage: false });

await page.locator('#detList .det-item').first().click();
await page.waitForTimeout(150);
const selF = await page.locator('#selInfo').textContent();
check('Faster R-CNN 点选：显示 RoI 来源', /RoI #\d+/.test(selF), selF.replace(/\s+/g, ' ').slice(0, 60));

/* 阈值滑块：不重跑模型，只重算后处理 */
const before = await page.locator('#statFiltered').textContent();
await page.locator('#confSlider').evaluate((el) => {
  el.value = '0.6';
  el.dispatchEvent(new Event('input', { bubbles: true }));
});
await page.waitForTimeout(250);
const after = await page.locator('#statFiltered').textContent();
check('Faster R-CNN 调阈值：只重算后处理', before !== after, `${before} → ${after}`);

/* 换图：SSD 与 Faster R-CNN 在不同示例图上 */
await page.locator('#sampleStrip .sample-thumb[data-sample="dog"]').click();
await page.waitForFunction(() => document.querySelector('#stageTag')?.textContent.includes('摩托车') && document.querySelector('#resultLive')?.hidden === false && document.querySelector('#statKept')?.textContent !== '0', null, { timeout: 60000 });
const dogF = await snapshot();
check('Faster R-CNN 换图（摩托车与狗）仍出框', dogF.items > 0, `${dogF.meta} · ${dogF.items} 个框`);
await page.screenshot({ path: `${OUT}/zoo-frcnn-dog.png`, fullPage: false });

/* 切回 YOLO：使用缓存会话，直接重跑 */
t = Date.now();
await page.locator('.model-chip[data-model="yolov8n"]').click();
await page.waitForFunction(() => document.querySelector('.model-chip.is-active')?.dataset.model === 'yolov8n' && document.querySelector('#resultLive')?.hidden === false && document.querySelector('#statRaw')?.textContent === '8,400', null, { timeout: 60000 });
const tBack = Date.now() - t;
const s3 = await snapshot();
check('切回 YOLOv8n：复用已加载会话', s3.items > 0, `${s3.meta} · ${tBack}ms`);
await page.screenshot({ path: `${OUT}/zoo-yolo-back.png`, fullPage: false });

/* 英文切换下模型信息同步 */
await page.locator('#langSwitch .lang-btn[data-lang="en"]').click();
await page.waitForTimeout(400);
const enState = await page.evaluate(() => ({
  tag: document.querySelector('#modelTag')?.textContent || '',
  desc: document.querySelector('#modelDesc')?.textContent || '',
  specs: document.querySelector('#modelSpecs')?.textContent || '',
  chip: document.querySelector('.model-chip.is-active small')?.textContent || '',
  rawLabel: document.querySelector('#statRawLabel')?.textContent || '',
  pipe2: document.querySelectorAll('#pipeline > li b')[1]?.textContent || '',
  placeholder: /\{\w+\}/.test(document.body.innerText),
}));
check('切换英文：模型标签/说明/规格/流程同步', /COCO mAP/.test(enState.specs) && enState.rawLabel.length > 0 && enState.pipe2.length > 0 && /forward|grid/i.test(enState.pipe2) && !enState.placeholder, `${enState.tag} · ${enState.rawLabel} · ${enState.pipe2}`);
await page.locator('#langSwitch .lang-btn[data-lang="zh"]').click();
await page.waitForTimeout(300);

check('控制台无报错', errors.length === 0, errors.slice(0, 3).join(' | '));
await browser.close();

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} 项通过`);
if (failed.length) {
  console.error('失败项：' + failed.map((r) => r.name).join('、'));
  process.exitCode = 1;
}
