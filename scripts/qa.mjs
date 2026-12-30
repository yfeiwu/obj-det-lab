/**
 * 冒烟测试：验证页面在真实浏览器里能跑通「加载模型 → 推理 → 各互动模块 → 中英切换」。
 *
 * 用法：
 *   npm run preview            # 另开一个终端，先启动构建产物（http://127.0.0.1:4174）
 *   npm run qa                 # 默认打开上面的地址
 *   QA_URL=http://127.0.0.1:5174/ CHROME_EXE=/path/to/chrome npm run qa
 *
 * 依赖 devDependencies 里的 playwright；首次使用需 `npx playwright install chromium`。
 * 若本机已有 Chromium/Chrome，可用 CHROME_EXE 指向可执行文件跳过下载。
 * 截图写入 test-results/（已 gitignore）。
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
const netRequests = [];
const browser = await chromium.launch({ headless: true, ...(EXE ? { executablePath: EXE } : {}) });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
page.on('console', (msg) => {
  if (msg.type() === 'error') errors.push('console: ' + msg.text());
});
page.on('pageerror', (err) => errors.push('pageerror: ' + err.message));
page.on('requestfinished', (req) => {
  const u = req.url();
  if (/\.wasm|\.onnx|\.mjs/.test(u)) netRequests.push(u.replace(BASE, ''));
});
page.on('requestfailed', (req) => errors.push('requestfailed: ' + req.url()));

/* ---------- 首次加载与真实推理 ---------- */
await page.goto(BASE, { waitUntil: 'domcontentloaded' });
const t0 = Date.now();
await page.waitForFunction(
  () => {
    const live = document.querySelector('#resultLive');
    const err = document.querySelector('#resultError');
    return (live && !live.hidden) || (err && !err.hidden);
  },
  null,
  { timeout: 90000 }
);
const bootMs = Date.now() - t0;
const first = await page.evaluate(() => ({
  live: !document.querySelector('#resultLive').hidden,
  error: !document.querySelector('#resultError').hidden,
  modelText: document.querySelector('#modelStatusText')?.textContent || '',
  raw: document.querySelector('#statRaw')?.textContent,
  kept: document.querySelector('#statKept')?.textContent,
  items: document.querySelectorAll('#detList .det-item').length,
  firstItem: document.querySelector('#detList .det-item')?.textContent?.replace(/\s+/g, ' ').trim() || '',
  runMeta: document.querySelector('#runMeta')?.textContent || '',
  thumbs: document.querySelectorAll('#sampleStrip .sample-thumb').length,
}));
check('模型加载并完成首次推理', first.live && !first.error, `${bootMs} ms · ${first.runMeta}`);
check('示例图上的检测结果非空', first.items > 0 && first.items === Number(String(first.kept).replace(/,/g, '')), `first=${first.firstItem}`);
check('8 张离线示例图', first.thumbs === 8, `thumbs=${first.thumbs}`);

await page.evaluate(() => document.querySelector('#demo').scrollIntoView({ block: 'start' }));
await page.waitForTimeout(700);
await page.screenshot({ path: `${OUT}/demo.png` });

/* ---------- 阈值与 NMS（只重算后处理） ---------- */
const setRange = async (sel, value) => {
  await page.evaluate(
    ([s, v]) => {
      const el = document.querySelector(s);
      el.value = String(v);
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
    },
    [sel, value]
  );
  await page.waitForTimeout(250);
};
const readCounts = () =>
  page.evaluate(() => ({
    conf: document.querySelector('#confValue').textContent,
    filtered: Number(document.querySelector('#statFiltered').textContent.replace(/,/g, '')),
    kept: Number(document.querySelector('#statKept').textContent.replace(/,/g, '')),
    items: document.querySelectorAll('#detList .det-item').length,
  }));

await setRange('#confSlider', 0.25);
const c25 = await readCounts();
await setRange('#confSlider', 0.5);
const c50 = await readCounts();
check('调高置信度阈值 → 保留框不增', c50.kept <= c25.kept && c50.filtered < c25.filtered, `${c25.kept} → ${c50.kept}（过滤 ${c25.filtered} → ${c50.filtered}）`);

await setRange('#confSlider', 0.25);
await page.locator('#nmsToggle').click({ force: true });
await page.waitForTimeout(300);
const nmsOff = await readCounts();
const iouMuted = await page.evaluate(() => document.querySelector('#iouRow').classList.contains('is-muted'));
check('关闭 NMS → 候选框全部保留', nmsOff.items === nmsOff.kept && nmsOff.kept > c25.kept && iouMuted, `${nmsOff.kept} 个候选框`);
await page.locator('#nmsToggle').click({ force: true });
await page.waitForTimeout(300);
const nmsOn = await readCounts();
check('重新打开 NMS → 回到去重结果', nmsOn.kept === c25.kept, `${nmsOn.kept} 个框`);

/* ---------- 点选联动 ---------- */
await page.locator('#detList .det-item').first().click();
await page.waitForTimeout(250);
const sel = await page.evaluate(() => ({
  info: document.querySelector('#selInfo')?.textContent?.replace(/\s+/g, ' ').trim() || '',
  active: document.querySelectorAll('#detList .det-item.is-active').length,
}));
check('点选检测框 → 高亮并显示候选框来源', sel.active === 1 && /候选框 #\d+/.test(sel.info), sel.info.slice(0, 60));
await page.screenshot({ path: `${OUT}/demo-selected.png` });

/* ---------- 切换示例图 ---------- */
await page.locator('#sampleStrip .sample-thumb').nth(2).click();
await page.waitForTimeout(2500);
const second = await page.evaluate(() => ({
  active: document.querySelector('#sampleStrip .sample-thumb.is-active')?.dataset.sample || '',
  kept: document.querySelector('#statKept').textContent,
  items: document.querySelectorAll('#detList .det-item').length,
  meta: document.querySelector('#inputMeta')?.textContent || '',
}));
check('切换示例图并重新推理', second.active === 'dog' && second.items > 0, `${second.active} · ${second.meta} · 检出 ${second.kept}`);

/* ---------- 视力测试 ---------- */
const modeBtns = page.locator('#modeControl .seg-btn');
await modeBtns.nth(1).click();
await page.waitForTimeout(1800);
const pixel = await page.evaluate(() => ({
  desc: document.querySelector('#modeDesc')?.textContent || '',
  kept: Number(document.querySelector('#statKept').textContent.replace(/,/g, '')),
}));
check('视力测试（马赛克 32×32）重跑推理', pixel.desc.length > 10, `检出 ${pixel.kept} 个`);
await page.screenshot({ path: `${OUT}/mode-pixel.png` });
await modeBtns.nth(0).click();
await page.waitForTimeout(1500);

/* ---------- 网格实验室 ---------- */
await page.evaluate(() => document.querySelector('#grid').scrollIntoView({ block: 'start' }));
await page.waitForTimeout(500);
const gridTabs = page.locator('#gridTabs .seg-btn');
for (let i = 0; i < 1; i++) await gridTabs.nth(i).click();
await page.waitForTimeout(250);
const gbox = await page.locator('#gridCanvas').boundingBox();
if (gbox) {
  await page.mouse.move(gbox.x + gbox.width * 0.5, gbox.y + gbox.height * 0.4);
  await page.waitForTimeout(250);
}
const gridHover = await page.evaluate(() => document.querySelector('#gridInfo')?.textContent?.replace(/\s+/g, ' ').trim() || '');
check('网格实验室：悬停单元格给出行列与坐标', /第 \d+ 行/.test(gridHover), gridHover.slice(0, 60));
await page.screenshot({ path: `${OUT}/grid.png` });

/* ---------- NMS 实验室 ---------- */
await page.evaluate(() => document.querySelector('#nms').scrollIntoView({ block: 'start' }));
await page.waitForTimeout(500);
const verdictBefore = await page.locator('#iouVerdict').textContent();
await page.locator('#iouCanvas').scrollIntoViewIfNeeded();
await page.waitForTimeout(400);
const ibox = await page.locator('#iouCanvas').boundingBox();
if (ibox) {
  await page.mouse.move(ibox.x + ibox.width * 0.5, ibox.y + ibox.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(ibox.x + ibox.width * 0.72, ibox.y + ibox.height * 0.5, { steps: 8 });
  await page.mouse.up();
  await page.waitForTimeout(250);
}
const verdictAfter = await page.locator('#iouVerdict').textContent();
check('IoU 计算器：拖拽 B 框后读数变化', verdictBefore !== verdictAfter, `${verdictBefore?.split('：')[0]} → ${verdictAfter?.split('：')[0]}`);

let nmsClicks = 0;
for (let i = 0; i < 6; i++) {
  if (await page.locator('#nmsNext').isDisabled()) break;
  await page.locator('#nmsNext').click();
  await page.waitForTimeout(600);
  nmsClicks += 1;
}
const nmsLab = await page.evaluate(() => ({
  summary: document.querySelector('#nmsSummary')?.textContent?.replace(/\s+/g, ' ').trim() || '',
  summaryHidden: document.querySelector('#nmsSummary').hidden,
  steps: document.querySelectorAll('#nmsLog .nms-log-step').length,
  hasPlaceholder: /\{\w+\}/.test(document.querySelector('#nmsLog').textContent),
  nextDisabled: document.querySelector('#nmsNext').disabled,
}));
check('NMS 逐步演练：跑完并输出汇总', !nmsLab.summaryHidden && nmsLab.steps > 0 && nmsLab.nextDisabled, nmsLab.summary.slice(0, 50));
check('NMS 文案占位符全部替换', !nmsLab.hasPlaceholder);
await page.screenshot({ path: `${OUT}/nms.png` });

/* ---------- 小测 ---------- */
await page.evaluate(() => document.querySelector('#quiz').scrollIntoView({ block: 'start' }));
await page.waitForTimeout(400);
const cards = page.locator('#quizGrid .quiz-card');
const cardCount = await cards.count();
for (let i = 0; i < cardCount; i++) {
  await cards.nth(i).locator('.quiz-opt').first().click();
  await page.waitForTimeout(120);
}
const quiz = await page.evaluate(() => ({
  answered: document.querySelector('#quizAnswered').textContent,
  hidden: document.querySelector('#quizResult').hidden,
}));
check('小测：作答后给出得分', quiz.answered === String(cardCount) && !quiz.hidden, `${quiz.answered}/${cardCount}`);

/* ---------- 语言切换 ---------- */
await page.locator('#langSwitch .lang-btn[data-lang="en"]').click();
await page.waitForTimeout(500);
const en = await page.evaluate(() => ({
  lang: document.documentElement.lang,
  nav: document.querySelector('.nav-link')?.textContent?.trim(),
  keep: document.querySelector('#statKeepLabel')?.textContent,
  summary: document.querySelector('#nmsSummary')?.textContent?.replace(/\s+/g, ' ').trim() || '',
  stored: localStorage.getItem('obj-det-lab-lang'),
  placeholder: /\{\w+\}/.test(document.body.innerText),
}));
check('切换英文：静态与动态文案同步', en.lang === 'en' && en.nav === 'Live demo' && en.stored === 'en' && /kept/.test(en.summary), en.summary.slice(0, 50));
check('英文文案无残留占位符', !en.placeholder);
await page.screenshot({ path: `${OUT}/en.png` });
await page.locator('#langSwitch .lang-btn[data-lang="zh"]').click();
await page.waitForTimeout(300);

/* ---------- 跨站联动（AI 视觉三站） ---------- */
const bridge = await page.evaluate(() => ({
  series: document.querySelectorAll('.lab-series-link').length,
  current: document.querySelector('.lab-series-link.is-current')?.dataset.lab || '',
  hidden: document.querySelector('#labNext')?.hidden,
  links: [...document.querySelectorAll('#labNext a[data-lab-link]')].map((a) => ({ lab: a.dataset.labLink, href: a.href })),
}));
const segLink = bridge.links.find((l) => l.lab === 'seg');
check(
  '跨站联动：顶部系列条 + 结果区同图接力链接带 ?img= 与 from=det',
  bridge.series === 3 &&
    bridge.current === 'det' &&
    bridge.links.length === 2 &&
    !bridge.hidden &&
    segLink?.href.startsWith('https://yfeiwu.github.io/seg-lab/?') &&
    segLink.href.includes('img=') &&
    segLink.href.includes('from=det'),
  segLink?.href
);
const sharedImg = encodeURIComponent(new URL('samples/dog.jpg', BASE).href);
await page.goto(`${BASE}?img=${sharedImg}&from=seg#demo`, { waitUntil: 'domcontentloaded' });
await page.waitForFunction(
  () => {
    const live = document.querySelector('#resultLive');
    const err = document.querySelector('#resultError');
    return (live && !live.hidden) || (err && !err.hidden);
  },
  null,
  { timeout: 90000 }
);
const arrived = await page.evaluate(() => ({
  banner: !document.querySelector('#labArrive').hidden,
  from: document.querySelector('#labArriveFrom')?.textContent?.trim() || '',
  tag: document.querySelector('#stageTag')?.textContent || '',
  meta: document.querySelector('#inputMeta')?.textContent || '',
  items: document.querySelectorAll('#detList .det-item').length,
}));
check(
  '跨站到达：带入图片并重新检测（横幅 + 标签 + 检测结果）',
  arrived.banner && arrived.from === '像素实验室' && arrived.tag.includes('跨站') && arrived.meta.includes('跨站带入') && arrived.items > 0,
  `${arrived.tag} · ${arrived.meta} · ${arrived.items} 个框`
);
await page.click('#labArriveReset');
await page.waitForFunction(() => document.querySelector('#stageTag')?.textContent.includes('示例'), null, { timeout: 30000 });
const bridgeReset = await page.evaluate(() => ({
  banner: document.querySelector('#labArrive').hidden,
  search: location.search,
}));
check('跨站到达：换回默认示例后横幅隐藏、地址清理', bridgeReset.banner && bridgeReset.search === '', `search="${bridgeReset.search}"`);

/* ---------- 资源加载 ---------- */
const onnx = netRequests.find((u) => u.endsWith('.onnx'));
const wasm = netRequests.find((u) => u.endsWith('.wasm'));
check('模型与 wasm 都从站内相对路径加载', onnx === 'model/yolov8n.onnx' && wasm === 'vendor/ort/ort-wasm-simd-threaded.wasm', `${onnx} + ${wasm}`);
check('页面运行无报错', errors.length === 0, errors.slice(0, 3).join(' | '));

await browser.close();

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} 项通过`);
if (failed.length) {
  console.error('失败项：' + failed.map((r) => r.name).join('、'));
  process.exitCode = 1;
}
