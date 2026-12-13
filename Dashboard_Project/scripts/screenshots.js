// Captures dashboard screenshots with Puppeteer.
// Usage: (cd dashboard && npm run build && npm run preview) in one terminal, then: node scripts/screenshots.js
const path = require('path');
const fs = require('fs');
const puppeteer = require('puppeteer-core');

const URL = process.env.DASHBOARD_URL || 'http://localhost:4173/';
const CHROME = process.env.CHROME_PATH || '/usr/bin/google-chrome';
const OUT = path.join(__dirname, '..', 'screenshots');

const FIGS = [
  ['#kpis', 'fig1_kpis.png'],
  ['#fig-trend', 'fig2_trend.png'],
  ['#fig-region', 'fig3_region.png'],
  ['#fig-category', 'fig4_category_segment.png'],
  ['#fig-subcategory', 'fig5_subcategory_profit.png'],
  ['#fig-discount', 'fig6_discount_margin.png'],
  ['#fig-heatmap', 'fig7_heatmap.png'],
];

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--no-sandbox'] });
  const page = await browser.newPage();
  await page.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 2 });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await page.goto(URL, { waitUntil: 'networkidle0' });
  await page.waitForSelector('[data-ready="true"] .recharts-surface');
  const settle = () => new Promise((r) => setTimeout(r, 500));
  await settle();

  await page.screenshot({ path: path.join(OUT, 'dashboard_full.png'), fullPage: true });
  for (const [sel, file] of FIGS) {
    const el = await page.$(sel);
    await el.screenshot({ path: path.join(OUT, file) });
  }

  // Tooltip on hover (trend chart, around October)
  const card = await page.$('#fig-trend');
  await card.scrollIntoView();
  const box = await (await page.$('#fig-trend .recharts-wrapper')).boundingBox();
  await page.mouse.move(box.x + box.width * 0.78, box.y + box.height * 0.45);
  await settle();
  const cb = await card.boundingBox();
  const scrollY = await page.evaluate(() => window.scrollY);
  await page.screenshot({ path: path.join(OUT, 'fig8_tooltip_hover.png'), clip: { x: cb.x, y: cb.y + scrollY, width: cb.width, height: cb.height } });
  await page.mouse.move(5, 5);

  // Interactivity: click the West bar in the region chart, which filters the whole dashboard
  const bars = await page.$$('#fig-region .recharts-bar-rectangle');
  await bars[0].click();
  await page.mouse.move(5, 5);
  await settle();
  const region = await page.$eval('#f-region', (s) => s.value);
  await page.screenshot({ path: path.join(OUT, 'dashboard_filtered_west.png'), fullPage: true });

  await browser.close();
  console.log('filter after bar click:', region, '| console errors:', errors.length ? errors : 'none');
})().catch((e) => { console.error(e); process.exit(1); });
