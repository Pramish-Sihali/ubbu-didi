// Generates the simulated retail dataset (50,000 orders, 2024-2025).
// Deterministic: fixed seed 20261207. Run: node scripts/generate_data.js
const fs = require('fs');
const path = require('path');

const SEED = 20261207;
const N = 50000;

// mulberry32 seeded PRNG
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(SEED);
const normal = () => {
  let u = 0; while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
};
function sampler(items, weights) {
  const total = weights.reduce((a, b) => a + b, 0);
  const cum = []; let s = 0;
  for (const w of weights) { s += w / total; cum.push(s); }
  return () => {
    const r = rand();
    let lo = 0, hi = cum.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (r <= cum[mid]) hi = mid; else lo = mid + 1; }
    return items[lo];
  };
}

// --- Calendar: Q4 seasonality, ~12% growth in 2025, fewer weekend orders ---
const MONTH_W = [0.80, 0.74, 0.84, 0.88, 0.92, 0.95, 0.93, 0.97, 1.06, 1.30, 1.62, 1.78];
const YEAR_W = { 2024: 1.0, 2025: 1.105 };
const WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const WEEKDAY_W = [0.42, 1.0, 1.06, 1.08, 1.05, 0.97, 0.50];
const days = [], dayW = [];
for (let d = new Date(Date.UTC(2024, 0, 1)); d <= new Date(Date.UTC(2025, 11, 31)); d = new Date(d.getTime() + 86400000)) {
  const y = d.getUTCFullYear(), m = d.getUTCMonth();
  const dim = new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
  days.push(d);
  dayW.push((YEAR_W[y] * MONTH_W[m] * WEEKDAY_W[d.getUTCDay()]) / dim);
}
const pickDay = sampler(days, dayW);

// --- Dimensions ---
const pickRegion = sampler(['West', 'East', 'Central', 'South'], [0.32, 0.29, 0.22, 0.17]);
const pickSegment = sampler(['Consumer', 'Corporate', 'Home office'], [0.51, 0.30, 0.19]);

// sub-category: [category, share of orders, base unit price, base margin at list price]
const SUBS = {
  Phones:      ['Technology',      0.070, 420, 0.26],
  Laptops:     ['Technology',      0.045, 980, 0.22],
  Accessories: ['Technology',      0.085,  65, 0.30],
  Monitors:    ['Technology',      0.040, 310, 0.24],
  Chairs:      ['Furniture',       0.070, 240, 0.24],
  Tables:      ['Furniture',       0.040, 520, 0.10],
  Bookcases:   ['Furniture',       0.035, 330, 0.12],
  Desks:       ['Furniture',       0.035, 450, 0.23],
  Paper:       ['Office supplies', 0.150,  18, 0.34],
  Binders:     ['Office supplies', 0.140,  14, 0.32],
  Storage:     ['Office supplies', 0.100,  85, 0.26],
  Pens:        ['Office supplies', 0.110,   9, 0.34],
  Labels:      ['Office supplies', 0.080,   7, 0.36],
};
const subNames = Object.keys(SUBS);
const pickSub = sampler(subNames, subNames.map((k) => SUBS[k][1]));

const DISCOUNTS = [0, 0.1, 0.2, 0.3, 0.5];
const pickDiscount = sampler(DISCOUNTS, [0.45, 0.22, 0.18, 0.10, 0.05]);
// Tables and Bookcases are discounted more heavily -> loss-making overall
const pickDiscountHeavy = sampler(DISCOUNTS, [0.28, 0.20, 0.22, 0.19, 0.11]);
// Central region discounts slightly more often
const pickDiscountCentral = sampler(DISCOUNTS, [0.38, 0.22, 0.20, 0.13, 0.07]);

const pickQtySmall = sampler([1, 2, 3, 4, 5, 6], [0.46, 0.27, 0.14, 0.07, 0.04, 0.02]);
const pickQtyLarge = sampler([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12], [0.10, 0.16, 0.17, 0.15, 0.12, 0.09, 0.07, 0.05, 0.04, 0.03, 0.02]);
const SEGMENT_PRICE = { Consumer: 1.0, Corporate: 1.12, 'Home office': 0.95 };

const rows = [];
for (let i = 0; i < N; i++) {
  const date = pickDay();
  const region = pickRegion();
  const segment = pickSegment();
  const sub = pickSub();
  const [category, , unitPrice, baseMargin] = SUBS[sub];
  const heavy = sub === 'Tables' || sub === 'Bookcases';
  const discount = heavy ? pickDiscountHeavy() : region === 'Central' ? pickDiscountCentral() : pickDiscount();
  const quantity = category === 'Office supplies' ? pickQtyLarge() : pickQtySmall();
  const price = unitPrice * SEGMENT_PRICE[segment] * Math.exp(0.30 * normal() - 0.045);
  const list = price * quantity;
  const revenue = list * (1 - discount);
  // cost is tied to list price, so deeper discounts eat the margin
  const cost = list * (1 - baseMargin) * (1 + 0.05 * normal());
  rows.push({ date, region, segment, category, sub, quantity, discount, revenue, profit: revenue - cost });
}
rows.sort((a, b) => a.date - b.date);

const header = 'order_id,order_date,weekday,month,year,region,segment,category,sub_category,quantity,discount,revenue,profit';
const lines = rows.map((r, i) => {
  const iso = r.date.toISOString().slice(0, 10);
  const y = r.date.getUTCFullYear();
  return [
    `ORD-${y}-${String(i + 1).padStart(6, '0')}`, iso, WEEKDAYS[r.date.getUTCDay()], r.date.getUTCMonth() + 1, y,
    r.region, r.segment, r.category, r.sub, r.quantity, r.discount, r.revenue.toFixed(2), r.profit.toFixed(2),
  ].join(',');
});
const csv = header + '\n' + lines.join('\n') + '\n';
const root = path.join(__dirname, '..');
for (const out of [path.join(root, 'data', 'retail_orders.csv'), path.join(root, 'dashboard', 'public', 'data', 'retail_orders.csv')]) {
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, csv);
}

// --- Summary printed for verification ---
const sum = (arr, f) => arr.reduce((a, r) => a + f(r), 0);
const by = (key) => { const m = {}; for (const r of rows) { const k = key(r); (m[k] ||= []).push(r); } return m; };
const rev = (a) => sum(a, (r) => r.revenue), prof = (a) => sum(a, (r) => r.profit);
const yr = by((r) => r.date.getUTCFullYear());
console.log('rows', rows.length, '| revenue', rev(rows).toFixed(0), '| profit', prof(rows).toFixed(0), '| margin', (prof(rows) / rev(rows) * 100).toFixed(1) + '%');
console.log('YoY revenue growth', ((rev(yr[2025]) / rev(yr[2024]) - 1) * 100).toFixed(1) + '%', '| orders', yr[2024].length, yr[2025].length);
const q = by((r) => 'Q' + (Math.floor(r.date.getUTCMonth() / 3) + 1));
console.log('revenue share by quarter', Object.keys(q).sort().map((k) => k + ' ' + (rev(q[k]) / rev(rows) * 100).toFixed(1) + '%').join(', '));
const wk = by((r) => (r.date.getUTCDay() % 6 === 0 ? 'weekend' : 'weekday'));
console.log('avg orders per day: weekday', (wk.weekday.length / 522).toFixed(1), 'weekend', (wk.weekend.length / 209).toFixed(1));
const sc = by((r) => r.sub);
console.log('profit by sub-category:', subNames.map((k) => `${k} ${Math.round(prof(sc[k]) / 1000)}K`).join(', '));
const dc = by((r) => r.discount);
console.log('margin by discount:', DISCOUNTS.map((d) => `${d}: ${(prof(dc[d]) / rev(dc[d]) * 100).toFixed(1)}%`).join(', '));
