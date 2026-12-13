export const REGIONS = ['West', 'East', 'Central', 'South'];
export const SEGMENTS = ['Consumer', 'Corporate', 'Home office'];
export const CATEGORIES = ['Technology', 'Furniture', 'Office supplies'];
export const DISCOUNTS = [0, 0.1, 0.2, 0.3, 0.5];
export const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
export const MONTHS_LONG = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
export const WEEKDAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];

export async function loadOrders() {
  const res = await fetch(`${import.meta.env.BASE_URL}data/retail_orders.csv`);
  if (!res.ok) throw new Error(`Could not load data (${res.status})`);
  const lines = (await res.text()).trim().split('\n');
  const rows = new Array(lines.length - 1);
  for (let i = 1; i < lines.length; i++) {
    const c = lines[i].split(',');
    rows[i - 1] = {
      weekday: c[2], month: +c[3], year: +c[4], region: c[5], segment: c[6], category: c[7],
      sub: c[8], discount: +c[10], revenue: +c[11], profit: +c[12],
    };
  }
  return rows;
}

const match = (r, f) =>
  (f.region === 'All' || r.region === f.region) &&
  (f.category === 'All' || r.category === f.category) &&
  (f.segment === 'All' || r.segment === f.segment);

// One pass over the orders; every chart reads from this result.
export function aggregate(rows, filters) {
  const noRegion = { ...filters, region: 'All' };
  const k = { revenue: 0, profit: 0, orders: 0, rev2024: 0, rev2025: 0 };
  const monthly = MONTHS.map((m) => ({ month: m, y2024: 0, y2025: 0 }));
  const region = Object.fromEntries(REGIONS.map((r) => [r, 0]));
  const catSeg = Object.fromEntries(CATEGORIES.map((c) => [c, { category: c, Consumer: 0, Corporate: 0, 'Home office': 0, total: 0 }]));
  const sub = {};
  const disc = Object.fromEntries(DISCOUNTS.map((d) => [d, { revenue: 0, profit: 0, orders: 0 }]));
  const heat = Object.fromEntries(WEEKDAYS.map((w) => [w, new Array(12).fill(0)]));

  for (const r of rows) {
    if (!match(r, noRegion)) continue;
    region[r.region] += r.revenue; // region chart ignores its own filter so all bars stay visible
    if (filters.region !== 'All' && r.region !== filters.region) continue;
    k.revenue += r.revenue; k.profit += r.profit; k.orders += 1;
    if (r.year === 2024) { k.rev2024 += r.revenue; monthly[r.month - 1].y2024 += r.revenue; }
    else { k.rev2025 += r.revenue; monthly[r.month - 1].y2025 += r.revenue; }
    catSeg[r.category][r.segment] += r.revenue; catSeg[r.category].total += r.revenue;
    (sub[r.sub] ||= { sub: r.sub, profit: 0, revenue: 0 }).profit += r.profit;
    sub[r.sub].revenue += r.revenue;
    const d = disc[r.discount]; d.revenue += r.revenue; d.profit += r.profit; d.orders += 1;
    heat[r.weekday][r.month - 1] += 1;
  }

  return {
    kpi: {
      ...k,
      aov: k.orders ? k.revenue / k.orders : 0,
      margin: k.revenue ? k.profit / k.revenue : 0,
      yoy: k.rev2024 ? k.rev2025 / k.rev2024 - 1 : 0,
    },
    monthly,
    region: REGIONS.map((r) => ({ region: r, revenue: region[r] })).sort((a, b) => b.revenue - a.revenue),
    catSeg: CATEGORIES.map((c) => catSeg[c]).filter((c) => filters.category === 'All' || c.category === filters.category).sort((a, b) => b.total - a.total),
    sub: Object.values(sub).sort((a, b) => b.profit - a.profit),
    discount: DISCOUNTS.map((d) => ({ level: `${d * 100}%`, discount: d, margin: disc[d].revenue ? disc[d].profit / disc[d].revenue : 0, ...disc[d] })),
    heat,
  };
}
