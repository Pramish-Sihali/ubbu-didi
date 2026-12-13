import React, { useEffect, useMemo, useState } from 'react';
import { loadOrders, aggregate, REGIONS, CATEGORIES, SEGMENTS, MONTHS_LONG, WEEKDAYS } from './data.js';
import { money, pct, signedPct, int } from './format.js';
import {
  C, Card, TrendChart, RegionChart, CategorySegmentChart, SegmentLegend,
  SubCategoryChart, GainLossLegend, DiscountChart, Heatmap,
} from './Charts.jsx';

const EMPTY = { region: 'All', category: 'All', segment: 'All' };

function Select({ id, label, value, options, onChange }) {
  return (
    <label className="filter" htmlFor={id}>
      <span>{label}</span>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="All">All</option>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );
}

function Kpi({ label, value, note }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      <div className="kpi-note">{note}</div>
    </div>
  );
}

const list = (a) => (a.length <= 1 ? a.join('') : `${a.slice(0, -1).join(', ')} and ${a[a.length - 1]}`);

// One-line insight per chart, recomputed from the filtered data so it never goes stale
function insights(a) {
  const peak = a.monthly.reduce((b, m, i) => (m.y2025 + m.y2024 > b.v ? { i, v: m.y2025 + m.y2024 } : b), { i: 0, v: -1 });
  const top = a.region[0];
  const regionTotal = a.region.reduce((s, r) => s + r.revenue, 0);
  const cat = a.catSeg[0];
  const seg = SEGMENTS.reduce((b, s) => (cat[s] > cat[b] ? s : b), SEGMENTS[0]);
  const losers = a.sub.filter((s) => s.profit < 0).map((s) => s.sub).reverse();
  const firstNeg = a.discount.findIndex((d) => d.margin < 0);
  const wk = (days) => days.reduce((s, w) => s + a.heat[w].reduce((x, y) => x + y, 0), 0) / days.length;
  const weekend = wk(['Saturday', 'Sunday']), weekday = wk(WEEKDAYS.slice(0, 5));
  const monthTotals = MONTHS_LONG.map((_, m) => WEEKDAYS.reduce((s, w) => s + a.heat[w][m], 0));
  const busiest = MONTHS_LONG[monthTotals.indexOf(Math.max(...monthTotals))];
  return {
    trend: `Revenue peaks in ${MONTHS_LONG[peak.i]}, and 2025 runs ${pct(Math.abs(a.kpi.yoy))} ${a.kpi.yoy >= 0 ? 'above' : 'below'} 2024.`,
    region: `${top.region} leads with ${pct(regionTotal ? top.revenue / regionTotal : 0, 0)} of revenue. Click a bar to filter.`,
    catSeg: `${cat.category} is the largest category, and ${seg} buys ${pct(cat.total ? cat[seg] / cat.total : 0, 0)} of it.`,
    sub: losers.length
      ? `${list(losers)} ${losers.length > 1 ? 'lose' : 'loses'} money, while ${a.sub[0].sub} is the top earner.`
      : `Every sub-category is profitable, and ${a.sub[0]?.sub} is the top earner.`,
    discount: firstNeg > 0
      ? `Margin turns negative above a ${a.discount[firstNeg - 1].level} discount.`
      : firstNeg === 0 ? 'Margin is negative at every discount level.' : 'Margin stays positive at every discount level.',
    heat: `Weekend days carry ${pct(weekday ? 1 - weekend / weekday : 0, 0)} fewer orders than weekdays, and volume peaks in ${busiest}.`,
  };
}

export default function App() {
  const [rows, setRows] = useState(null);
  const [error, setError] = useState(null);
  const [filters, setFilters] = useState(EMPTY);

  useEffect(() => { loadOrders().then(setRows).catch((e) => setError(e.message)); }, []);
  const a = useMemo(() => (rows ? aggregate(rows, filters) : null), [rows, filters]);

  if (error) return <main className="page"><p role="alert">Could not load the dataset: {error}</p></main>;
  if (!a) return <main className="page"><p>Loading 50,000 orders…</p></main>;

  const set = (key) => (value) => setFilters((f) => ({ ...f, [key]: value }));
  const toggleRegion = (r) => setFilters((f) => ({ ...f, region: f.region === r ? 'All' : r }));
  const active = Object.values(filters).some((v) => v !== 'All');
  const t = insights(a);
  const k = a.kpi;
  const scope = active
    ? Object.values(filters).filter((v) => v !== 'All').join(', ')
    : 'all regions, categories and segments';

  return (
    <main className="page" data-ready="true">
      <header className="top">
        <div>
          <h1>Retail sales dashboard</h1>
          <p className="dataset">Simulated dataset, 50,000 orders, 2024 to 2025</p>
        </div>
      </header>

      <section className="filters" id="filters" aria-label="Filters">
        <Select id="f-region" label="Region" value={filters.region} options={REGIONS} onChange={set('region')} />
        <Select id="f-category" label="Category" value={filters.category} options={CATEGORIES} onChange={set('category')} />
        <Select id="f-segment" label="Segment" value={filters.segment} options={SEGMENTS} onChange={set('segment')} />
        <button type="button" id="reset" onClick={() => setFilters(EMPTY)} disabled={!active}>Reset filters</button>
        <p className="scope" aria-live="polite">Showing {int(k.orders)} orders for {scope}</p>
      </section>

      <section className="kpis" id="kpis" aria-label="Key figures">
        <Kpi label="Revenue" value={money(k.revenue)} note={`2025 ${money(k.rev2025)} · 2024 ${money(k.rev2024)}`} />
        <Kpi label="Profit" value={money(k.profit)} note={k.profit >= 0 ? 'Net gain after discounts' : 'Net loss after discounts'} />
        <Kpi label="Orders" value={int(k.orders)} note={`Avg order value ${money(k.aov, true)}`} />
        <Kpi label="Profit margin" value={pct(k.margin)} note="Profit as a share of revenue" />
        <Kpi label="YoY growth" value={`${k.yoy >= 0 ? '▲' : '▼'} ${signedPct(k.yoy)}`} note="Revenue, 2025 vs 2024" />
      </section>

      <Card id="fig-trend" title="Monthly revenue" subtitle={t.trend}
        ariaLabel={`Line chart of monthly revenue, 2025 as a solid blue line and 2024 as a dashed gray line. ${t.trend}`}
        legend={
          <ul className="legend" aria-label="Year legend">
            <li><span className="line-key" style={{ borderColor: C.blue }} />2025</li>
            <li><span className="line-key dashed" style={{ borderColor: C.gray }} />2024</li>
          </ul>
        }>
        <TrendChart data={a.monthly} />
      </Card>

      <div className="row two">
        <Card id="fig-region" title="Revenue by region" subtitle={t.region}
          ariaLabel={`Horizontal bar chart of revenue by region. ${a.region.map((r) => `${r.region} ${money(r.revenue)}`).join(', ')}.`}>
          <RegionChart data={a.region} selected={filters.region} onSelect={toggleRegion} />
        </Card>
        <Card id="fig-category" title="Category revenue by segment" subtitle={t.catSeg} legend={<SegmentLegend />}
          ariaLabel={`Stacked horizontal bar chart of category revenue split by customer segment. ${a.catSeg.map((c) => `${c.category} ${money(c.total)}`).join(', ')}.`}>
          <CategorySegmentChart data={a.catSeg} />
        </Card>
      </div>

      <div className="row two">
        <Card id="fig-subcategory" title="Profit by sub-category" subtitle={t.sub} legend={<GainLossLegend />}
          ariaLabel={`Sorted diverging bar chart of profit by sub-category, blue for profit and red for loss. ${a.sub.map((s) => `${s.sub} ${money(s.profit)}`).join(', ')}.`}>
          <SubCategoryChart data={a.sub} />
        </Card>
        <Card id="fig-discount" title="Profit margin by discount level" subtitle={t.discount} legend={<GainLossLegend />}
          ariaLabel={`Column chart of profit margin by discount level. ${a.discount.map((d) => `${d.level} discount ${pct(d.margin)}`).join(', ')}.`}>
          <DiscountChart data={a.discount} />
        </Card>
      </div>

      <Card id="fig-heatmap" title="Order volume by weekday and month" subtitle={t.heat}
        ariaLabel={`Heatmap of order counts by weekday and month, darker blue means more orders. ${t.heat}`}>
        <Heatmap heat={a.heat} />
      </Card>

      <footer className="foot">Simulated dataset, 50,000 orders, 2024 to 2025. Generated with a fixed random seed (20261207).</footer>
    </main>
  );
}
