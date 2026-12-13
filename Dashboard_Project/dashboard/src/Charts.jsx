import React, { useState } from 'react';
import {
  ResponsiveContainer, LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Cell, ReferenceLine, LabelList,
} from 'recharts';
import { money, moneyTick, pct, int } from './format.js';
import { SEGMENTS, MONTHS, MONTHS_LONG, WEEKDAYS } from './data.js';

export const C = {
  blue: '#257de0', red: '#d6453d', gray: '#8a939e', muted: '#cfd4da',
  grid: '#eceef1', axis: '#c9ced5', text: '#1f2933', sub: '#5b6672',
  seg: { Consumer: '#257de0', Corporate: '#f47230', 'Home office': '#00b894' },
};
const tick = { fill: C.sub, fontSize: 12 };

// Round axis ticks (1 / 2 / 2.5 / 5 steps) that cover [min, max]
function niceTicks(min, max, target = 5) {
  const raw = (max - min || 1) / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw * 0.999);
  const ticks = [];
  for (let i = Math.floor(min / step + 1e-9); i <= Math.ceil(max / step - 1e-9); i++) ticks.push(+(i * step).toPrecision(10));
  return ticks;
}
function axis(values, { target = 5, padLow = 0, padHigh = 0 } = {}) {
  const min = Math.min(0, ...values), max = Math.max(0, ...values);
  const ticks = niceTicks(min, max, target);
  const range = max - min || 1;
  const lo = min < 0 ? Math.min(ticks[0], min - padLow * range) : 0;
  const hi = max > 0 ? Math.max(ticks[ticks.length - 1], max + padHigh * range) : 0;
  return { ticks, domain: [lo, hi] };
}
const catTick = { fill: C.text, fontSize: 12 };
// white halo keeps value labels readable where they cross a gridline
const labelStyle = { fill: C.text, fontSize: 12, fontVariantNumeric: 'tabular-nums', stroke: '#fff', strokeWidth: 3, paintOrder: 'stroke' };

export function Card({ id, title, subtitle, ariaLabel, legend, children, className = '' }) {
  return (
    <section className={`card ${className}`} id={id}>
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          <p className="subtitle">{subtitle}</p>
        </div>
        {legend}
      </div>
      <figure role="img" aria-label={ariaLabel}>{children}</figure>
    </section>
  );
}

function Tip({ active, payload, title, rows }) {
  if (!active || !payload || !payload.length) return null;
  const d = payload[0].payload;
  return (
    <div className="tip">
      <div className="tip-title">{title(d)}</div>
      {rows(d).map(([name, value, color, dashed]) => (
        <div className="tip-row" key={name}>
          <span className="tip-name">
            {color && <span className={dashed ? 'key key-dash' : 'key'} style={dashed ? { borderColor: color } : { background: color }} />}
            {name}
          </span>
          <span className="tip-value">{value}</span>
        </div>
      ))}
    </div>
  );
}

// ---- 1. Monthly revenue, 2025 vs 2024 ----
export function TrendChart({ data }) {
  const ax = axis(data.flatMap((d) => [d.y2024, d.y2025]));
  return (
    <ResponsiveContainer width="100%" height={280}>
      <LineChart data={data} margin={{ top: 12, right: 24, bottom: 0, left: 4 }}>
        <CartesianGrid vertical={false} stroke={C.grid} />
        <XAxis dataKey="month" tick={tick} tickLine={false} axisLine={{ stroke: C.axis }} />
        <YAxis tick={tick} tickLine={false} axisLine={false} tickFormatter={moneyTick} width={56} ticks={ax.ticks} domain={ax.domain} />
        <Tooltip
          cursor={{ stroke: C.axis }}
          content={<Tip title={(d) => MONTHS_LONG[MONTHS.indexOf(d.month)]} rows={(d) => [
            ['2025', money(d.y2025, true), C.blue],
            ['2024', money(d.y2024, true), C.gray, true],
            ['Change', d.y2024 ? `${d.y2025 >= d.y2024 ? '+' : ''}${pct(d.y2025 / d.y2024 - 1)}` : 'n/a'],
          ]} />}
        />
        <Line dataKey="y2024" name="2024" stroke={C.gray} strokeWidth={2} strokeDasharray="6 4" dot={false}
          activeDot={{ r: 4, stroke: '#fff', strokeWidth: 2 }} isAnimationActive={false} />
        <Line dataKey="y2025" name="2025" stroke={C.blue} strokeWidth={2} dot={{ r: 3, fill: C.blue, strokeWidth: 0 }}
          activeDot={{ r: 5, stroke: '#fff', strokeWidth: 2 }} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

// ---- 2. Revenue by region (click to filter) ----
export function RegionChart({ data, selected, onSelect }) {
  const ax = axis(data.map((d) => d.revenue), { target: 4 });
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 64, bottom: 0, left: 4 }} barCategoryGap="28%">
        <XAxis type="number" tick={tick} tickLine={false} axisLine={false} tickFormatter={moneyTick} ticks={ax.ticks} domain={ax.domain} />
        <YAxis type="category" dataKey="region" tick={catTick} tickLine={false} axisLine={{ stroke: C.axis }} width={64} />
        <Tooltip cursor={{ fill: '#f5f6f8' }} content={<Tip title={(d) => d.region} rows={(d) => [['Revenue', money(d.revenue, true)]]} />} />
        <Bar dataKey="revenue" maxBarSize={24} radius={[0, 4, 4, 0]} isAnimationActive={false} cursor="pointer"
          onClick={(d) => onSelect(d.region)}>
          {data.map((d) => (
            <Cell key={d.region} fill={selected === 'All' || selected === d.region ? C.blue : C.muted} />
          ))}
          <LabelList dataKey="revenue" position="right" formatter={(v) => money(v)} style={labelStyle} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// ---- 3. Category revenue by segment (stacked) ----
export function SegmentLegend() {
  return (
    <ul className="legend" aria-label="Segment legend">
      {SEGMENTS.map((s) => (
        <li key={s}><span className="swatch" style={{ background: C.seg[s] }} />{s}</li>
      ))}
    </ul>
  );
}
export function CategorySegmentChart({ data }) {
  const ax = axis(data.map((d) => d.total), { target: 4 });
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 64, bottom: 0, left: 4 }} barCategoryGap="28%">
        <XAxis type="number" tick={tick} tickLine={false} axisLine={false} tickFormatter={moneyTick} ticks={ax.ticks} domain={ax.domain} />
        <YAxis type="category" dataKey="category" tick={catTick} tickLine={false} axisLine={{ stroke: C.axis }} width={104} />
        <Tooltip cursor={{ fill: '#f5f6f8' }} content={<Tip title={(d) => d.category} rows={(d) => [
          ...SEGMENTS.map((s) => [s, `${money(d[s], true)} (${pct(d.total ? d[s] / d.total : 0, 0)})`, C.seg[s]]),
          ['Total', money(d.total, true)],
        ]} />} />
        {SEGMENTS.map((s, i) => (
          <Bar key={s} dataKey={s} stackId="a" fill={C.seg[s]} stroke="#fff" strokeWidth={2} maxBarSize={24} isAnimationActive={false}>
            {i === SEGMENTS.length - 1 && (
              <LabelList dataKey="total" position="right" formatter={(v) => money(v)} style={labelStyle} />
            )}
          </Bar>
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

// Value label at the free end of a bar, on the outside, for positive and negative bars
function endLabel(format, vertical) {
  return ({ x, y, width, height, value }) => {
    if (value == null) return null;
    const neg = value < 0;
    if (vertical) {
      const end = neg ? Math.min(x, x + width) : Math.max(x, x + width);
      return (
        <text x={end + (neg ? -6 : 6)} y={y + height / 2} dy="0.35em" textAnchor={neg ? 'end' : 'start'} style={labelStyle}>
          {format(value)}
        </text>
      );
    }
    const end = neg ? Math.max(y, y + height) : Math.min(y, y + height);
    return (
      <text x={x + width / 2} y={end + (neg ? 16 : -7)} textAnchor="middle" style={labelStyle}>
        {format(value)}
      </text>
    );
  };
}

// ---- 4. Profit by sub-category (sorted, diverging) ----
export function SubCategoryChart({ data }) {
  const ax = axis(data.map((d) => d.profit), { padLow: 0.12 });
  return (
    <ResponsiveContainer width="100%" height={Math.max(160, data.length * 28 + 40)}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 56, bottom: 0, left: 4 }} barCategoryGap="22%">
        <XAxis type="number" tick={tick} tickLine={false} axisLine={false} tickFormatter={moneyTick}
          ticks={ax.ticks} domain={ax.domain} />
        <YAxis type="category" dataKey="sub" tick={catTick} tickLine={false} axisLine={false} width={84} interval={0} />
        <Tooltip cursor={{ fill: '#f5f6f8' }} content={<Tip title={(d) => d.sub} rows={(d) => [
          [d.profit < 0 ? 'Loss' : 'Profit', money(d.profit, true), d.profit < 0 ? C.red : C.blue],
          ['Revenue', money(d.revenue, true)],
          ['Margin', pct(d.revenue ? d.profit / d.revenue : 0)],
        ]} />} />
        <ReferenceLine x={0} stroke={C.sub} />
        <Bar dataKey="profit" maxBarSize={18} radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {data.map((d) => <Cell key={d.sub} fill={d.profit < 0 ? C.red : C.blue} />)}
          <LabelList dataKey="profit" content={endLabel((v) => money(v), true)} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
export function GainLossLegend() {
  return (
    <ul className="legend" aria-label="Color legend">
      <li><span className="swatch" style={{ background: C.blue }} />Profit</li>
      <li><span className="swatch" style={{ background: C.red }} />Loss</li>
    </ul>
  );
}

// ---- 5. Profit margin by discount level ----
export function DiscountChart({ data }) {
  const ax = axis(data.map((d) => d.margin), { padLow: 0.1, padHigh: 0.08 });
  return (
    <ResponsiveContainer width="100%" height={404}>
      <BarChart data={data} margin={{ top: 24, right: 16, bottom: 22, left: 4 }} barCategoryGap="30%">
        <CartesianGrid vertical={false} stroke={C.grid} />
        <XAxis dataKey="level" tick={catTick} tickLine={false} axisLine={false}
          label={{ value: 'Discount level', position: 'insideBottom', offset: -14, fill: C.sub, fontSize: 12 }} />
        <YAxis tick={tick} tickLine={false} axisLine={false} tickFormatter={(v) => pct(v, 0)} width={48}
          ticks={ax.ticks} domain={ax.domain} />
        <Tooltip cursor={{ fill: '#f5f6f8' }} content={<Tip title={(d) => `${d.level} discount`} rows={(d) => [
          ['Profit margin', pct(d.margin), d.margin < 0 ? C.red : C.blue],
          ['Profit', money(d.profit, true)],
          ['Revenue', money(d.revenue, true)],
          ['Orders', int(d.orders)],
        ]} />} />
        <ReferenceLine y={0} stroke={C.sub} />
        <Bar dataKey="margin" maxBarSize={56} radius={[4, 4, 0, 0]} isAnimationActive={false}>
          {data.map((d) => <Cell key={d.level} fill={d.margin < 0 ? C.red : C.blue} />)}
          <LabelList dataKey="margin" content={endLabel((v) => pct(v), false)} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// ---- 6. Order volume heatmap (weekday x month), 5-step single-hue scale ----
const STEPS = ['#e6f0fc', '#b9d5f6', '#84b5ee', '#4b92e4', '#1b63bd'];
export function Heatmap({ heat }) {
  const [tip, setTip] = useState(null);
  const all = WEEKDAYS.flatMap((w) => heat[w]);
  const min = Math.min(...all), max = Math.max(...all);
  const span = Math.max(1, max - min);
  const edges = [0, 1, 2, 3, 4, 5].map((i) => Math.round(min + (span * i) / 5));
  const step = (v) => Math.max(0, edges.findIndex((e, i) => i > 0 && v <= e) - 1);
  return (
    <div className="heat-wrap">
      <div className="heat" onMouseLeave={() => setTip(null)}>
        <div />
        {MONTHS.map((m) => <div key={m} className="heat-col">{m}</div>)}
        {WEEKDAYS.map((w) => (
          <React.Fragment key={w}>
            <div className="heat-row">{w}</div>
            {heat[w].map((v, m) => {
              const s = step(v);
              return (
                <div key={m} className="heat-cell" style={{ background: STEPS[s], color: s >= 3 ? '#fff' : C.text }}
                  onMouseEnter={(e) => {
                    const cell = e.currentTarget, box = cell.parentElement.getBoundingClientRect(), r = cell.getBoundingClientRect();
                    setTip({ w, m, v, x: r.left - box.left + r.width / 2, y: r.top - box.top });
                  }}>
                  {int(v)}
                </div>
              );
            })}
          </React.Fragment>
        ))}
        {tip && (
          <div className="tip heat-tip" style={{ left: tip.x, top: tip.y }}>
            <div className="tip-title">{tip.w}s in {MONTHS_LONG[tip.m]}</div>
            <div className="tip-row"><span className="tip-name">Orders</span><span className="tip-value">{int(tip.v)}</span></div>
          </div>
        )}
      </div>
      <div className="heat-legend" aria-label="Heatmap legend, lighter is fewer orders, darker is more">
        <span>Fewer orders</span>
        {STEPS.map((c, i) => (
          <span key={c} className="heat-key">
            <span className="heat-swatch" style={{ background: c }} />
            <span>{int(edges[i] + (i ? 1 : 0))}–{int(edges[i + 1])}</span>
          </span>
        ))}
        <span>More orders</span>
      </div>
    </div>
  );
}
