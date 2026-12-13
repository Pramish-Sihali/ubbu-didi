// Money as $K / $M, rounded. `digits` controls precision for tooltips vs axes.
export function money(v, precise = false) {
  const a = Math.abs(v);
  const sign = v < 0 ? '-' : '';
  if (a >= 1e6) return `${sign}$${(a / 1e6).toFixed(2)}M`;
  if (a >= 1e3) return `${sign}$${(a / 1e3).toFixed(precise || a < 1e4 ? 1 : 0)}K`;
  return `${sign}$${a.toFixed(precise ? 2 : 0)}`;
}
// Axis ticks: compact, no trailing zeros
export function moneyTick(v) {
  const a = Math.abs(v);
  const sign = v < 0 ? '-' : '';
  if (a >= 1e6) return `${sign}$${+(a / 1e6).toFixed(1)}M`;
  if (a >= 1e3) return `${sign}$${+(a / 1e3).toFixed(0)}K`;
  return `${sign}$${a}`;
}
export const pct = (v, d = 1) => `${(v * 100).toFixed(d)}%`;
export const signedPct = (v, d = 1) => `${v >= 0 ? '+' : ''}${(v * 100).toFixed(d)}%`;
export const int = (v) => Math.round(v).toLocaleString('en-US');
