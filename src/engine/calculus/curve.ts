import { linspace } from '../core/numeric';

/** True when the change between a and b does not shrink as the interval does: a jump or a pole. */
function breaksBetween(f: (x: number) => number, a: number, b: number, threshold: number): boolean {
  let [x0, x1] = [a, b];
  let [y0, y1] = [f(x0), f(x1)];
  for (let i = 0; i < 24; i++) {
    const mid = (x0 + x1) / 2;
    const ym = f(mid);
    if (!Number.isFinite(ym)) return true;
    // Follow the half that holds most of the change.
    if (Math.abs(ym - y0) > Math.abs(y1 - ym)) [x1, y1] = [mid, ym];
    else [x0, y0] = [mid, ym];
    if (Math.abs(y1 - y0) < threshold) return false;
  }
  return true;
}

/**
 * Points along y = f(x) for drawing. A point with y = NaN marks a break, so a line is never drawn
 * across a pole such as 1/x at 0. `span` is the height of the visible window.
 */
export function sampleCurve(
  f: (x: number) => number,
  [lo, hi]: readonly [number, number],
  span: number,
  n = 401,
): [number, number][] {
  const out: [number, number][] = [];
  let previous: [number, number] | undefined;
  for (const x of linspace(lo, hi, n)) {
    const value = f(x);
    const y = Number.isFinite(value) ? value : NaN;
    if (
      previous &&
      Math.abs(y - previous[1]) > span / 4 &&
      breaksBetween(f, previous[0], x, span / 8)
    )
      out.push([(previous[0] + x) / 2, NaN]);
    out.push([x, y]);
    previous = [x, y];
  }
  return out;
}

/**
 * A plotting window for values of unknown size: the finite values with the most extreme 4% at each end
 * ignored, padded, always including 0, and no wider than `limit` either side of 0.
 */
export function valueWindow(values: readonly number[], limit = 50): [number, number] {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  const pick = (q: number) => sorted[Math.round(q * (sorted.length - 1))] ?? 0;
  const lo = Math.max(-limit, Math.min(0, pick(0.04)));
  const hi = Math.min(limit, Math.max(0, pick(0.96)));
  const pad = Math.max(0.5, (hi - lo) * 0.1);
  return [lo - pad, hi + pad];
}
