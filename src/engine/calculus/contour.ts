import { assert } from '../core/validation';
import { linspace } from '../core/numeric';

/** f sampled on a regular grid. values[j * nx + i] is f(xs[i], ys[j]). */
export interface Grid {
  xs: number[];
  ys: number[];
  values: number[];
}

export function sampleGrid(
  f: (x: number, y: number) => number,
  xDomain: readonly [number, number],
  yDomain: readonly [number, number],
  nx = 121,
  ny = 121,
): Grid {
  assert(nx >= 2 && ny >= 2, 'A grid needs at least two points in each direction.');
  const xs = linspace(xDomain[0], xDomain[1], nx);
  const ys = linspace(yDomain[0], yDomain[1], ny);
  const values: number[] = [];
  for (const y of ys) for (const x of xs) values.push(f(x, y));
  return { xs, ys, values };
}

/**
 * `count` contour levels taken from the quantiles of the sampled values, packed towards the low end.
 * Each band covers a similar area, so both a steep wall and a flat valley floor stay readable.
 */
export function quantileLevels(values: readonly number[], count = 12, skew = 1.5): number[] {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (sorted.length === 0) return [];
  const levels: number[] = [];
  for (let k = 1; k <= count; k++) {
    const q = (k / (count + 1)) ** skew;
    const v = sorted[Math.round(q * (sorted.length - 1))] ?? 0;
    if (v !== levels.at(-1)) levels.push(v);
  }
  return levels;
}

/**
 * Where v sits among the levels, from 0 (at or below `min`) to 1 (at or above `max`), moving in equal
 * steps from one level to the next.
 */
export function levelPosition(
  v: number,
  levels: readonly number[],
  min: number,
  max: number,
): number {
  if (!Number.isFinite(v)) return 0;
  const stops = [min, ...levels, max];
  if (v <= min) return 0;
  for (let k = 1; k < stops.length; k++) {
    const lo = stops[k - 1] ?? 0;
    const hi = stops[k] ?? 0;
    if (v <= hi) return (k - 1 + (hi > lo ? (v - lo) / (hi - lo) : 1)) / (stops.length - 1);
  }
  return 1;
}

/** A piece of a contour line, in grid index units: [i1, j1, i2, j2]. */
export type Segment = [number, number, number, number];

/** Line segments where the grid crosses `level`, by linear interpolation in each cell. */
export function marchingSquares({ xs, ys, values }: Grid, level: number): Segment[] {
  const nx = xs.length;
  const out: Segment[] = [];
  const cross = (a: number, b: number) => (level - a) / (b - a);
  for (let j = 0; j < ys.length - 1; j++) {
    for (let i = 0; i < nx - 1; i++) {
      // Corners, anticlockwise from bottom left.
      const a = values[j * nx + i] ?? NaN;
      const b = values[j * nx + i + 1] ?? NaN;
      const c = values[(j + 1) * nx + i + 1] ?? NaN;
      const d = values[(j + 1) * nx + i] ?? NaN;
      if (!Number.isFinite(a + b + c + d)) continue;
      const points: [number, number][] = [];
      if (a > level !== b > level) points.push([i + cross(a, b), j]);
      if (b > level !== c > level) points.push([i + 1, j + cross(b, c)]);
      if (d > level !== c > level) points.push([i + cross(d, c), j + 1]);
      if (a > level !== d > level) points.push([i, j + cross(a, d)]);
      const [p, q, r, s] = points;
      if (p && q && r && s) {
        // All four edges cross (a saddle cell). The average decides which corners are joined.
        const centre = (a + b + c + d) / 4;
        if (centre > level === a > level) out.push([...p, ...q], [...r, ...s]);
        else out.push([...p, ...s], [...q, ...r]);
      } else if (p && q) out.push([...p, ...q]);
    }
  }
  return out;
}
