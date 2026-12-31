/** Relations between units across a set of examples. */
import { mean } from '../core/numeric';
import { assert, at } from '../core/validation';

/** Values whose spread is below this are treated as constant. */
const FLAT = 1e-12;

/**
 * Pearson correlation. It divides by both standard deviations, so it is undefined (null) when either
 * list is constant, for example for a ReLU unit that never fires.
 */
export function pearson(a: readonly number[], b: readonly number[]): number | null {
  assert(a.length === b.length && a.length > 1, 'Correlation needs two lists of the same length.');
  const ma = mean(a);
  const mb = mean(b);
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    const da = at(a, i) - ma;
    const db = at(b, i) - mb;
    ab += da * db;
    aa += da * da;
    bb += db * db;
  }
  if (Math.sqrt(aa / a.length) < FLAT || Math.sqrt(bb / a.length) < FLAT) return null;
  return Math.max(-1, Math.min(1, ab / Math.sqrt(aa * bb)));
}

/** columns[u] holds one unit's values. Entry [u][v] is their correlation, or NaN when undefined. */
export function correlationMatrix(columns: readonly (readonly number[])[]): number[][] {
  return columns.map((a) => columns.map((b) => pearson(a, b) ?? NaN));
}

/**
 * How often two units are active together (value above the threshold): the share of all examples, and
 * the share among examples where at least one is active (null if neither ever is).
 */
export function coActivation(a: readonly number[], b: readonly number[], threshold = 0) {
  assert(a.length === b.length && a.length > 0, 'Need two lists of the same length.');
  let both = 0;
  let either = 0;
  a.forEach((v, i) => {
    const x = v > threshold;
    const y = at(b, i) > threshold;
    if (x && y) both++;
    if (x || y) either++;
  });
  return { both: both / a.length, overlap: either === 0 ? null : both / either };
}

export interface Histogram {
  edges: number[];
  /** counts[class][bin]. */
  counts: number[][];
}

/** Values binned separately for class 0 and class 1, over one shared range. */
export function classHistogram(
  values: readonly number[],
  labels: readonly number[],
  bins = 16,
): Histogram {
  assert(values.length === labels.length && values.length > 0, 'Need one label per value.');
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (hi - lo < FLAT) {
    lo -= 0.5;
    hi += 0.5;
  }
  const edges = Array.from({ length: bins + 1 }, (_, i) => lo + ((hi - lo) * i) / bins);
  const counts = [new Array<number>(bins).fill(0), new Array<number>(bins).fill(0)];
  values.forEach((v, i) => {
    const bin = Math.min(bins - 1, Math.floor(((v - lo) / (hi - lo)) * bins));
    const row = at(counts, at(labels, i));
    row[bin] = at(row, bin) + 1;
  });
  return { edges, counts };
}
