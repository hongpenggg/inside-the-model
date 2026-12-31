/**
 * Why attention weights alone do not explain an output. One query attends to a few tokens. The output
 * is the weighted sum of their value vectors, so what a token contributes depends on its value as well
 * as its weight, and different weights can give the same sum.
 */
import { createRng } from '../core/random';
import { assert, at } from '../core/validation';
import { scaledDotProductAttention } from '../attention';

export interface UntrainedAttention {
  weights: number[][];
}

/** Self-attention with random embeddings and random projections: nothing here has been trained. */
export function untrainedAttention(tokens: number, seed: number, dim = 4): UntrainedAttention {
  assert(tokens >= 2, 'Attention needs at least two tokens here.');
  const rng = createRng(seed);
  const random = (rows: number) =>
    Array.from({ length: rows }, () => Array.from({ length: dim }, () => rng.normal(0, 1)));
  const x = random(tokens);
  const project = (w: number[][]) =>
    x.map((row) => w.map((col) => col.reduce((s, v, i) => s + v * at(row, i), 0)));
  const [q, k, v] = [project(random(dim)), project(random(dim)), project(random(dim))];
  return { weights: scaledDotProductAttention(q, k, v).weights };
}

/** Weighted sum of the value vectors (rows of V). */
export function weightedSum(weights: readonly number[], values: readonly (readonly number[])[]) {
  assert(weights.length === values.length && values.length > 0, 'Need one weight per value.');
  return at(values, 0).map((_, d) => weights.reduce((s, w, j) => s + w * at(at(values, j), d), 0));
}

const det3 = (m: number[][]) => {
  const [a, b, c] = m as [number[], number[], number[]];
  const e = (r: number[], i: number) => at(r, i);
  return (
    e(a, 0) * (e(b, 1) * e(c, 2) - e(b, 2) * e(c, 1)) -
    e(a, 1) * (e(b, 0) * e(c, 2) - e(b, 2) * e(c, 0)) +
    e(a, 2) * (e(b, 0) * e(c, 1) - e(b, 1) * e(c, 0))
  );
};

/**
 * For four tokens with two-number values: a direction n with sum(n) = 0 and sum(n_j v_j) = 0, scaled so
 * its largest entry has size 1 and its first non-zero entry is negative. Adding any multiple of it to the weights leaves the output unchanged. Its
 * entries are the signed 3 by 3 determinants of the matrix whose rows are the two value coordinates
 * and a row of ones.
 */
export function unchangedDirection(values: readonly (readonly number[])[]): number[] {
  assert(
    values.length === 4 && values.every((v) => v.length === 2),
    'This construction uses four tokens with two-number values.',
  );
  const rows = [values.map((v) => at(v, 0)), values.map((v) => at(v, 1)), [1, 1, 1, 1]];
  const n = [0, 1, 2, 3].map(
    (skip) => (skip % 2 === 0 ? 1 : -1) * det3(rows.map((r) => r.filter((_, j) => j !== skip))),
  );
  const peak = Math.max(...n.map(Math.abs));
  assert(peak > 1e-12, 'These value vectors are too alike: pick four that do not lie on one line.');
  const sign = (n.find((v) => Math.abs(v) > 1e-12 * peak) as number) > 0 ? -1 : 1;
  return n.map((v) => (sign * v) / peak);
}

/** The multiples t for which weights + t n stays a probability distribution. */
export function shiftRange(weights: readonly number[], n: readonly number[]): [number, number] {
  let lo = -Infinity;
  let hi = Infinity;
  n.forEach((d, j) => {
    const w = at(weights, j);
    if (d > 1e-12) lo = Math.max(lo, -w / d);
    else if (d < -1e-12) hi = Math.min(hi, -w / d);
  });
  return [lo, hi];
}

export function shiftWeights(weights: readonly number[], n: readonly number[], t: number) {
  // At the ends of the range rounding can leave a sliver on either side of 0.
  return weights.map((w, j) => {
    const moved = w + t * at(n, j);
    return moved < 1e-12 ? 0 : moved;
  });
}

export interface TokenEffect {
  weight: number;
  valueNorm: number;
  /** Length of weight times value: what this token adds to the output. */
  contributionNorm: number;
  /** How far the output moves if the token is deleted and the other weights are renormalised. */
  deletionChange: number;
}

export function tokenEffects(
  weights: readonly number[],
  values: readonly (readonly number[])[],
): TokenEffect[] {
  const output = weightedSum(weights, values);
  return weights.map((weight, i) => {
    const rest = 1 - weight;
    const without =
      rest > 1e-12
        ? weightedSum(
            weights.map((w, j) => (j === i ? 0 : w / rest)),
            values,
          )
        : output.map(() => 0);
    const valueNorm = Math.hypot(...at(values, i));
    return {
      weight,
      valueNorm,
      contributionNorm: weight * valueNorm,
      deletionChange: Math.hypot(...output.map((v, d) => v - at(without, d))),
    };
  });
}
