/**
 * Positional information: sinusoidal and learned encodings, rotary position embedding (RoPE), and a
 * check of what attention does when it has no positions at all. Row-vector convention: a token is a row.
 */
import { assert, at, range } from '../core';
import { addMatrices, colsOf, rowsOf, type Matrix } from '../linear-algebra';
import { initAttention, multiHeadAttention, type AttentionParams } from './multi-head';

/** The base of the frequencies in Vaswani et al. (2017) and Su et al. (2021). */
export const POSITION_BASE = 10000;

const assertEven = (d: number) =>
  assert(
    Number.isInteger(d) && d >= 2 && d % 2 === 0,
    `Positions use sine and cosine pairs, so the width must be an even number (got ${d}).`,
  );

/** Angle per position of pair i (from 0) in the sinusoidal encoding: 1 / base^(2i / d_model). */
export const sinusoidFrequency = (pair: number, dModel: number, base = POSITION_BASE) =>
  base ** (-(2 * pair) / dModel);

/**
 * One component of the sinusoidal encoding: sin on even dimensions 2i and cos on odd ones 2i + 1.
 * `position` may be fractional, which is only useful for drawing the curve.
 */
export function sinusoidalValue(position: number, dim: number, dModel: number): number {
  const angle = position * sinusoidFrequency(Math.floor(dim / 2), dModel);
  return dim % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
}

/** PE for positions 0..length-1, shape [length, d_model]. arXiv 1706.03762, section 3.5. */
export function sinusoidalEncoding(length: number, dModel: number): number[][] {
  assertEven(dModel);
  assert(Number.isInteger(length) && length >= 1, 'There must be at least one position.');
  return range(length).map((p) => range(dModel).map((d) => sinusoidalValue(p, d, dModel)));
}

/** Why a sequence does not fit a learned position table, or null when it does. */
export function learnedPositionError(length: number, maxLength: number): string | null {
  if (length <= maxLength) return null;
  return `The table has ${maxLength} rows, for positions 0 to ${maxLength - 1}. A sequence of ${length} tokens needs position ${length - 1}, which has no learned vector.`;
}

/** X plus the first rows of a learned table of shape [max length, d_model]. */
export function addLearnedPositions(x: Matrix, table: Matrix): number[][] {
  const error = learnedPositionError(rowsOf(x), rowsOf(table));
  assert(error === null, error ?? '');
  assert(colsOf(x) === colsOf(table), 'Each position vector must be as wide as a token embedding.');
  return addMatrices(
    x,
    table.slice(0, rowsOf(x)).map((r) => [...r]),
  );
}

/** theta_i = base^(-2(i - 1) / d) for i = 1..d/2. arXiv 2104.09864, equation 15. */
export function ropeThetas(d: number, base = POSITION_BASE): number[] {
  assertEven(d);
  return range(d / 2).map((i) => base ** (-(2 * i) / d));
}

/** Rotates [a, b] counterclockwise by `angle` radians. */
export function rotatePair([a, b]: readonly [number, number], angle: number): [number, number] {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [a * c - b * s, a * s + b * c];
}

/**
 * RoPE on a [positions, d] matrix of queries or keys: in row m, the pair (2i, 2i+1) is rotated by
 * m times theta_i. `positions` defaults to 0, 1, 2, ...
 */
export function applyRope(x: Matrix, positions?: readonly number[]): number[][] {
  const thetas = ropeThetas(colsOf(x));
  return x.map((row, m) => {
    const position = positions ? at(positions, m) : m;
    return thetas.flatMap((theta, i) =>
      rotatePair([at(row, 2 * i), at(row, 2 * i + 1)], position * theta),
    );
  });
}

export interface RopePairTrace {
  /** q rotated by m theta and k rotated by n theta. */
  q: [number, number];
  k: [number, number];
  angleQ: number;
  angleK: number;
  dot: number;
}

/** One two-dimensional pair of RoPE for a query at position m and a key at position n. */
export function ropePair(
  q: readonly [number, number],
  k: readonly [number, number],
  m: number,
  n: number,
  theta: number,
): RopePairTrace {
  const angleQ = m * theta;
  const angleK = n * theta;
  const rq = rotatePair(q, angleQ);
  const rk = rotatePair(k, angleK);
  return { q: rq, k: rk, angleQ, angleK, dot: rq[0] * rk[0] + rq[1] * rk[1] };
}

export interface PermutationTrace {
  /** Self-attention output in the original order, [n, d_model]. */
  original: number[][];
  /** Output for the shuffled sequence, in shuffled order. */
  shuffled: number[][];
  /** Each original token's row of `shuffled`, put back in the original order. */
  restored: number[][];
  /** Largest absolute difference between `original` and `restored`. */
  maxDifference: number;
}

/**
 * Runs unmasked self-attention on x and on x with its rows reordered (`order[i]` is the token that
 * moves to position i). With `positions`, an encoding is added after shuffling, because it belongs to
 * the position and not to the token.
 */
export function permutationTrace(
  x: Matrix,
  order: readonly number[],
  options: { positions?: Matrix; params?: AttentionParams } = {},
): PermutationTrace {
  const n = rowsOf(x);
  assert(
    order.length === n && range(n).every((i) => order.includes(i)),
    'The new order must list every token exactly once.',
  );
  const params = options.params ?? initAttention(colsOf(x), 1);
  const run = (rows: Matrix) =>
    multiHeadAttention(options.positions ? addMatrices(rows, options.positions) : rows, params, 1)
      .output;
  const original = run(x);
  const shuffled = run(order.map((i) => [...at(x, i)]));
  const restored = range(n).map((i) => at(shuffled, order.indexOf(i)));
  const maxDifference = Math.max(
    ...original.flatMap((row, i) => row.map((v, j) => Math.abs(v - at(at(restored, i), j)))),
  );
  return { original, shuffled, restored, maxDifference };
}
