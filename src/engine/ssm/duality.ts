/**
 * State space duality in the simplified case of Dao and Gu (2024), sections 3.1 and 5.1: at every
 * position the transition is one scalar a_t times the identity.
 *
 *   recurrence:  h_t = a_t h_{t−1} + B_t x_t,   y_t = C_tᵀ h_t,   h_0 = 0
 *   matrix:      y = M x,   M = L ∘ (C Bᵀ),   L_ij = a_{j+1} ⋯ a_i for i ≥ j, and 0 for i < j
 *
 * One head, one input channel, no direct term, no gate, no normalization. The paper indexes positions
 * from 0 with h_{−1} = 0; the formulas are the same.
 */
import { assert, at, range, softmax } from '../core';
import { assertRectangular, matmul, matvec, transpose, type Matrix } from '../linear-algebra';

export interface DualityInput {
  /** Decay per position, [T]. */
  a: readonly number[];
  /** Input map per position, [T, N]. */
  B: Matrix;
  /** Readout per position, [T, N]. */
  C: Matrix;
  /** One input channel, [T]. */
  x: readonly number[];
}

export function assertDuality({ a, B, C, x }: DualityInput): { T: number; N: number } {
  const T = x.length;
  assert(T > 0, 'The sequence needs at least one position.');
  assert(a.length === T, `a needs one value per position (${T}, got ${a.length}).`);
  assertRectangular(B, 'B');
  assertRectangular(C, 'C');
  const N = B[0]?.length ?? 0;
  assert(B.length === T && C.length === T, `B and C need one row per position (${T}).`);
  assert(C[0]?.length === N, 'B and C need the same number of columns, the state size N.');
  assert([...a, ...x].every(Number.isFinite), 'a and x must contain only finite numbers.');
  return { T, N };
}

export interface DualityStep {
  index: number;
  a: number;
  before: number[];
  /** a_t h_{t−1}. */
  kept: number[];
  /** B_t x_t. */
  written: number[];
  after: number[];
  /** C_tᵀ h_t. */
  y: number;
}

/** The linear form: one pass along the sequence, carrying N numbers. */
export function ssdRecurrence(input: DualityInput): { steps: DualityStep[]; y: number[] } {
  const { N } = assertDuality(input);
  const { a, B, C, x } = input;
  let h = new Array<number>(N).fill(0);
  const steps = x.map((xt, t) => {
    const before = h;
    const kept = before.map((v) => at(a, t) * v);
    const written = at(B, t).map((b) => b * xt);
    h = kept.map((v, n) => v + at(written, n));
    const y = h.reduce((s, v, n) => s + v * at(at(C, t), n), 0);
    return { index: t, a: at(a, t), before, kept, written, after: h, y };
  });
  return { steps, y: steps.map((s) => s.y) };
}

/** L_ij = product of a_k for k = j+1 … i when i ≥ j (1 on the diagonal), 0 above it. */
export function decayMatrix(a: readonly number[]): number[][] {
  return a.map((_, i) => {
    const row = new Array<number>(a.length).fill(0);
    let product = 1;
    for (let j = i; j >= 0; j--) {
      row[j] = product;
      product *= at(a, j);
    }
    return row;
  });
}

/** The quadratic form: build the whole T×T matrix, then one matrix–vector product. */
export function ssdMatrix(input: DualityInput) {
  assertDuality(input);
  const L = decayMatrix(input.a);
  const scores = matmul(input.C, transpose(input.B));
  const M = L.map((row, i) => row.map((l, j) => (l === 0 ? 0 : l * at(at(scores, i), j))));
  return { L, scores, M, y: matvec(M, input.x) };
}

export interface EntryBreakdown {
  i: number;
  j: number;
  /** False above the diagonal, where a later input cannot reach an earlier output. */
  causal: boolean;
  /** a_{j+1}, …, a_i. */
  factors: number[];
  decay: number;
  /** C_i[n] B_j[n] for every state component n. */
  terms: number[];
  dot: number;
  value: number;
  /** M_ij x_j: what input j adds to output i. */
  contribution: number;
}

export function entryBreakdown(input: DualityInput, i: number, j: number): EntryBreakdown {
  const { T } = assertDuality(input);
  assert(i >= 0 && i < T && j >= 0 && j < T, `Positions run from 1 to ${T}.`);
  const causal = i >= j;
  const factors = causal ? range(i - j).map((k) => at(input.a, j + 1 + k)) : [];
  const decay = causal ? factors.reduce((p, v) => p * v, 1) : 0;
  const terms = at(input.C, i).map((c, n) => c * at(at(input.B, j), n));
  const dot = terms.reduce((s, v) => s + v, 0);
  const value = decay * dot;
  return { i, j, causal, factors, decay, terms, dot, value, contribution: value * at(input.x, j) };
}

/**
 * Causal softmax attention with C as queries, B as keys and x as one-dimensional values, for comparison
 * with M. Each row of the weights is positive on positions j ≤ i and sums to 1.
 */
export function causalSoftmaxAttention({ B, C, x }: DualityInput) {
  const scale = Math.sqrt(B[0]?.length ?? 1);
  const scores = matmul(C, transpose(B));
  const weights = scores.map((row, i) =>
    softmax(row.map((s, j) => (j <= i ? s / scale : -Infinity))),
  );
  return { weights, y: matvec(weights, x) };
}
