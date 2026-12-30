import { assert, softmax } from '../core';
import {
  addMatrices,
  colsOf,
  mapMatrix,
  matmul,
  rowsOf,
  transpose,
  type Matrix,
} from '../linear-algebra';

export interface AttentionTrace {
  /** Q K^T, shape [queries, keys]. */
  scores: number[][];
  /** scores / sqrt(d_k). */
  scaled: number[][];
  /** scaled + mask. Equal to scaled when there is no mask. */
  masked: number[][];
  /** Row-wise softmax of masked. Every row sums to 1. */
  weights: number[][];
  /** weights V, shape [queries, d_v]. */
  output: number[][];
  dk: number;
}

/**
 * Scaled dot-product attention for one sequence and one head, keeping each intermediate.
 * The mask is additive: 0 keeps a position and -Infinity removes it.
 * Temperature is an exploration control that is not in the original formula; 1 leaves it unchanged.
 */
export function scaledDotProductAttention(
  q: Matrix,
  k: Matrix,
  v: Matrix,
  options: { mask?: Matrix; temperature?: number } = {},
): AttentionTrace {
  assert(rowsOf(q) > 0 && rowsOf(k) > 0, 'Attention needs at least one token.');
  assert(
    rowsOf(k) === rowsOf(v),
    `Each key needs one value, but there are ${rowsOf(k)} keys and ${rowsOf(v)} values.`,
  );
  const dk = colsOf(k);
  const scores = matmul(q, transpose(k));
  const scaled = mapMatrix(scores, (s) => s / Math.sqrt(dk));
  const masked = options.mask ? addMatrices(scaled, options.mask) : scaled;
  const weights = masked.map((row) => softmax(row, options.temperature ?? 1));
  return { scores, scaled, masked, weights, output: matmul(weights, v), dk };
}
