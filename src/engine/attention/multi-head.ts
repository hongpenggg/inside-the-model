import { assert, range } from '../core';
import { matmul, rowsOf, type Matrix } from '../linear-algebra';
import { createRng } from '../core/random';
import { scaledDotProductAttention, type AttentionTrace } from './scaled-dot-product';

/**
 * Multi-head attention for one sequence, in the equal-width setup: d_k = d_v = d_model / heads.
 *
 * Row-vector convention throughout: a token is a row, so projections multiply on the right.
 *   Q = X W_Q,  K = S W_K,  V = S W_V   (S is X for self-attention, the encoder output for cross-attention)
 * Head h uses columns [h d_k, (h + 1) d_k) of Q, K and V, which is the same as giving each head its own
 * d_model x d_k projections. Projections have no bias, as in Vaswani et al. (2017), arXiv 1706.03762.
 */
export interface AttentionParams {
  /** All [d_model, d_model]. */
  wq: number[][];
  wk: number[][];
  wv: number[][];
  wo: number[][];
}

export interface MultiHeadTrace {
  /** [queries, d_model] and [keys, d_model], before splitting into heads. */
  q: number[][];
  k: number[][];
  v: number[][];
  heads: (AttentionTrace & { q: number[][]; k: number[][]; v: number[][] })[];
  /** Head outputs side by side, [queries, d_model]. */
  concat: number[][];
  /** concat W_O, [queries, d_model]. */
  output: number[][];
  headWidth: number;
}

/** The reason a model width and head count cannot be combined, or null when they can. */
export function headSplitError(dModel: number, heads: number): string | null {
  if (!Number.isInteger(heads) || heads < 1) return 'There must be at least one head.';
  if (dModel % heads !== 0)
    return `A width of ${dModel} cannot be split evenly between ${heads} heads: ${dModel} / ${heads} is not a whole number.`;
  return null;
}

export const splitHeads = (m: Matrix, heads: number): number[][][] => {
  const width = (m[0]?.length ?? 0) / heads;
  return range(heads).map((h) => m.map((row) => row.slice(h * width, (h + 1) * width)));
};

export const concatHeads = (parts: readonly Matrix[]): number[][] =>
  range(rowsOf(parts[0] ?? [])).map((i) => parts.flatMap((p) => p[i] ?? []));

export function multiHeadAttention(
  x: Matrix,
  params: AttentionParams,
  heads: number,
  options: { mask?: Matrix; source?: Matrix } = {},
): MultiHeadTrace {
  const error = headSplitError(rowsOf(params.wq), heads);
  assert(error === null, error ?? '');
  const source = options.source ?? x;
  const q = matmul(x, params.wq);
  const k = matmul(source, params.wk);
  const v = matmul(source, params.wv);
  const [qs, ks, vs] = [splitHeads(q, heads), splitHeads(k, heads), splitHeads(v, heads)];
  const traces = range(heads).map((h) => {
    const part = { q: qs[h] ?? [], k: ks[h] ?? [], v: vs[h] ?? [] };
    return { ...part, ...scaledDotProductAttention(part.q, part.k, part.v, options) };
  });
  const concat = concatHeads(traces.map((t) => t.output));
  return {
    q,
    k,
    v,
    heads: traces,
    concat,
    output: matmul(concat, params.wo),
    headWidth: rowsOf(params.wq) / heads,
  };
}

/** Random projections with standard deviation 1 / sqrt(d_model). Untrained: they mean nothing. */
export function initAttention(dModel: number, seed: number): AttentionParams {
  const rng = createRng(seed);
  const w = () =>
    range(dModel).map(() => range(dModel).map(() => rng.normal(0, 1 / Math.sqrt(dModel))));
  return { wq: w(), wk: w(), wv: w(), wo: w() };
}
