import { assert } from '../core';

/**
 * Sizes and operation counts for Transformer layers, from the stated dimensions alone. They describe
 * how much there is to compute and store, not how long it takes.
 */
const whole = (values: Record<string, number>) => {
  for (const [name, v] of Object.entries(values))
    assert(
      Number.isInteger(v) && v >= 1,
      `${name} must be a whole number of at least 1 (got ${v}).`,
    );
};

export const BYTES_PER_NUMBER = { fp32: 4, fp16: 2, bf16: 2, int8: 1 } as const;
export type Precision = keyof typeof BYTES_PER_NUMBER;

/** One n x n score matrix for every head of every sequence in the batch, in one layer. */
export function scoreEntries({ batch, heads, n }: { batch: number; heads: number; n: number }) {
  whole({ batch, heads, n });
  return batch * heads * n * n;
}

/** Bytes to hold those matrices once. Implementations such as FlashAttention never store them. */
export function scoreMatrixBytes(o: {
  batch: number;
  heads: number;
  n: number;
  bytesPerNumber: number;
}) {
  return scoreEntries(o) * o.bytesPerNumber;
}

/** Keys and values of all n positions in every layer: batch, layers, heads, n, head width, 2, bytes. */
export function kvCacheBytes(o: {
  batch: number;
  layers: number;
  heads: number;
  n: number;
  headWidth: number;
  bytesPerNumber: number;
}) {
  const { batch, layers, heads, n, headWidth, bytesPerNumber } = o;
  whole({ batch, layers, heads, n, headWidth });
  return batch * layers * heads * n * headWidth * 2 * bytesPerNumber;
}

/**
 * Multiply-adds of one dense multi-head self-attention layer on one sequence, without bias terms and
 * without softmax, scaling or masking: Q, K, V and output projections, all n x n scores, and the
 * weighted sums of values.
 */
export function attentionMultiplyAdds(o: {
  n: number;
  dModel: number;
  heads: number;
  headWidth: number;
}) {
  const { n, dModel, heads, headWidth } = o;
  whole({ n, dModel, heads, headWidth });
  const inner = heads * headWidth;
  const projections = 4 * n * dModel * inner;
  const scores = n * n * inner;
  const weightedValues = n * n * inner;
  return { projections, scores, weightedValues, total: projections + scores + weightedValues };
}

/** Multiply-adds of a two-matrix feed-forward block (d_model to d_ff and back), without bias terms. */
export function ffnMultiplyAdds(o: { n: number; dModel: number; dFF: number }) {
  whole(o);
  return 2 * o.n * o.dModel * o.dFF;
}
