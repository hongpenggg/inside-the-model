import { assert, at, range, softmax } from '../core';
import { colsOf, rowsOf, type Matrix } from '../linear-algebra';
import { headSplitError, type AttentionParams } from './multi-head';

/**
 * Decoding one position at a time through one multi-head self-attention layer, with and without a
 * key-value cache. Row-vector convention: q = x W_Q. The loops count their own multiply-adds.
 */
export interface OpCount {
  /** Rows put through W_Q, W_K or W_V. */
  projectedVectors: number;
  /** Multiply-adds spent on those projections. */
  projection: number;
  /** Query-key dot products and the weighted sum of values. */
  attention: number;
  /** The output projection W_O of the new row. */
  output: number;
  total: number;
}

export interface DecodeStep {
  /** Number of positions available, the new one included. */
  tokens: number;
  q: number[];
  /** [tokens, d_model]: rows 0..tokens-2 are reused when a cache is kept. */
  keys: number[][];
  values: number[][];
  /** [heads, tokens]: the new query's attention row in each head. */
  weights: number[][];
  /** The new position's output row, [d_model]. */
  output: number[];
  count: OpCount;
}

/** Exact counts for the step that adds position number `tokens`. Softmax and scaling are not counted. */
export function decodeStepCount(tokens: number, dModel: number, cached: boolean): OpCount {
  const projectedVectors = cached ? 3 : 2 * tokens + 1;
  const projection = projectedVectors * dModel * dModel;
  const attention = 2 * tokens * dModel;
  const output = dModel * dModel;
  return {
    projectedVectors,
    projection,
    attention,
    output,
    total: projection + attention + output,
  };
}

function decode(x: Matrix, params: AttentionParams, heads: number, cached: boolean): DecodeStep[] {
  const d = rowsOf(params.wq);
  const error = headSplitError(d, heads);
  assert(error === null, error ?? '');
  assert(rowsOf(x) > 0 && colsOf(x) === d, `Each token needs ${d} numbers.`);
  const dk = d / heads;
  let count: OpCount;
  /** row W, counting one multiply-add per term. */
  const project = (row: readonly number[], w: Matrix, bucket: 'projection' | 'output') =>
    range(d).map((j) => {
      let total = 0;
      for (let i = 0; i < d; i++) {
        total += at(row, i) * at(at(w, i), j);
        count[bucket]++;
      }
      return total;
    });
  const projected = (row: readonly number[], w: Matrix) => {
    count.projectedVectors++;
    return project(row, w, 'projection');
  };

  let keys: number[][] = [];
  let values: number[][] = [];
  return range(rowsOf(x)).map((t) => {
    count = { projectedVectors: 0, projection: 0, attention: 0, output: 0, total: 0 };
    const n = t + 1;
    if (cached) {
      keys = [...keys, projected(at(x, t), params.wk)];
      values = [...values, projected(at(x, t), params.wv)];
    } else {
      keys = range(n).map((i) => projected(at(x, i), params.wk));
      values = range(n).map((i) => projected(at(x, i), params.wv));
    }
    const q = projected(at(x, t), params.wq);
    const weights: number[][] = [];
    const concat: number[] = [];
    for (let h = 0; h < heads; h++) {
      const scores = keys.map((k) => {
        let s = 0;
        for (let c = h * dk; c < (h + 1) * dk; c++) {
          s += at(q, c) * at(k, c);
          count.attention++;
        }
        return s / Math.sqrt(dk);
      });
      const w = softmax(scores);
      weights.push(w);
      for (let c = h * dk; c < (h + 1) * dk; c++) {
        let total = 0;
        for (let i = 0; i < n; i++) {
          total += at(w, i) * at(at(values, i), c);
          count.attention++;
        }
        concat.push(total);
      }
    }
    const output = project(concat, params.wo, 'output');
    count.total = count.projection + count.attention + count.output;
    return { tokens: n, q, keys, values, weights, output, count };
  });
}

/** Keeps every earlier key and value, and computes only the new ones. */
export const decodeWithCache = (x: Matrix, params: AttentionParams, heads: number) =>
  decode(x, params, heads, true);

/**
 * Keeps nothing: every key and value is computed again at every step. Only the new position's query and
 * output are computed, which is the least a one-layer model needs.
 */
export const decodeWithoutCache = (x: Matrix, params: AttentionParams, heads: number) =>
  decode(x, params, heads, false);
