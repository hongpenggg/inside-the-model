import { assert, at, range } from '../core';
import { colsOf, rowsOf, zeros, type Matrix } from '../linear-algebra';

/**
 * Exact attention computed tile by tile, keeping a running maximum and a running sum for each query
 * (the online softmax), in the loop order of Algorithm 1 of Dao et al. (2022), arXiv 2205.14135.
 * A teaching model: it shows the arithmetic and counts data movement. It is not a GPU kernel.
 */
export interface Traffic {
  /** Bytes copied from the large slow memory to the small fast one. */
  read: number;
  /** Bytes copied back. */
  written: number;
}

export interface TileStep {
  /** Query block and key block numbers, from 0. */
  i: number;
  j: number;
  /** Half-open index ranges [start, end). */
  queries: [number, number];
  keys: [number, number];
  /** True for the first query block of a key block, when K_j and V_j are copied in. */
  loadsKeys: boolean;
  /** This tile's scaled scores, [queries in block, keys in block]. */
  scores: number[][];
  /** Running maximum score per query, all N queries. -Infinity before a query has seen a key. */
  max: number[];
  /** Running sum of exp(score - max) per query. */
  sum: number[];
  /** Attention output over the keys seen so far, [N, d_v]. */
  output: number[][];
  /** Bytes moved by this step alone. */
  moved: Traffic;
}

export interface BlockOptions {
  queryBlock: number;
  keyBlock: number;
  bytesPerNumber?: number;
}

export function blockwiseAttention(
  q: Matrix,
  k: Matrix,
  v: Matrix,
  { queryBlock, keyBlock, bytesPerNumber = 4 }: BlockOptions,
): { output: number[][]; tiles: TileStep[]; traffic: Traffic } {
  const n = rowsOf(q);
  const keys = rowsOf(k);
  const d = colsOf(k);
  const dv = colsOf(v);
  assert(n > 0 && keys > 0, 'Attention needs at least one token.');
  assert(keys === rowsOf(v), `Each key needs one value: ${keys} keys and ${rowsOf(v)} values.`);
  assert(
    Number.isInteger(queryBlock) && queryBlock >= 1 && Number.isInteger(keyBlock) && keyBlock >= 1,
    'Block sizes must be whole numbers of at least 1.',
  );
  const max = new Array<number>(n).fill(-Infinity);
  const sum = new Array<number>(n).fill(0);
  const output = zeros(n, dv);
  const tiles: TileStep[] = [];
  const traffic: Traffic = { read: 0, written: 0 };
  for (let j = 0; j * keyBlock < keys; j++) {
    const [k0, k1] = [j * keyBlock, Math.min(keys, (j + 1) * keyBlock)];
    for (let i = 0; i * queryBlock < n; i++) {
      const [q0, q1] = [i * queryBlock, Math.min(n, (i + 1) * queryBlock)];
      const rows = q1 - q0;
      const loadsKeys = i === 0;
      // In: K_j and V_j once per key block, then Q_i, O_i and the two statistics. Out: O_i and statistics.
      const moved = {
        read: ((loadsKeys ? (k1 - k0) * (d + dv) : 0) + rows * (d + dv + 2)) * bytesPerNumber,
        written: rows * (dv + 2) * bytesPerNumber,
      };
      const scores = range(rows).map((r) =>
        range(k1 - k0).map((c) => {
          let s = 0;
          for (let a = 0; a < d; a++) s += at(at(q, q0 + r), a) * at(at(k, k0 + c), a);
          return s / Math.sqrt(d);
        }),
      );
      scores.forEach((row, r) => {
        const query = q0 + r;
        const oldMax = at(max, query);
        const newMax = Math.max(oldMax, ...row);
        const p = row.map((s) => Math.exp(s - newMax));
        const rescale = Math.exp(oldMax - newMax); // 0 on the first tile, where oldMax is -Infinity
        const oldSum = at(sum, query) * rescale;
        const newSum = oldSum + p.reduce((a, b) => a + b, 0);
        const out = at(output, query);
        for (let c = 0; c < dv; c++) {
          let total = oldSum * at(out, c);
          p.forEach((w, key) => (total += w * at(at(v, k0 + key), c)));
          out[c] = total / newSum;
        }
        max[query] = newMax;
        sum[query] = newSum;
      });
      traffic.read += moved.read;
      traffic.written += moved.written;
      tiles.push({
        i,
        j,
        queries: [q0, q1],
        keys: [k0, k1],
        loadsKeys,
        scores,
        max: [...max],
        sum: [...sum],
        output: output.map((r) => [...r]),
        moved,
      });
    }
  }
  return { output, tiles, traffic };
}

export interface TrafficInput {
  n: number;
  /** Head width, used for both keys and values. */
  d: number;
  queryBlock: number;
  keyBlock: number;
  bytesPerNumber?: number;
}

/**
 * The same traffic as a formula, and that of the unfused dense method (Algorithm 0 of the paper), which
 * writes the N x N scores and weights to slow memory and reads each of them back.
 * The queryBlock does not change the total: it changes how much must fit in fast memory at once.
 */
export function attentionTraffic({ n, d, keyBlock, bytesPerNumber = 4 }: TrafficInput): {
  dense: Traffic;
  blockwise: Traffic;
} {
  const keyBlocks = Math.ceil(n / keyBlock);
  return {
    dense: {
      read: (2 * n * d + n * n + n * n + n * d) * bytesPerNumber,
      written: (n * n + n * n + n * d) * bytesPerNumber,
    },
    blockwise: {
      read: (2 * n * d + keyBlocks * n * (2 * d + 2)) * bytesPerNumber,
      written: keyBlocks * n * (d + 2) * bytesPerNumber,
    },
  };
}

/** Bytes that must sit in fast memory together for one tile: Q_i, K_j, V_j, O_i, statistics, scores. */
export function tileBytes({ n, d, queryBlock, keyBlock, bytesPerNumber = 4 }: TrafficInput) {
  const rows = Math.min(n, queryBlock);
  const cols = Math.min(n, keyBlock);
  return (2 * rows * d + 2 * cols * d + 2 * rows + rows * cols) * bytesPerNumber;
}
