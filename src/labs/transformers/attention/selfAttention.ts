import {
  causalMask,
  combineMasks,
  paddingMask,
  scaledDotProductAttention,
} from '@/engine/attention';
import { addMatrices, matmul, type Matrix } from '@/engine/linear-algebra';

export type MaskKind = 'none' | 'causal' | 'padding' | 'both';

export function buildMask(kind: MaskKind, isPadding: readonly boolean[]): number[][] {
  const n = isPadding.length;
  const zero = isPadding.map(() => isPadding.map(() => 0));
  const causal = kind === 'causal' || kind === 'both' ? causalMask(n) : zero;
  return kind === 'padding' || kind === 'both'
    ? combineMasks(causal, paddingMask(isPadding))
    : causal;
}

/**
 * Single-head self-attention through the engine, keeping every intermediate.
 *
 * A query whose keys are all masked has no defined softmax (0 divided by 0), and the engine refuses to
 * compute it. This lab keeps such a row empty instead: every weight 0 and a zero output, flagged in
 * `dead` so the screen can say why.
 */
export function selfAttention(x: Matrix, w: { wq: Matrix; wk: Matrix; wv: Matrix }, mask: Matrix) {
  const q = matmul(x, w.wq);
  const k = matmul(x, w.wk);
  const v = matmul(x, w.wv);
  const dead = mask.map((row) => row.every((m) => m === -Infinity));
  const safe = mask.map((row, i) => (dead[i] ? row.map(() => 0) : [...row]));
  const trace = scaledDotProductAttention(q, k, v, { mask: safe });
  const empty = (m: number[][]) => m.map((row, i) => (dead[i] ? row.map(() => 0) : row));
  return {
    ...trace,
    q,
    k,
    v,
    mask,
    dead,
    masked: addMatrices(trace.scaled, mask),
    weights: empty(trace.weights),
    output: empty(trace.output),
  };
}
