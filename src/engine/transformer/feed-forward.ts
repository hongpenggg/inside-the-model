import { getActivation } from '../activations';
import { assert, createRng, range, type Rng } from '../core';
import { colsOf, matmul, rowsOf, type Matrix } from '../linear-algebra';

export type FfnKind = 'relu' | 'gelu' | 'swiglu';

/**
 * Position-wise feed-forward network, row-vector convention (a token is a row).
 * relu / gelu: act(x W1 + b1) W2 + b2.
 * swiglu (Shazeer 2020, arXiv 2002.05202): (Swish(x W) * (x V)) W2, no biases.
 */
export type FfnParams =
  | { kind: 'relu' | 'gelu'; w1: number[][]; b1: number[]; w2: number[][]; b2: number[] }
  | { kind: 'swiglu'; w: number[][]; v: number[][]; w2: number[][] };

export interface FfnTrace {
  kind: FfnKind;
  /** x W1 + b1, or x W for SwiGLU. [positions, d_ff]. */
  projected: number[][];
  /** ReLU, GELU or Swish of `projected`. [positions, d_ff]. */
  activated: number[][];
  /** x V, the values that the SwiGLU gate multiplies. Null for the two-matrix networks. */
  gateValues: number[][] | null;
  /** What the second matrix receives: `activated`, times `gateValues` for SwiGLU. */
  hidden: number[][];
  /** [positions, d_model]. */
  output: number[][];
}

const addBias = (m: Matrix, b: readonly number[]) =>
  m.map((row) => row.map((v, j) => v + (b[j] ?? 0)));

export function feedForward(x: Matrix, params: FfnParams): FfnTrace {
  const first = params.kind === 'swiglu' ? params.w : params.w1;
  assert(
    colsOf(x) === rowsOf(first),
    `The network expects ${rowsOf(first)} features per position but got ${colsOf(x)}.`,
  );
  const activation = getActivation(
    params.kind === 'swiglu' ? 'silu' : params.kind === 'gelu' ? 'gelu' : 'relu',
  );
  const projected =
    params.kind === 'swiglu' ? matmul(x, params.w) : addBias(matmul(x, params.w1), params.b1);
  const activated = projected.map((row) => row.map(activation.f));
  const gateValues = params.kind === 'swiglu' ? matmul(x, params.v) : null;
  const hidden = gateValues
    ? activated.map((row, i) => row.map((a, j) => a * (gateValues[i]?.[j] ?? 0)))
    : activated;
  const output =
    params.kind === 'swiglu'
      ? matmul(hidden, params.w2)
      : addBias(matmul(hidden, params.w2), params.b2);
  return { kind: params.kind, projected, activated, gateValues, hidden, output };
}

/** Weights in the feed-forward network. Two-matrix networks have biases; SwiGLU has none. */
export function ffnParameterCount(dModel: number, dff: number, kind: FfnKind): number {
  return kind === 'swiglu' ? 3 * dModel * dff : 2 * dModel * dff + dff + dModel;
}

/**
 * Hidden width that keeps a SwiGLU network at about the size of a two-matrix network with width dff:
 * two thirds of it (Shazeer 2020, section 2). Three matrices of 2/3 the width hold 2 d dff weights.
 */
export const swigluWidth = (dff: number) => Math.max(1, Math.round((2 * dff) / 3));

const matrix = (rng: Rng, rows: number, cols: number) =>
  range(rows).map(() => range(cols).map(() => rng.normal(0, 1 / Math.sqrt(rows))));

/** Random weights with standard deviation 1 / sqrt(input width), zero biases. Untrained. */
export function initFeedForward(
  dModel: number,
  dff: number,
  kind: FfnKind,
  seed: number,
): FfnParams {
  assert(
    Number.isInteger(dModel) && dModel > 0 && Number.isInteger(dff) && dff > 0,
    'Widths must be positive whole numbers.',
  );
  const rng = createRng(seed);
  if (kind === 'swiglu')
    return {
      kind,
      w: matrix(rng, dModel, dff),
      v: matrix(rng, dModel, dff),
      w2: matrix(rng, dff, dModel),
    };
  return {
    kind,
    w1: matrix(rng, dModel, dff),
    b1: range(dff).map(() => 0),
    w2: matrix(rng, dff, dModel),
    b2: range(dModel).map(() => 0),
  };
}
