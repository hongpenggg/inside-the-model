/**
 * The small worked example of the selective-scan lab: a few tokens with one or two inner channels, and
 * projections that produce Δ, B and C from them in the shape the Mamba block uses
 * (Δ = softplus(dt_proj(x_proj(u))), B and C linear in u).
 *
 * Unlike the reference x_proj, B and C here also have a bias, so that they can be made constant.
 */
import { assert, at, createRng, range, softplus } from '../core';
import { dot, type Matrix } from '../linear-algebra';
import { s4dRealA } from './mamba-block';
import {
  selectiveScan,
  timeInvariantSsm,
  type BRule,
  type ConvolutionalSsm,
  type ScanTrace,
} from './selective-scan';

export interface ScanProjections {
  /** Rank-1 projection to the step-size feature, [D_inner]. */
  deltaWeight: number[];
  /** Broadcast of that feature to the channels, [D_inner]. */
  deltaScale: number[];
  /** [D_inner]. */
  deltaBias: number[];
  /** [N, D_inner]. */
  bWeight: Matrix;
  bBias: number[];
  cWeight: Matrix;
  cBias: number[];
}

export interface SelectiveParameters {
  /** The rank-1 feature wᵀu, [L]. */
  feature: number[];
  delta: Matrix;
  B: Matrix;
  C: Matrix;
}

export function selectiveParameters(u: Matrix, p: ScanProjections): SelectiveParameters {
  const feature = u.map((row) => dot(p.deltaWeight, row));
  const delta = feature.map((f) =>
    p.deltaBias.map((b, d) => softplus(at(p.deltaScale, d) * f + b)),
  );
  const affine = (w: Matrix, bias: number[]) =>
    u.map((row) => w.map((weights, n) => dot(weights, row) + at(bias, n)));
  return { feature, delta, B: affine(p.bWeight, p.bBias), C: affine(p.cWeight, p.cBias) };
}

export interface ScanDemoConfig {
  /** First inner channel, one number per token. */
  values: number[];
  /** Number of inner channels, 1 or 2. */
  width: number;
  /** State size N. */
  stateSize: number;
  deltaWeight: number;
  deltaBias: number;
  /** Whether B and C read the input or are constant. */
  inputBC: boolean;
  bRule: BRule;
  seed: number;
  /** Step sizes typed by hand. When given they replace the projection. One per token. */
  deltaOverride?: number[] | null;
}

export interface ScanDemo {
  /** [L, D_inner]. */
  u: Matrix;
  /** [D_inner, N], S4D-real. */
  A: Matrix;
  D: number[];
  projections: ScanProjections;
  /** What the projections give, before any override. */
  projected: SelectiveParameters;
  delta: Matrix;
  trace: ScanTrace;
  /**
   * The time-invariant counterpart: the same A and projection biases with all input weights removed,
   * computed as a convolution, per channel. It equals the scan exactly when nothing depends on the
   * input.
   */
  fixed: { delta: number; B: number[]; C: number[]; channels: ConvolutionalSsm[] };
  /** True if Δ, B and C are identical at every position. */
  timeInvariant: boolean;
}

export function scanDemo(config: ScanDemoConfig): ScanDemo {
  const { values, width, stateSize, deltaWeight, deltaBias, inputBC, bRule, seed } = config;
  const L = values.length;
  assert(L >= 1, 'Give the sequence at least one token.');
  assert(width === 1 || width === 2, 'The example has 1 or 2 inner channels.');
  assert(Number.isInteger(stateSize) && stateSize >= 1, 'The state size must be at least 1.');
  const rng = createRng(seed);
  const second = range(L).map(() => Math.round(rng.uniform(-1, 1) * 10) / 10);
  const u = values.map((v, t) => (width === 2 ? [v, at(second, t)] : [v]));
  // Drawn for both channels even when only one is used, so changing the width keeps the weights.
  const weights = () =>
    range(stateSize).map(() => [rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4)].slice(0, width));
  const bDrawn = weights();
  const cDrawn = weights();
  const masked = (m: Matrix) => (inputBC ? m : m.map((r) => r.map(() => 0)));
  const projections: ScanProjections = {
    deltaWeight: width === 2 ? [deltaWeight, 0] : [deltaWeight],
    deltaScale: new Array<number>(width).fill(1),
    deltaBias: new Array<number>(width).fill(deltaBias),
    bWeight: masked(bDrawn),
    bBias: new Array<number>(stateSize).fill(1),
    cWeight: masked(cDrawn),
    cBias: new Array<number>(stateSize).fill(1),
  };
  const projected = selectiveParameters(u, projections);
  const override = config.deltaOverride;
  assert(!override || override.length === L, 'The override needs one Δ for each token.');
  const delta = override ? override.map((d) => new Array<number>(width).fill(d)) : projected.delta;
  const A = range(width).map(() => s4dRealA(stateSize));
  const D = new Array<number>(width).fill(1);
  const trace = selectiveScan({ u, delta, A, B: projected.B, C: projected.C, D, bRule });
  const fixedDelta = softplus(deltaBias);
  const fixed = {
    delta: fixedDelta,
    B: projections.bBias,
    C: projections.cBias,
    channels: A.map((a, d) =>
      timeInvariantSsm({
        u: u.map((r) => at(r, d)),
        delta: fixedDelta,
        a,
        B: projections.bBias,
        C: projections.cBias,
        D: at(D, d),
        bRule,
      }),
    ),
  };
  const same = (m: Matrix) => m.every((r) => r.every((v, i) => v === at(at(m, 0), i)));
  return {
    u,
    A,
    D,
    projections,
    projected,
    delta,
    trace,
    fixed,
    timeInvariant: same(delta) && same(projected.B) && same(projected.C),
  };
}
