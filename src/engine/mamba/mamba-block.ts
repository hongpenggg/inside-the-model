/**
 * The Mamba v1 block for one sequence, following `Mamba.__init__`, `forward` (the path without fused
 * kernels) and `step` in mamba_ssm/modules/mamba_simple.py. float64, no batch.
 *
 * Initial weights follow the same distributions as the reference. The random stream differs, so the
 * numbers are not those PyTorch would draw.
 */
import { assert, at, createRng, range, sigmoid, softplus } from '../core';
import { assertRectangular, matmul, transpose, type Matrix } from '../linear-algebra';
import {
  scanStep,
  selectiveScan,
  type BRule,
  type ScanStep,
  type ScanTrace,
} from './selective-scan';

export interface MambaConfig {
  dModel: number;
  dState: number;
  dConv: number;
  expand: number;
  /** 'auto' is ceil(d_model / 16). */
  dtRank: number | 'auto';
  dtMin: number;
  dtMax: number;
  dtInitFloor: number;
  dtScale: number;
}

export const DEFAULT_MAMBA_CONFIG: MambaConfig = {
  dModel: 4,
  dState: 4,
  dConv: 4,
  expand: 2,
  dtRank: 'auto',
  dtMin: 0.001,
  dtMax: 0.1,
  dtInitFloor: 1e-4,
  dtScale: 1,
};

/** Weights, laid out as in PyTorch: a Linear weight is [outputs, inputs]. */
export interface MambaParams {
  /** [2 D_inner, d_model]. No bias. */
  inProj: Matrix;
  /** [D_inner, d_conv]: one filter per channel. The last entry weighs the current position. */
  convWeight: Matrix;
  /** [D_inner]. */
  convBias: number[];
  /** [dt_rank + 2 N, D_inner]. No bias. */
  xProj: Matrix;
  /** [D_inner, dt_rank]. */
  dtProjWeight: Matrix;
  /** [D_inner]. */
  dtProjBias: number[];
  /** [D_inner, N]; A = −exp(A_log). */
  aLog: Matrix;
  /** [D_inner]. */
  D: number[];
  /** [d_model, D_inner]. No bias. */
  outProj: Matrix;
}

export const dInner = (c: MambaConfig) => Math.trunc(c.expand * c.dModel);
export const dtRankOf = (c: MambaConfig) =>
  c.dtRank === 'auto' ? Math.ceil(c.dModel / 16) : c.dtRank;

/** S4D-real: A_n = −n for n = 1..N, so A_log = log n. Returns A, [N]. */
export const s4dRealA = (n: number) => range(n).map((i) => -(i + 1));

/** The x with softplus(x) = dt: dt + log(−expm1(−dt)). */
export const inverseSoftplus = (dt: number) => dt + Math.log(-Math.expm1(-dt));

export function initMambaParams(config: MambaConfig, seed: number): MambaParams {
  const { dModel, dState, dConv, dtMin, dtMax, dtInitFloor, dtScale } = config;
  const D = dInner(config);
  const rank = dtRankOf(config);
  assert(
    [dModel, dState, dConv, D, rank].every((v) => Number.isInteger(v) && v >= 1),
    'Every size of a Mamba block must be a whole number of at least 1.',
  );
  assert(dtMin > 0 && dtMax >= dtMin, 'Step sizes need 0 < dt_min ≤ dt_max.');
  const rng = createRng(seed);
  const uniform = (rows: number, cols: number, bound: number): Matrix =>
    range(rows).map(() => range(cols).map(() => rng.uniform(-bound, bound)));
  // PyTorch's default for Linear and Conv1d weights is uniform within ±1 / sqrt(fan_in). A depthwise
  // filter sees one channel, so its fan_in is d_conv.
  const inProj = uniform(2 * D, dModel, 1 / Math.sqrt(dModel));
  const convWeight = uniform(D, dConv, 1 / Math.sqrt(dConv));
  const convBias = range(D).map(() => rng.uniform(-1 / Math.sqrt(dConv), 1 / Math.sqrt(dConv)));
  const xProj = uniform(rank + 2 * dState, D, 1 / Math.sqrt(D));
  const dtProjWeight = uniform(D, rank, rank ** -0.5 * dtScale);
  const dtProjBias = range(D).map(() => {
    const dt = Math.max(
      Math.exp(rng.next() * (Math.log(dtMax) - Math.log(dtMin)) + Math.log(dtMin)),
      dtInitFloor,
    );
    return inverseSoftplus(dt);
  });
  const aLog = range(D).map(() => range(dState).map((n) => Math.log(n + 1)));
  const outProj = uniform(dModel, D, 1 / Math.sqrt(D));
  return {
    inProj,
    convWeight,
    convBias,
    xProj,
    dtProjWeight,
    dtProjBias,
    aLog,
    D: new Array<number>(D).fill(1),
    outProj,
  };
}

interface Sizes {
  dModel: number;
  D: number;
  K: number;
  rank: number;
  N: number;
}

function sizesOf(p: MambaParams): Sizes {
  const D = p.D.length;
  const s = {
    dModel: p.inProj[0]?.length ?? 0,
    D,
    K: p.convWeight[0]?.length ?? 0,
    rank: p.dtProjWeight[0]?.length ?? 0,
    N: p.aLog[0]?.length ?? 0,
  };
  const fits = (m: Matrix, rows: number, cols: number) =>
    m.length === rows && m.every((r) => r.length === cols);
  assert(
    fits(p.inProj, 2 * D, s.dModel) &&
      fits(p.convWeight, D, s.K) &&
      p.convBias.length === D &&
      fits(p.xProj, s.rank + 2 * s.N, D) &&
      fits(p.dtProjWeight, D, s.rank) &&
      p.dtProjBias.length === D &&
      fits(p.aLog, D, s.N) &&
      fits(p.outProj, s.dModel, D),
    'The Mamba weights do not have matching shapes.',
  );
  return s;
}

const silu = (x: number) => x * sigmoid(x);
const map = (m: Matrix, f: (x: number) => number): number[][] => m.map((r) => r.map(f));
/** Applies a weight [out, in] to every row of x [L, in], giving [L, out]. */
const linear = (x: Matrix, weight: Matrix): number[][] => matmul(x, transpose(weight));

/**
 * Causal depthwise convolution of one position. `window` is [d_conv] rows of the last inputs, oldest
 * first, the current one last.
 */
const convolve = (p: MambaParams, window: Matrix): number[] =>
  p.convBias.map((bias, d) =>
    at(p.convWeight, d).reduce((s, w, k) => s + w * at(at(window, k), d), bias),
  );

/** x_proj, dt_proj and softplus for a batch of scan inputs [L, D_inner]. */
function parameterProjections(p: MambaParams, u: Matrix, s: Sizes) {
  const xDbl = linear(u, p.xProj);
  const dtLow = xDbl.map((r) => r.slice(0, s.rank));
  const B = xDbl.map((r) => r.slice(s.rank, s.rank + s.N));
  const C = xDbl.map((r) => r.slice(s.rank + s.N));
  const dtRaw = linear(dtLow, p.dtProjWeight).map((r) => r.map((v, d) => v + at(p.dtProjBias, d)));
  return { xDbl, dtLow, B, C, dtRaw, delta: map(dtRaw, softplus) };
}

export interface MambaTrace {
  /** [L, d_model]. */
  x: number[][];
  /** in_proj output, [L, 2 D_inner]. */
  xz: number[][];
  /** Content branch before the convolution, [L, D_inner]. */
  xBranch: number[][];
  /** Gate branch, [L, D_inner]. */
  z: number[][];
  /** After the causal convolution, [L, D_inner]. */
  conv: number[][];
  /** After SiLU: the input of the scan, [L, D_inner]. */
  u: number[][];
  /** x_proj output, [L, dt_rank + 2 N]. */
  xDbl: number[][];
  dtLow: number[][];
  B: number[][];
  C: number[][];
  /** dt_proj output including its bias, before softplus, [L, D_inner]. */
  dtRaw: number[][];
  delta: number[][];
  /** −exp(A_log), [D_inner, N]. */
  A: number[][];
  scan: ScanTrace;
  /** Σ_n C h at each position, [L, D_inner]. */
  stateOut: number[][];
  /** D * u, [L, D_inner]. */
  skip: number[][];
  /** stateOut + skip, [L, D_inner]. */
  ssmOut: number[][];
  /** SiLU(z). */
  gate: number[][];
  /** ssmOut * gate. */
  gated: number[][];
  /** out_proj output, [L, d_model]. */
  y: number[][];
}

export interface MambaOptions {
  /** How B is discretised. The official code uses 'euler'. */
  bRule?: BRule;
}

export function mambaForward(p: MambaParams, x: Matrix, options: MambaOptions = {}): MambaTrace {
  const s = sizesOf(p);
  assert(x.length > 0, 'The block needs at least one position.');
  assertRectangular(x, 'The input');
  assert(x[0]?.length === s.dModel, `Every input vector needs d_model = ${s.dModel} values.`);
  const L = x.length;

  const xz = linear(x, p.inProj);
  const xBranch = xz.map((r) => r.slice(0, s.D));
  const z = xz.map((r) => r.slice(s.D));
  // Left padding with d_conv − 1 zeros, so position t sees only positions t − d_conv + 1 to t.
  const zero = new Array<number>(s.D).fill(0);
  const padded = [...range(s.K - 1).map(() => zero), ...xBranch];
  const conv = range(L).map((t) => convolve(p, padded.slice(t, t + s.K)));
  const u = map(conv, silu);
  const { xDbl, dtLow, B, C, dtRaw, delta } = parameterProjections(p, u, s);
  const A = map(p.aLog, (v) => -Math.exp(v));
  const scan = selectiveScan({ u, delta, A, B, C, D: p.D, bRule: options.bRule });
  const stateOut = scan.steps.map((step) => step.yState);
  const skip = scan.steps.map((step) => step.skip);
  const ssmOut = scan.y;
  const gate = map(z, silu);
  const gated = ssmOut.map((r, t) => r.map((v, d) => v * at(at(gate, t), d)));
  const y = linear(gated, p.outProj);
  return {
    x: x.map((r) => [...r]),
    xz,
    xBranch,
    z,
    conv,
    u,
    xDbl,
    dtLow,
    B,
    C,
    dtRaw,
    delta,
    A,
    scan,
    stateOut,
    skip,
    ssmOut,
    gate,
    gated,
    y,
  };
}

/** What generation carries from one token to the next. Its size does not grow with the sequence. */
export interface MambaState {
  /** The last d_conv inputs of the convolution, [d_conv, D_inner], oldest first. */
  conv: number[][];
  /** [D_inner, N]. */
  ssm: number[][];
}

export function initMambaState(p: MambaParams): MambaState {
  const s = sizesOf(p);
  return {
    conv: range(s.K).map(() => new Array<number>(s.D).fill(0)),
    ssm: range(s.D).map(() => new Array<number>(s.N).fill(0)),
  };
}

export interface MambaStepResult {
  /** [d_model]. */
  y: number[];
  state: MambaState;
  scan: ScanStep;
}

/** One token, using the stored state instead of the earlier tokens. Does not change `state`. */
export function mambaStep(
  p: MambaParams,
  token: readonly number[],
  state: MambaState,
  options: MambaOptions = {},
): MambaStepResult {
  const s = sizesOf(p);
  assert(token.length === s.dModel, `The token vector needs d_model = ${s.dModel} values.`);
  const xz = at(linear([token], p.inProj), 0);
  const conv = [...state.conv.slice(1), xz.slice(0, s.D)];
  const u = convolve(p, conv).map(silu);
  const { B, C, delta } = parameterProjections(p, [u], s);
  const scan = scanStep(state.ssm, {
    u,
    delta: at(delta, 0),
    A: map(p.aLog, (v) => -Math.exp(v)),
    B: at(B, 0),
    C: at(C, 0),
    D: p.D,
    bRule: options.bRule,
  });
  const gated = scan.y.map((v, d) => v * silu(at(xz, s.D + d)));
  return { y: at(linear([gated], p.outProj), 0), state: { conv, ssm: scan.after }, scan };
}

export interface ParameterCount {
  component: string;
  shape: string;
  count: number;
}

export function mambaParameterCount(p: MambaParams): { rows: ParameterCount[]; total: number } {
  const s = sizesOf(p);
  const row = (component: string, dims: number[]): ParameterCount => ({
    component,
    shape: `[${dims.join(', ')}]`,
    count: dims.reduce((a, b) => a * b, 1),
  });
  const rows = [
    row('in_proj weight', [2 * s.D, s.dModel]),
    row('conv1d weight', [s.D, 1, s.K]),
    row('conv1d bias', [s.D]),
    row('x_proj weight', [s.rank + 2 * s.N, s.D]),
    row('dt_proj weight', [s.D, s.rank]),
    row('dt_proj bias', [s.D]),
    row('A_log', [s.D, s.N]),
    row('D', [s.D]),
    row('out_proj weight', [s.dModel, s.D]),
  ];
  return { rows, total: rows.reduce((a, r) => a + r.count, 0) };
}
