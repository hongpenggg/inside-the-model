/**
 * The selective scan of Mamba v1 for one sequence: a diagonal state-space recurrence whose step size Δ,
 * input map B and readout C change from position to position.
 *
 * Follows `selective_scan_ref` in mamba_ssm/ops/selective_scan_interface.py:
 *
 *   h_t = exp(Δ_t A) h_{t-1} + (Δ_t B_t) u_t
 *   y_t = Σ_n C_t,n h_t,n + D u_t
 *
 * A is discretised with the zero-order hold. B is not: the reference multiplies by Δ (the Euler
 * form). The zero-order hold for B, (exp(Δ A) − 1) / A · B, is offered for comparison.
 */
import { assert, assertFinite, at, range } from '../core';
import type { Matrix } from '../linear-algebra';

export type BRule = 'euler' | 'zoh';

export interface SelectiveScanInput {
  /** Scan input, [L, D_inner]. */
  u: Matrix;
  /** Step sizes after softplus, [L, D_inner]. Never negative. */
  delta: Matrix;
  /** Diagonal of the continuous transition for each channel, [D_inner, N]. Zero or negative. */
  A: Matrix;
  /** Input map at each position, [L, N], shared by all channels. */
  B: Matrix;
  /** Readout at each position, [L, N], shared by all channels. */
  C: Matrix;
  /** Direct term, [D_inner]. */
  D: readonly number[];
  /** How B is discretised. The official code uses 'euler'. */
  bRule?: BRule;
  /** [D_inner, N]; zeros if omitted. */
  initialState?: Matrix;
}

/** Every quantity of one position. Matrices are [D_inner, N]. */
export interface ScanStep {
  index: number;
  u: number[];
  delta: number[];
  B: number[];
  C: number[];
  /** exp(Δ A): the fraction of each state component that is kept. */
  Abar: number[][];
  /** The discretised input map, before multiplying by u. */
  Bbar: number[][];
  before: number[][];
  /** Abar * before. */
  kept: number[][];
  /** Bbar * u. */
  written: number[][];
  /** kept + written. */
  after: number[][];
  /** C * after, component by component. */
  read: number[][];
  /** Σ_n read, [D_inner]: the output of the state alone. */
  yState: number[];
  /** D * u, [D_inner]. */
  skip: number[];
  /** yState + skip, [D_inner]. */
  y: number[];
}

export interface ScanTrace {
  steps: ScanStep[];
  /** [L, D_inner]. */
  y: number[][];
  /** [D_inner, N]. */
  finalState: number[][];
}

/** exp(Δ a), the zero-order hold of the transition. */
export const discreteA = (delta: number, a: number) => Math.exp(delta * a);

/**
 * The multiplier of u. 'euler' is Δ b. 'zoh' is (exp(Δ a) − 1) / a · b, computed with expm1 so that it
 * stays accurate, and tends to Δ b, as Δ a goes to 0.
 */
export function discreteB(delta: number, a: number, b: number, rule: BRule = 'euler'): number {
  if (rule === 'euler') return delta * b;
  const x = delta * a;
  return (x === 0 ? delta : delta * (Math.expm1(x) / x)) * b;
}

export interface ScanStepInput {
  u: readonly number[];
  delta: readonly number[];
  A: Matrix;
  B: readonly number[];
  C: readonly number[];
  D: readonly number[];
  bRule?: BRule;
}

/** One position of the recurrence, from a previous state [D_inner, N]. */
export function scanStep(before: Matrix, input: ScanStepInput, index = 0): ScanStep {
  const { u, delta, A, B, C, D, bRule = 'euler' } = input;
  const channels = A.length;
  const n = A[0]?.length ?? 0;
  assert(channels > 0 && n > 0, 'A needs at least one channel and one state component.');
  assert(
    u.length === channels && delta.length === channels && D.length === channels,
    `u, Δ and D need one value for each of the ${channels} inner channels.`,
  );
  assert(B.length === n && C.length === n, `B and C need ${n} values, one per state component.`);
  assert(
    before.length === channels && before.every((r) => r.length === n),
    `The state must be [${channels}, ${n}].`,
  );
  A.forEach((row) => {
    assert(row.length === n, 'Every row of A needs the same length.');
    row.forEach((a) => assert(a <= 0, `A must be zero or negative for a stable state (got ${a}).`));
  });
  delta.forEach((d) => assert(d >= 0, `A step size Δ cannot be negative (got ${d}).`));

  const each = (f: (d: number, k: number) => number): number[][] =>
    range(channels).map((d) => range(n).map((k) => assertFinite(f(d, k), 'A scan value')));
  const get = (m: Matrix, d: number, k: number) => at(at(m, d), k);

  const Abar = each((d, k) => discreteA(at(delta, d), get(A, d, k)));
  const Bbar = each((d, k) => discreteB(at(delta, d), get(A, d, k), at(B, k), bRule));
  const kept = each((d, k) => get(Abar, d, k) * get(before, d, k));
  const written = each((d, k) => get(Bbar, d, k) * at(u, d));
  const after = each((d, k) => get(kept, d, k) + get(written, d, k));
  const read = each((d, k) => get(after, d, k) * at(C, k));
  const yState = read.map((row) => row.reduce((s, v) => s + v, 0));
  const skip = u.map((v, d) => at(D, d) * v);
  const y = yState.map((v, d) => assertFinite(v + at(skip, d), 'A scan output'));
  return {
    index,
    u: [...u],
    delta: [...delta],
    B: [...B],
    C: [...C],
    Abar,
    Bbar,
    before: before.map((r) => [...r]),
    kept,
    written,
    after,
    read,
    yState,
    skip,
    y,
  };
}

/** The whole sequence, one position after another, exactly as the reference loop does it. */
export function selectiveScan(input: SelectiveScanInput): ScanTrace {
  const { u, delta, A, B, C, D, bRule, initialState } = input;
  const L = u.length;
  assert(L > 0, 'The scan needs at least one position.');
  assert(
    delta.length === L && B.length === L && C.length === L,
    `u has ${L} positions, so Δ, B and C need ${L} rows too.`,
  );
  let state: Matrix = initialState ?? A.map((row) => row.map(() => 0));
  const steps = range(L).map((t) => {
    const step = scanStep(
      state,
      { u: at(u, t), delta: at(delta, t), A, B: at(B, t), C: at(C, t), D, bRule },
      t,
    );
    state = step.after;
    return step;
  });
  return { steps, y: steps.map((s) => s.y), finalState: state.map((r) => [...r]) };
}

export interface Memory {
  /**
   * [t + 1, N]: of what position j wrote, the fraction still in the state after position t, which is
   * the product of Abar over positions j + 1 to t.
   */
  survival: number[][];
  /** [t + 1, N]: survival times what was written. Each column adds up to the state after t. */
  amount: number[][];
}

/** What one channel's state at position t remembers of every earlier input (zero initial state). */
export function memoryAt(trace: ScanTrace, channel: number, t: number): Memory {
  const last = at(trace.steps, t);
  const n = at(last.after, channel).length;
  const survival: number[][] = [];
  let product = new Array<number>(n).fill(1);
  for (let j = t; j >= 0; j--) {
    survival[j] = product;
    const abar = at(at(trace.steps, j).Abar, channel);
    product = product.map((p, k) => p * at(abar, k));
  }
  const amount = survival.map((row, j) =>
    row.map((s, k) => s * at(at(at(trace.steps, j).written, channel), k)),
  );
  return { survival, amount };
}

export interface ConvolutionalSsm {
  /** K[k] = C Ā^k B̄: the weight of an input k positions back. */
  kernel: number[];
  /** y_t = Σ_j K[t − j] u_j + D u_t. */
  y: number[];
}

/**
 * A time-invariant SSM for one channel, computed as a convolution (equation 3 of the Mamba paper)
 * instead of as a recurrence. It exists only because Δ, B and C are the same at every position.
 */
export function timeInvariantSsm(p: {
  u: number[];
  delta: number;
  a: number[];
  B: number[];
  C: number[];
  D: number;
  bRule?: BRule;
}): ConvolutionalSsm {
  const { u, delta, a, B, C, D, bRule = 'euler' } = p;
  assert(B.length === a.length && C.length === a.length, 'A, B and C need the same length.');
  const kernel = u.map((_, lag) =>
    a.reduce(
      (s, ak, n) =>
        s + at(C, n) * Math.exp(lag * delta * ak) * discreteB(delta, ak, at(B, n), bRule),
      0,
    ),
  );
  const y = u.map((ut, t) =>
    range(t + 1).reduce((s, j) => s + at(kernel, t - j) * at(u, j), D * ut),
  );
  return { kernel, y };
}
