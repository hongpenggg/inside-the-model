/**
 * A single-input, single-output linear state-space model with a small state.
 *
 *   continuous:  dh/dt = A h + B x,            y = C h + D x
 *   discrete:    h_t   = Ā h_{t−1} + B̄ x_t,    y_t = C h_t + D x_t
 *
 * Convention for all three discretization rules: x_t is the input value used for the whole interval
 * that ends at step t, of length dt. C and D are left unchanged.
 */
import { assert, at, range } from '../core';
import { addMatrices, assertRectangular, identity, matvec, type Matrix } from '../linear-algebra';
import { assertSquare, expm, scaleMatrix, solve } from './matrix';

export interface ContinuousSystem {
  /** [N, N]. */
  A: Matrix;
  /** [N]. */
  B: readonly number[];
  /** [N]. */
  C: readonly number[];
  D: number;
}

export interface DiscreteSystem {
  Abar: number[][];
  Bbar: number[];
  C: number[];
  D: number;
}

export type Method = 'zoh' | 'euler' | 'bilinear';
export const METHOD_NAMES: Record<Method, string> = {
  zoh: 'Zero-order hold',
  euler: 'Forward Euler',
  bilinear: 'Bilinear (Tustin)',
};
export const MAX_STATE = 4;

export function assertSystem(sys: ContinuousSystem): number {
  assertSquare(sys.A, 'A');
  const n = sys.A.length;
  assert(n <= MAX_STATE, `This engine handles at most ${MAX_STATE} state components (got ${n}).`);
  assert(
    sys.B.length === n,
    `B needs ${n} entries, one per state component (got ${sys.B.length}).`,
  );
  assert(
    sys.C.length === n,
    `C needs ${n} entries, one per state component (got ${sys.C.length}).`,
  );
  assert(
    [...sys.B, ...sys.C, sys.D].every(Number.isFinite),
    'B, C and D must contain only finite numbers.',
  );
  return n;
}

/** A diagonal system: each state component evolves on its own, at rate a_n. */
export const diagonalSystem = (
  a: readonly number[],
  B: readonly number[],
  C: readonly number[],
  D = 0,
): ContinuousSystem => ({
  A: a.map((v, i) => a.map((_, j) => (i === j ? v : 0))),
  B: [...B],
  C: [...C],
  D,
});

export function discretize(sys: ContinuousSystem, dt: number, method: Method): DiscreteSystem {
  const n = assertSystem(sys);
  assert(Number.isFinite(dt) && dt > 0, `The step size Δ must be greater than 0 (got ${dt}).`);
  const C = [...sys.C];
  const D = sys.D;
  const column = sys.B.map((b) => [b * dt]);
  const dA = scaleMatrix(sys.A, dt);
  if (method === 'euler') {
    return { Abar: addMatrices(identity(n), dA), Bbar: column.map((r) => at(r, 0)), C, D };
  }
  if (method === 'bilinear') {
    const half = scaleMatrix(dA, 0.5);
    const lhs = addMatrices(identity(n), scaleMatrix(half, -1));
    return {
      Abar: solve(lhs, addMatrices(identity(n), half)),
      Bbar: solve(lhs, column).map((r) => at(r, 0)),
      C,
      D,
    };
  }
  // Zero-order hold. The exponential of [[ΔA, ΔB], [0, 0]] holds Ā = exp(ΔA) in its top left block and
  // B̄ = ∫₀^Δ exp(sA) ds B in its last column. No inverse of A is needed, so a singular A works.
  const block = [
    ...dA.map((row, i) => [...row, at(at(column, i), 0)]),
    new Array<number>(n + 1).fill(0),
  ];
  const e = expm(block);
  return {
    Abar: range(n).map((i) => at(e, i).slice(0, n)),
    Bbar: range(n).map((i) => at(at(e, i), n)),
    C,
    D,
  };
}

/** Values beyond this are reported as divergence instead of being carried on. */
export const DIVERGENCE_LIMIT = 1e6;

export interface SsmStep {
  index: number;
  x: number;
  before: number[];
  /** Ā h_{t−1}: what the old state turns into. */
  carried: number[];
  /** B̄ x_t: what the new input adds. */
  written: number[];
  after: number[];
  /** C h_t, component by component. */
  read: number[];
  /** C h_t. */
  stateOutput: number;
  /** D x_t. */
  direct: number;
  y: number;
}

export interface SsmTrace {
  steps: SsmStep[];
  y: number[];
  /** Index of the first step whose values passed DIVERGENCE_LIMIT; steps stop before it. */
  divergedAt: number | null;
}

export function runSsm(
  system: DiscreteSystem,
  xs: readonly number[],
  initialState?: readonly number[],
): SsmTrace {
  const { Abar, Bbar, C, D } = system;
  assertRectangular(Abar, 'Ā');
  const n = Abar.length;
  assert(Bbar.length === n && C.length === n, `B̄ and C need ${n} entries each.`);
  assert(xs.every(Number.isFinite), 'Every input value must be a finite number.');
  let h = initialState ? [...initialState] : new Array<number>(n).fill(0);
  assert(h.length === n, `The initial state needs ${n} entries.`);
  const steps: SsmStep[] = [];
  let divergedAt: number | null = null;
  for (let t = 0; t < xs.length; t++) {
    const x = at(xs, t);
    const carried = matvec(Abar, h);
    const written = Bbar.map((b) => b * x);
    const after = carried.map((v, i) => v + at(written, i));
    const read = after.map((v, i) => v * at(C, i));
    const stateOutput = read.reduce((s, v) => s + v, 0);
    const direct = D * x;
    const y = stateOutput + direct;
    if (![...after, y].every((v) => Math.abs(v) <= DIVERGENCE_LIMIT)) {
      divergedAt = t;
      break;
    }
    steps.push({ index: t, x, before: h, carried, written, after, read, stateOutput, direct, y });
    h = after;
  }
  return { steps, y: steps.map((s) => s.y), divergedAt };
}

/** Kernel K_l = C Ā^l B̄ for l = 0 … length − 1: the effect of an input l steps later. */
export function kernel(system: DiscreteSystem, length: number): number[] {
  const out: number[] = [];
  let v: number[] = [...system.Bbar];
  for (let l = 0; l < length; l++) {
    out.push(v.reduce((s, x, i) => s + x * at(system.C, i), 0));
    v = matvec(system.Abar, v);
  }
  return out;
}

/** Output for a single 1 followed by zeros: K_0 + D, then K_1, K_2, … */
export const impulseResponse = (system: DiscreteSystem, length: number) =>
  kernel(system, length).map((k, l) => (l === 0 ? k + system.D : k));

/** y_t = Σ_{j≤t} K_{t−j} x_j + D x_t, the same map as the recurrence from a zero state. */
export function convolve(k: readonly number[], D: number, xs: readonly number[]): number[] {
  assert(k.length >= xs.length, 'The kernel must be at least as long as the input.');
  return xs.map((x, t) => {
    let y = D * x;
    for (let j = 0; j <= t; j++) y += at(k, t - j) * at(xs, j);
    return y;
  });
}

export interface PastContribution {
  /** Position of the input. */
  j: number;
  /** How many steps ago it arrived. */
  age: number;
  x: number;
  /** Ā^{age} B̄ x_j: what is left of this input in the state. */
  state: number[];
  /** K_age = C Ā^{age} B̄. */
  k: number;
  /** K_age x_j: what it still adds to the output. */
  output: number;
}

/**
 * What remains of every input up to step t, starting from a zero state. The state parts sum to h_t and
 * the output parts sum to C h_t.
 */
export function memoryAt(
  system: DiscreteSystem,
  xs: readonly number[],
  t: number,
): PastContribution[] {
  assert(t >= 0 && t < xs.length, `Step ${t} is outside the input.`);
  let v: number[] = [...system.Bbar];
  const out: PastContribution[] = [];
  for (let age = 0; age <= t; age++) {
    const j = t - age;
    const x = at(xs, j);
    const state = v.map((s) => s * x);
    const k = v.reduce((sum, s, i) => sum + s * at(system.C, i), 0);
    out.push({ j, age, x, state, k, output: k * x });
    v = matvec(system.Abar, v);
  }
  return out.reverse();
}
