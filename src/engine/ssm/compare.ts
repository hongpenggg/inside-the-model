/** Discretization methods against a fine-step solution of the continuous system. */
import { assert, at, range } from '../core';
import { matvec } from '../linear-algebra';
import { discreteStability, type Stability, type Complex } from './eigen';
import {
  discretize,
  runSsm,
  assertSystem,
  type ContinuousSystem,
  type DiscreteSystem,
  type Method,
} from './system';

export type Signal = 'step' | 'sine';

/** The continuous input signals offered for comparison, for time t ≥ 0. */
export function signalValue(signal: Signal, t: number): number {
  if (signal === 'step') return 1;
  return Math.sin(2 * t);
}

export const METHODS: readonly Method[] = ['zoh', 'euler', 'bilinear'];

/** One sample per interval, taken at its start: x_k = x((k − 1) dt) for k = 1 … count. */
export const sampleSignal = (signal: Signal, dt: number, count: number) =>
  range(count).map((k) => signalValue(signal, k * dt));

export interface ReferencePoint {
  t: number;
  h: number[];
  y: number;
}

/**
 * Classical fourth-order Runge–Kutta with a small step, starting from h = 0. It shares no code with the
 * discretization rules, so it can judge them.
 */
export function referenceSolution(
  sys: ContinuousSystem,
  input: (t: number) => number,
  horizon: number,
  step: number,
): ReferencePoint[] {
  const n = assertSystem(sys);
  assert(step > 0 && horizon > 0, 'The horizon and the step must be greater than 0.');
  const count = Math.ceil(horizon / step - 1e-9);
  const dt = horizon / count;
  const slope = (h: readonly number[], x: number) =>
    matvec(sys.A, h).map((v, i) => v + at(sys.B, i) * x);
  const shift = (h: readonly number[], k: readonly number[], s: number) =>
    h.map((v, i) => v + s * at(k, i));
  const output = (h: readonly number[], x: number) =>
    h.reduce((s, v, i) => s + v * at(sys.C, i), 0) + sys.D * x;
  let h = new Array<number>(n).fill(0);
  const out: ReferencePoint[] = [{ t: 0, h, y: output(h, input(0)) }];
  for (let k = 0; k < count; k++) {
    const t = k * dt;
    const x0 = input(t);
    const xm = input(t + dt / 2);
    const x1 = input(t + dt);
    const k1 = slope(h, x0);
    const k2 = slope(shift(h, k1, dt / 2), xm);
    const k3 = slope(shift(h, k2, dt / 2), xm);
    const k4 = slope(shift(h, k3, dt), x1);
    h = h.map((v, i) => v + (dt / 6) * (at(k1, i) + 2 * at(k2, i) + 2 * at(k3, i) + at(k4, i)));
    out.push({ t: (k + 1) * dt, h, y: output(h, x1) });
  }
  return out;
}

export interface MethodResult {
  method: Method;
  system: DiscreteSystem;
  /** Sample times dt, 2 dt, … (stops early if the values diverge). */
  points: { t: number; y: number; exact: number; error: number }[];
  /** Largest |y − exact| over the samples; Infinity if the method diverged. */
  maxError: number;
  eigenvalues: Complex[];
  radius: number;
  status: Stability;
  divergedAt: number | null;
}

export interface Comparison {
  dt: number;
  count: number;
  horizon: number;
  /** The held or true input, sampled once per interval. */
  inputs: number[];
  /** Fine-step solution of the continuous system, for drawing. */
  reference: ReferencePoint[];
  methods: Record<Method, MethodResult>;
}

/** Fine steps per sample interval in the reference solution. */
const SUBSTEPS = 200;

export function compareDiscretizations(
  sys: ContinuousSystem,
  dt: number,
  horizon: number,
  signal: Signal,
): Comparison {
  assertSystem(sys);
  assert(dt > 0 && horizon >= dt, `The step Δ must be above 0 and at most ${horizon}.`);
  const count = Math.floor(horizon / dt + 1e-9);
  const end = count * dt;
  const inputs = sampleSignal(signal, dt, count);
  // The reference sees the continuous signal. The step is constant for t ≥ 0, which is exactly what the
  // zero-order hold assumes; the sine is not.
  const fine = Math.min(SUBSTEPS, Math.max(20, Math.ceil(dt / 0.002)));
  const reference = referenceSolution(sys, (t) => signalValue(signal, t), end, dt / fine);
  const methods = Object.fromEntries(
    METHODS.map((method) => {
      const system = discretize(sys, dt, method);
      const trace = runSsm(system, inputs);
      const points = trace.steps.map((s, k) => {
        const ref = at(reference, (k + 1) * fine);
        // Both sides use the same direct term D x_k, so only the state is being judged.
        const exact = ref.h.reduce((sum, v, i) => sum + v * at(sys.C, i), 0) + s.direct;
        return { t: (k + 1) * dt, y: s.y, exact, error: Math.abs(s.y - exact) };
      });
      const stability = discreteStability(system.Abar);
      const result: MethodResult = {
        method,
        system,
        points,
        maxError: trace.divergedAt === null ? Math.max(0, ...points.map((p) => p.error)) : Infinity,
        eigenvalues: stability.eigenvalues,
        radius: stability.radius,
        status: stability.status,
        divergedAt: trace.divergedAt,
      };
      return [method, result];
    }),
  ) as Record<Method, MethodResult>;
  return { dt, count, horizon: end, inputs, reference, methods };
}

export interface ErrorPoint {
  dt: number;
  error: Record<Method, number>;
}

/** Largest output error of every method for a list of step sizes over the same time span. */
export const errorVsStep = (
  sys: ContinuousSystem,
  signal: Signal,
  horizon: number,
  steps: readonly number[],
): ErrorPoint[] =>
  steps.map((dt) => {
    const r = compareDiscretizations(sys, dt, horizon, signal);
    return {
      dt,
      error: {
        zoh: r.methods.zoh.maxError,
        euler: r.methods.euler.maxError,
        bilinear: r.methods.bilinear.maxError,
      },
    };
  });
