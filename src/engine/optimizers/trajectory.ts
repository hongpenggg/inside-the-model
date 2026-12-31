import { createRng } from '../core/random';
import { assert } from '../core/validation';
import {
  createOptimizer,
  type OptimizerConfig,
  type OptimizerState,
  type StepDetail,
} from './optimizers';
import { clipByNorm, learningRate, type Schedule } from './schedules';

/** A function of a flat parameter vector with its gradient. */
export interface Objective {
  f(p: readonly number[]): number;
  gradient(p: readonly number[]): number[];
}

/** Adapts a two-variable surface from the calculus engine. */
export const surfaceObjective = (s: {
  f(x: number, y: number): number;
  gradient(x: number, y: number): [number, number];
}): Objective => ({
  f: ([x = 0, y = 0]) => s.f(x, y),
  gradient: ([x = 0, y = 0]) => s.gradient(x, y),
});

export interface TrajectoryOptions {
  objective: Objective;
  start: readonly number[];
  optimizer: OptimizerConfig;
  steps: number;
  /** Standard deviation of Gaussian noise added to each gradient component. */
  noise?: number;
  seed?: number;
  /** Every `every`-th gradient is multiplied by `factor`: an occasional very large gradient. */
  spike?: { every: number; factor: number };
  /** Largest gradient length passed to the optimizer. */
  clip?: number;
  schedule?: Schedule;
  /** Stop when both the gradient and the last move are shorter than this. */
  tolerance?: number;
}

export interface TrajectoryStep {
  /** True gradient at the point, plus noise and any spike. */
  rawGrad: number[];
  /** Length of rawGrad. */
  gradNorm: number;
  /** What the optimizer received, after clipping. */
  usedGrad: number[];
  clipped: boolean;
  spiked: boolean;
  lr: number;
  detail: StepDetail;
  state: OptimizerState;
}

export type RunStatus =
  | { kind: 'running' }
  | { kind: 'converged'; step: number }
  | { kind: 'diverged'; step: number; reason: string };

export interface Trajectory {
  /** points[0] is the start; points[i + 1] is after steps[i]. */
  points: number[][];
  losses: number[];
  /** The exact gradient of the objective at each point. */
  gradients: number[][];
  steps: TrajectoryStep[];
  status: RunStatus;
}

/** Beyond these the run is called diverged: nothing sensible comes back from there. */
export const PARAM_LIMIT = 1e6;
export const LOSS_LIMIT = 1e12;

function blowUp(p: readonly number[], loss: number, grad: readonly number[]): string | null {
  if (![...p, loss, ...grad].every(Number.isFinite))
    return 'a value overflowed to infinity or became undefined';
  if (p.some((x) => Math.abs(x) > PARAM_LIMIT)) return 'a parameter passed one million in size';
  if (Math.abs(loss) > LOSS_LIMIT) return 'the loss passed one trillion in size';
  return null;
}

export function runTrajectory(o: TrajectoryOptions): Trajectory {
  const { objective, steps, noise = 0, seed = 0, spike, clip, tolerance = 1e-3 } = o;
  assert(Number.isInteger(steps) && steps >= 0, 'The number of steps must be a whole number.');
  assert(o.start.every(Number.isFinite), 'The start must be finite.');
  assert(noise >= 0, 'Gradient noise cannot be negative.');
  const rng = createRng(seed);
  const optimizer = createOptimizer(o.optimizer);
  const schedule = o.schedule ?? { kind: 'constant' };

  let p = o.start.slice();
  let state = optimizer.init(p);
  let grad = objective.gradient(p);
  const run: Trajectory = {
    points: [p],
    losses: [objective.f(p)],
    gradients: [grad],
    steps: [],
    status: { kind: 'running' },
  };
  const still = (xs: readonly number[]) => Math.hypot(...xs) < tolerance;
  if (noise === 0 && still(grad)) return { ...run, status: { kind: 'converged', step: 0 } };

  for (let t = 0; t < steps; t++) {
    const spiked = spike !== undefined && (t + 1) % spike.every === 0;
    const rawGrad = grad.map(
      (g) => (g + (noise > 0 ? rng.normal(0, noise) : 0)) * (spiked ? spike.factor : 1),
    );
    const gradNorm = Math.hypot(...rawGrad);
    const c = clip === undefined ? null : clipByNorm(rawGrad, clip);
    const usedGrad = c ? c.grad : rawGrad;
    const lr = learningRate(schedule, t, o.optimizer.lr);
    const r = optimizer.step(p, usedGrad, state, { lr });
    p = r.params;
    state = r.state;
    grad = objective.gradient(p);
    const loss = objective.f(p);
    const reason = blowUp(p, loss, grad);
    const step = {
      rawGrad,
      gradNorm,
      usedGrad,
      clipped: c?.clipped ?? false,
      spiked,
      lr,
      detail: r.detail,
      state,
    };
    // A finite but enormous point is kept and shown; an overflowed one cannot be drawn.
    if (![...p, loss, ...grad].every(Number.isFinite))
      return { ...run, status: { kind: 'diverged', step: t + 1, reason: reason ?? '' } };
    run.steps.push(step);
    run.points.push(p);
    run.losses.push(loss);
    run.gradients.push(grad);
    if (reason) return { ...run, status: { kind: 'diverged', step: t + 1, reason } };
    if (noise === 0 && still(grad) && still(r.detail.delta))
      return { ...run, status: { kind: 'converged', step: t + 1 } };
  }
  return run;
}

/** The first step whose loss is at or below `target`, or null if the run never gets there. */
export function stepsToReach(losses: readonly number[], target: number): number | null {
  const i = losses.findIndex((l) => l <= target);
  return i < 0 ? null : i;
}
