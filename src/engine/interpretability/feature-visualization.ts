/**
 * Feature visualization: gradient ascent on the INPUT, weights fixed, to find an input that makes one
 * unit large. Without a limit the input could run off without bound, so it is kept inside a circle (in
 * general a ball) of radius maxNorm around the origin.
 */
import { createRng } from '../core/random';
import { assert } from '../core/validation';
import type { ScalarModel } from './attribution';

export const norm = (x: readonly number[]) => Math.hypot(...x);

/** The nearest point within the radius. */
export function project(x: readonly number[], maxNorm: number): number[] {
  const n = norm(x);
  return n <= maxNorm ? [...x] : x.map((v) => (v * maxNorm) / n);
}

export interface AscentStep {
  x: number[];
  value: number;
  /** Length of the gradient at x. */
  gradientNorm: number;
  /** True when the point is on the limit circle. */
  onLimit: boolean;
}

export interface Ascent {
  steps: AscentStep[];
  /** True when the start had no slope at all, so there was nothing to follow. */
  flat: boolean;
}

/**
 * Each step moves a fixed distance along the gradient direction and is then projected back inside the
 * limit. A step that would lower the value is retried at half the distance, so the value never falls.
 */
export function ascend(
  model: ScalarModel,
  start: readonly number[],
  { maxNorm, stepSize = 0.2, steps = 40 }: { maxNorm: number; stepSize?: number; steps?: number },
): Ascent {
  assert(maxNorm > 0, `The norm limit must be above 0 (got ${maxNorm}).`);
  assert(stepSize > 0 && steps >= 1, 'The step size and the number of steps must be above 0.');
  const record = (x: number[]): AscentStep => ({
    x,
    value: model.f(x),
    gradientNorm: norm(model.grad(x)),
    onLimit: norm(x) >= maxNorm - 1e-9,
  });
  let current = record(project(start, maxNorm));
  const out = [current];
  const flat = current.gradientNorm < 1e-9;
  let length = stepSize;
  while (out.length <= steps && current.gradientNorm >= 1e-9 && length > 1e-4) {
    const g = model.grad(current.x);
    const next = record(
      project(
        current.x.map((v, i) => v + (length * (g[i] as number)) / current.gradientNorm),
        maxNorm,
      ),
    );
    if (next.value > current.value + 1e-12) {
      current = next;
      out.push(current);
    } else length /= 2;
  }
  return { steps: out, flat };
}

/** Starting points drawn uniformly from the square [-1, 1] in each coordinate, fixed by the seed. */
export function randomStarts(count: number, dimensions: number, seed: number): number[][] {
  const rng = createRng(seed);
  return Array.from({ length: count }, () =>
    Array.from({ length: dimensions }, () => rng.uniform(-1, 1)),
  );
}

/** Distance from x to the closest real example: how far from the data an optimised input lies. */
export function nearestDistance(x: readonly number[], data: readonly (readonly number[])[]) {
  assert(data.length > 0, 'There are no examples to compare with.');
  return Math.min(...data.map((row) => norm(row.map((v, i) => v - (x[i] as number)))));
}
