/**
 * Linear regression with two parameters, y = w x + b, on seeded synthetic data. Small enough to draw
 * its loss surface, and a real objective: batch gradients are computed from the sampled examples.
 */
import { createRng } from '../core/random';
import { at, assert } from '../core/validation';

export interface Example {
  x: number;
  y: number;
}
export interface RegressionData {
  examples: Example[];
  slope: number;
  intercept: number;
}

export function makeRegressionData({
  n = 64,
  seed = 1,
  slope = 2,
  intercept = -1,
  noise = 0.5,
} = {}): RegressionData {
  assert(Number.isInteger(n) && n >= 2, 'Regression needs at least two examples.');
  const rng = createRng(seed);
  const examples = Array.from({ length: n }, () => {
    const x = rng.uniform(-1, 1);
    return { x, y: slope * x + intercept + rng.normal(0, noise) };
  });
  return { examples, slope, intercept };
}

/** Mean squared error of w x + b over the chosen examples (all of them by default). */
export function regressionLoss(
  examples: readonly Example[],
  [w = 0, b = 0]: readonly number[],
): number {
  assert(examples.length > 0, 'The loss over no examples is undefined.');
  return examples.reduce((s, e) => s + (w * e.x + b - e.y) ** 2, 0) / examples.length;
}

export function regressionGradient(
  examples: readonly Example[],
  [w = 0, b = 0]: readonly number[],
): [number, number] {
  assert(examples.length > 0, 'The gradient over no examples is undefined.');
  let gw = 0;
  let gb = 0;
  for (const e of examples) {
    const r = w * e.x + b - e.y;
    gw += 2 * r * e.x;
    gb += 2 * r;
  }
  return [gw / examples.length, gb / examples.length];
}

/** The least-squares solution: where the full-batch gradient is zero. */
export function regressionOptimum(examples: readonly Example[]): [number, number] {
  const n = examples.length;
  const mx = examples.reduce((s, e) => s + e.x, 0) / n;
  const my = examples.reduce((s, e) => s + e.y, 0) / n;
  const sxx = examples.reduce((s, e) => s + (e.x - mx) ** 2, 0);
  assert(sxx > 0, 'Every x is the same, so the slope is not determined.');
  const w = examples.reduce((s, e) => s + (e.x - mx) * (e.y - my), 0) / sxx;
  return [w, my - w * mx];
}

/**
 * Root-mean-square distance between the gradient of a batch of size B, drawn without replacement, and
 * the full gradient. Exact, from the spread of the single-example gradients:
 * sqrt( (n - B) / (B (n - 1)) * mean |g_i - g|^2 ).
 */
export function batchGradientSpread(
  examples: readonly Example[],
  params: readonly number[],
  batchSize: number,
): number {
  const n = examples.length;
  assert(batchSize >= 1 && batchSize <= n, `The batch size must be from 1 to ${n}.`);
  const full = regressionGradient(examples, params);
  const variance =
    examples.reduce((s, e) => {
      const g = regressionGradient([e], params);
      return s + (g[0] - full[0]) ** 2 + (g[1] - full[1]) ** 2;
    }, 0) / n;
  return Math.sqrt(((n - batchSize) / (batchSize * (n - 1))) * variance);
}

export interface SgdStep {
  /** Indices of the examples in this batch. */
  batch: number[];
  batchGrad: [number, number];
  /** The gradient over all examples at the same point, for comparison. */
  fullGrad: [number, number];
  epoch: number;
}
export interface SgdRun {
  points: [number, number][];
  /** Loss over all examples at each point. */
  losses: number[];
  steps: SgdStep[];
}

/**
 * Mini-batch gradient descent: shuffle the examples, take them in consecutive chunks of `batchSize`,
 * and reshuffle when they run out (one epoch). The last chunk of an epoch may be smaller.
 */
export function runRegression(
  data: RegressionData,
  {
    batchSize,
    lr,
    steps,
    start,
    seed = 0,
  }: {
    batchSize: number;
    lr: number;
    steps: number;
    start: readonly [number, number];
    seed?: number;
  },
): SgdRun {
  const n = data.examples.length;
  assert(
    Number.isInteger(batchSize) && batchSize >= 1 && batchSize <= n,
    `The batch size must be a whole number from 1 to ${n}.`,
  );
  const rng = createRng(seed);
  const indices = data.examples.map((_, i) => i);
  let order: number[] = [];
  let cursor = 0;
  let epoch = 0;
  let p: [number, number] = [start[0], start[1]];
  const run: SgdRun = { points: [p], losses: [regressionLoss(data.examples, p)], steps: [] };
  for (let t = 0; t < steps; t++) {
    if (cursor >= order.length) {
      order = batchSize === n ? indices : rng.shuffle(indices);
      cursor = 0;
      epoch++;
    }
    const batch = order.slice(cursor, cursor + batchSize);
    cursor += batchSize;
    const batchGrad = regressionGradient(
      batch.map((i) => at(data.examples, i)),
      p,
    );
    const fullGrad = regressionGradient(data.examples, p);
    p = [p[0] - lr * batchGrad[0], p[1] - lr * batchGrad[1]];
    const loss = regressionLoss(data.examples, p);
    // Too large a rate overflows eventually; stop at the last drawable point.
    if (!Number.isFinite(loss) || loss > 1e12) break;
    run.steps.push({ batch, batchGrad, fullGrad, epoch });
    run.points.push(p);
    run.losses.push(loss);
  }
  return run;
}

/**
 * Gradients of `count` independent batches drawn at one point, to show how much a single batch
 * gradient can differ from the full one.
 */
export function sampleBatchGradients(
  examples: readonly Example[],
  params: readonly number[],
  batchSize: number,
  count: number,
  seed = 0,
): [number, number][] {
  assert(batchSize >= 1 && batchSize <= examples.length, 'The batch size is out of range.');
  const rng = createRng(seed);
  return Array.from({ length: count }, () =>
    regressionGradient(rng.shuffle(examples).slice(0, batchSize), params),
  );
}
