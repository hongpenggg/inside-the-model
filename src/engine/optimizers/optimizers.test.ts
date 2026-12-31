import { describe, expect, it } from 'vitest';
import { numericalGradient, surfaces } from '../calculus';
import {
  batchGradientSpread,
  clipByNorm,
  createOptimizer,
  curves,
  gradientFlow,
  learningRate,
  makeRegressionData,
  regressionGradient,
  regressionLoss,
  regressionOptimum,
  runRegression,
  runTrajectory,
  sampleBatchGradients,
  stepsToReach,
  surfaceObjective,
  type OptimizerConfig,
  type Schedule,
} from '.';

const close = (got: readonly number[], want: readonly number[], digits = 6) => {
  expect(got).toHaveLength(want.length);
  want.forEach((w, i) => expect(got[i]).toBeCloseTo(w, digits));
};

/** Start at [1, 2] and feed the gradients [2, -4] then [1, 1]. */
function twoSteps(config: OptimizerConfig) {
  const opt = createOptimizer(config);
  const first = opt.step([1, 2], [2, -4], opt.init([1, 2]));
  return [first, opt.step(first.params, [1, 1], first.state)] as const;
}

describe('hand-calculated steps at learning rate 0.1', () => {
  it('gradient descent', () => {
    const [a, b] = twoSteps({ kind: 'sgd', lr: 0.1 });
    close(a.params, [0.8, 2.4]);
    close(b.params, [0.7, 2.3]);
  });
  it('momentum: v = 0.9 v + g', () => {
    const [a, b] = twoSteps({ kind: 'momentum', lr: 0.1 });
    close(a.params, [0.8, 2.4]);
    close(b.detail.velocity!, [2.8, -2.6]);
    close(b.params, [0.52, 2.66]);
  });
  it('RMSProp: divides by the root of the running mean square', () => {
    const [a, b] = twoSteps({ kind: 'rmsprop', lr: 0.1 });
    close(a.detail.v!, [0.4, 1.6]);
    close(a.params, [1 - 0.2 / Math.sqrt(0.4), 2 + 0.4 / Math.sqrt(1.6)]);
    close(b.detail.v!, [0.46, 1.54]);
    close(b.params, [0.53633, 2.235646], 5);
  });
  it('Adam: bias correction makes the first step lr long in every coordinate', () => {
    const [a, b] = twoSteps({ kind: 'adam', lr: 0.1 });
    close(a.detail.mHat!, [2, -4]);
    close(a.detail.vHat!, [4, 16]);
    close(a.params, [0.9, 2.1]);
    close(b.detail.mHat!, [0.28 / 0.19, -0.26 / 0.19]);
    close(b.detail.vHat!, [0.004996 / 0.001999, 0.016984 / 0.001999]);
    close(b.params, [0.806783, 2.146947], 5);
  });
  it('AdamW shrinks the weights by lr * weightDecay outside the adaptive step', () => {
    const [a] = twoSteps({ kind: 'adamw', lr: 0.1, weightDecay: 0.1 });
    close(a.detail.decay, [-0.01, -0.02]);
    close(a.params, [0.89, 2.08]);
  });
  it('Adam with an L2 penalty loses the decay in the normalisation', () => {
    const [a] = twoSteps({ kind: 'adam', lr: 0.1, weightDecay: 0.1 });
    close(a.detail.effectiveGrad, [2.1, -3.8]);
    // The first Adam step only keeps the sign, so it lands where no decay would.
    close(a.params, [0.9, 2.1]);
  });
  it('a decay mask leaves chosen entries alone', () => {
    const [a] = twoSteps({ kind: 'adamw', lr: 0.1, weightDecay: 0.1, decayMask: [true, false] });
    close(a.params, [0.89, 2.1]);
  });
  it('does not modify its arguments and keeps a serialisable state', () => {
    const opt = createOptimizer({ kind: 'adam', lr: 0.1 });
    const p = [1, 2];
    const state = opt.init(p);
    const r = opt.step(p, [1, 1], state);
    expect(p).toEqual([1, 2]);
    expect(state).toEqual({ t: 0, m: [0, 0], v: [0, 0] });
    expect(JSON.parse(JSON.stringify(r.state))).toEqual(r.state);
    expect(() => opt.step(p, [1], state)).toThrow(/entries/);
  });
});

describe('50 steps against an independent NumPy implementation', () => {
  // f(p) = 0.5 p'Ap with A = [[3, 0.5], [0.5, 0.4]], from [2, -3], lr 0.05.
  const objective = {
    f: ([x = 0, y = 0]: readonly number[]) => 1.5 * x * x + 0.5 * x * y + 0.2 * y * y,
    gradient: ([x = 0, y = 0]: readonly number[]) => [3 * x + 0.5 * y, 0.5 * x + 0.4 * y],
  };
  it.each<[OptimizerConfig['kind'], number, number[]]>([
    ['sgd', 0, [0.27941398197046446, -1.5030856788000582]],
    ['momentum', 0, [0.05007489825780045, -0.16045550591404126]],
    ['rmsprop', 0, [0.09152347483255681, -0.29408934000867015]],
    ['adam', 0, [0.17057383813138335, -0.5084644419503828]],
    ['adam', 0.1, [0.17759021438873232, -0.6355224870874172]],
    ['adamw', 0.1, [0.07120708932772399, -0.23506225378087198]],
    ['sgd', 0.1, [0.21661075630876464, -1.1652963928813282]],
    ['momentum', 0.1, [0.02970506730599532, -0.23934384991597088]],
    ['rmsprop', 0.1, [0.10445001313996626, -0.38846372498038534]],
  ])('%s with weight decay %s', (kind, weightDecay, want) => {
    const run = runTrajectory({
      objective,
      start: [2, -3],
      optimizer: { kind, lr: 0.05, weightDecay },
      steps: 50,
      tolerance: 0,
    });
    close(run.points.at(-1)!, want, 9);
  });
});

describe('trajectory status', () => {
  const bowl = surfaceObjective(surfaces.find((s) => s.id === 'bowl')!);
  const run = (lr: number, steps = 200) =>
    runTrajectory({ objective: bowl, start: [2, 1.5], optimizer: { kind: 'sgd', lr }, steps });

  it('converges below 2/L = 1 on the bowl and says when', () => {
    const r = run(0.1);
    close(r.points[1]!, [1.6, 1.2]);
    expect(r.status.kind).toBe('converged');
    // |gradient| = 5 * 0.8^n first drops below 1e-3 at n = 39.
    expect(r.status).toEqual({ kind: 'converged', step: 39 });
  });
  it('bounces for ever at exactly 2/L', () => {
    const r = run(1, 20);
    expect(r.status.kind).toBe('running');
    close(r.points[1]!, [-2, -1.5]);
    close(r.points[2]!, [2, 1.5]);
  });
  it('reports divergence above 2/L with the step and reason', () => {
    const r = run(1.3);
    expect(r.status).toEqual({
      kind: 'diverged',
      step: 28,
      reason: 'a parameter passed one million in size',
    });
    expect(r.points.flat().every(Number.isFinite)).toBe(true);
  });
  it('stops on overflow without drawing non-finite points', () => {
    const r = runTrajectory({
      objective: bowl,
      start: [2, 1.5],
      optimizer: { kind: 'sgd', lr: 1e308 },
      steps: 5,
    });
    expect(r.status.kind).toBe('diverged');
    expect(r.points).toHaveLength(1);
  });
  it('is already converged at a stationary start, saddle included', () => {
    const saddle = surfaceObjective(surfaces.find((s) => s.id === 'saddle')!);
    const r = runTrajectory({
      objective: saddle,
      start: [0, 0],
      optimizer: { kind: 'sgd', lr: 0.1 },
      steps: 10,
    });
    expect(r.status).toEqual({ kind: 'converged', step: 0 });
  });
  it('is reproducible with noise and records spikes and clipping', () => {
    const go = () =>
      runTrajectory({
        objective: bowl,
        start: [2, 1.5],
        optimizer: { kind: 'sgd', lr: 0.1 },
        steps: 10,
        noise: 0.5,
        seed: 7,
        spike: { every: 5, factor: 20 },
        clip: 3,
      });
    const r = go();
    expect(r).toEqual(go());
    expect(r.steps.filter((s) => s.spiked)).toHaveLength(2);
    const spike = r.steps[4]!;
    expect(spike.clipped).toBe(true);
    expect(Math.hypot(...spike.usedGrad)).toBeCloseTo(3, 9);
  });
  it('counts steps to a target loss', () => {
    // loss = 6.25 * 0.64^n, first at or below 0.01 when n = 15.
    expect(stepsToReach(run(0.1).losses, 0.01)).toBe(15);
    expect(stepsToReach([3, 2], 1)).toBeNull();
  });
});

describe('schedules and clipping', () => {
  const rates = (s: Schedule, ts: number[]) => ts.map((t) => learningRate(s, t, 1));
  it('matches hand values', () => {
    close(rates({ kind: 'constant' }, [0, 50]), [1, 1]);
    close(rates({ kind: 'step', every: 10, factor: 0.5 }, [0, 9, 10, 25]), [1, 1, 0.5, 0.25]);
    close(rates({ kind: 'cosine', total: 100 }, [0, 25, 50, 100, 150]), [
      1,
      0.5 * (1 + Math.SQRT1_2),
      0.5,
      0,
      0,
    ]);
    close(
      rates({ kind: 'warmup-cosine', warmup: 4, total: 12, floor: 0.2 }, [0, 3, 4, 8, 12]),
      [0.25, 1, 1, 0.6, 0.2],
    );
  });
  it('clips by norm and keeps the direction', () => {
    const c = clipByNorm([3, 4], 1);
    expect(c.clipped).toBe(true);
    close(c.grad, [0.6, 0.8]);
    expect(clipByNorm([3, 4], 10)).toMatchObject({ clipped: false, grad: [3, 4] });
  });
});

describe('gradients of the objectives', () => {
  it('match central differences', () => {
    for (const c of curves)
      for (const x of [-1.7, 0.3, 2])
        expect(c.derivative(x)).toBeCloseTo(numericalGradient(([v = 0]) => c.f(v), [x])[0]!, 5);
    for (const c of curves)
      for (const m of c.minima) expect(Math.abs(c.derivative(m))).toBeLessThan(1e-3);
    const { examples } = makeRegressionData({ seed: 3 });
    const p = [0.4, 0.7];
    close(
      regressionGradient(examples, p),
      numericalGradient((v) => regressionLoss(examples, v), p),
      5,
    );
  });
});

describe('regression batches', () => {
  const data = makeRegressionData({ n: 6, seed: 5 });
  const at0: [number, number] = [0, 0];
  it('has zero gradient at the least-squares solution', () => {
    close(regressionGradient(data.examples, regressionOptimum(data.examples)), [0, 0], 10);
  });
  it('gives the exact spread of batch gradients, checked by listing every batch', () => {
    const full = regressionGradient(data.examples, at0);
    const squares: number[] = [];
    for (let i = 0; i < 6; i++)
      for (let j = i + 1; j < 6; j++) {
        const g = regressionGradient([data.examples[i]!, data.examples[j]!], at0);
        squares.push((g[0] - full[0]) ** 2 + (g[1] - full[1]) ** 2);
      }
    const rms = Math.sqrt(squares.reduce((a, b) => a + b, 0) / squares.length);
    expect(batchGradientSpread(data.examples, at0, 2)).toBeCloseTo(rms, 10);
    expect(batchGradientSpread(data.examples, at0, 6)).toBe(0);
  });
  it('samples batch gradients whose spread approaches the exact value', () => {
    const gs = sampleBatchGradients(data.examples, at0, 2, 4000, 9);
    const full = regressionGradient(data.examples, at0);
    const rms = Math.sqrt(
      gs.reduce((s, g) => s + (g[0] - full[0]) ** 2 + (g[1] - full[1]) ** 2, 0) / gs.length,
    );
    expect(rms / batchGradientSpread(data.examples, at0, 2)).toBeCloseTo(1, 1);
  });
  it('uses every example once per epoch and the full gradient for a full batch', () => {
    const r = runRegression(data, { batchSize: 4, lr: 0.1, steps: 4, start: at0 });
    expect([...r.steps[0]!.batch, ...r.steps[1]!.batch].sort()).toEqual([0, 1, 2, 3, 4, 5]);
    expect(r.steps.map((s) => s.epoch)).toEqual([1, 1, 2, 2]);
    const full = runRegression(data, { batchSize: 6, lr: 0.1, steps: 3, start: at0 });
    for (const s of full.steps) close(s.batchGrad, s.fullGrad, 12);
  });
});

describe('gradient flow', () => {
  const flow = (activation: 'linear' | 'sigmoid' | 'relu' | 'tanh', scale: number) =>
    gradientFlow({ depth: 30, activation, scale, seed: 1 });

  it('vanishes through sigmoids and explodes through large linear weights', () => {
    expect(flow('sigmoid', 1).overall).toBeLessThan(1e-12);
    expect(flow('linear', 3).overall).toBeGreaterThan(1e8);
  });
  it('multiplies the per-layer factors into the overall change', () => {
    const r = flow('tanh', 1.2);
    expect(r.layers.reduce((a, l) => a * l.factor, 1) / r.overall).toBeCloseTo(1, 9);
  });
  it('is an exact backward product: one linear unit gives w to the depth', () => {
    const r = gradientFlow({ depth: 3, activation: 'linear', scale: 2, width: 1, seed: 4 });
    const [a, b, c] = r.layers.map((l) => l.factor);
    expect(r.overall).toBeCloseTo(a! * b! * c!, 12);
    expect(r.layers[2]!.gradNorm).toBeCloseTo(c!, 12);
  });
  it('allows sigmoid slopes of at most 0.25', () => {
    for (const l of flow('sigmoid', 1).layers) expect(l.meanSlope).toBeLessThanOrEqual(0.25);
  });
});
