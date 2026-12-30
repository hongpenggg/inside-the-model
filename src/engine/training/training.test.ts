import { describe, expect, it } from 'vitest';
import { numericalGradient } from '../calculus';
import { flattenParameters, forward, withParameters, type Mlp } from '../neural-network';
import { exportModelConfig, MAX_CONFIG_CHARS, parseModelConfig } from './config';
import { DATASET_KINDS, makeDataset, type DataConfig, type Points } from './datasets';
import { predictGrid } from './grid';
import {
  batchGradient,
  bestValidation,
  createTrainer,
  diagnose,
  epochOrder,
  evaluate,
  initNetwork,
  trainEpoch,
  weightMask,
  type TrainerConfig,
  type TrainerState,
} from './trainer';

const data: DataConfig = {
  dataset: 'xor',
  points: 200,
  noise: 0.1,
  seed: 7,
  validationFraction: 0.25,
};
const base: TrainerConfig = {
  data,
  hidden: [4],
  activation: 'tanh',
  optimizer: 'adam',
  learningRate: 0.03,
  batchSize: 16,
  weightDecay: 0,
  seed: 1,
};

function train(config: TrainerConfig, epochs: number) {
  const set = makeDataset(config.data);
  let state = createTrainer(config, set);
  for (let e = 0; e < epochs; e++) state = trainEpoch(state, set, config);
  return state;
}
const last = (s: TrainerState) => s.history.at(-1)!;

/** A fixed 2-3-1 network and four points, computed independently with NumPy. */
const mlp: Mlp = {
  sizes: [2, 3, 1],
  hidden: 'tanh',
  output: 'identity',
  layers: [
    {
      weights: [
        [0.5, -1],
        [1.5, 0.25],
        [-0.75, 0.5],
      ],
      bias: [0.1, -0.2, 0.3],
    },
    { weights: [[1, -0.5, 2]], bias: [-0.4] },
  ],
};
const points: Points = {
  x: [
    [0.5, 0.5],
    [-1, 0.25],
    [0.75, -0.5],
    [-0.25, -1],
  ],
  y: [0, 1, 1, 0],
};
const numpyGrad = [
  0.0103574861, 0.0031139669, 0.0289780743, 0.0052004779, -0.161085329, -0.1088220311, 0.0457472462,
  -0.0212704332, 0.1969028706, 0.0099965709, -0.1191067701, 0.048902061, 0.0202480036,
];
const close = (a: readonly number[], b: readonly number[], digits = 8) => {
  expect(a).toHaveLength(b.length);
  a.forEach((v, i) => expect(v, `entry ${i}`).toBeCloseTo(b[i]!, digits));
};

describe('loss and gradient', () => {
  it('matches NumPy', () => {
    expect(evaluate(mlp, points).loss).toBeCloseTo(0.7726796845907585, 12);
    expect(evaluate(mlp, points).accuracy).toBe(0.5);
    close(
      forward(mlp, points.x).output.map((r) => r[0]!),
      [-0.4965443462, 1.1436280787, -0.9249066772, 0.6647856361],
    );
    close(batchGradient(mlp, points), numpyGrad);
  });

  it('matches finite differences end to end on a deeper network', () => {
    for (const activation of ['tanh', 'gelu', 'silu', 'sigmoid'] as const) {
      const net = initNetwork({ ...base, hidden: [5, 3, 4], activation });
      const set = makeDataset({ ...data, points: 24 }).train;
      const numeric = numericalGradient(
        (p) => evaluate(withParameters(net, p), set).loss,
        flattenParameters(net.layers),
      );
      close(batchGradient(net, set), numeric, 6);
    }
  });

  it('takes a full-batch SGD step with L2 decay on weights only, as NumPy does', () => {
    const config: TrainerConfig = {
      ...base,
      hidden: [3],
      optimizer: 'sgd',
      learningRate: 0.5,
      weightDecay: 0.1,
      batchSize: 4,
    };
    const set = { train: points, validation: points };
    const next = trainEpoch(createTrainer(config, set, mlp), set, config);
    close(
      flattenParameters(next.mlp.layers),
      [
        0.469821257, -0.9515569834, 1.4105109628, 0.2348997611, -0.6319573355, 0.5294110155,
        0.0771263769, -0.1893647834, 0.2015485647, 0.9450017146, -0.415446615, 1.8755489695,
        -0.4101240018,
      ],
    );
    expect(weightMask(mlp).filter(Boolean)).toHaveLength(9);
  });
});

describe('datasets', () => {
  it('are reproducible, balanced and split as asked', () => {
    for (const dataset of DATASET_KINDS) {
      const a = makeDataset({ ...data, dataset });
      expect(makeDataset({ ...data, dataset })).toEqual(a);
      expect(a.train.x).toHaveLength(150);
      expect(a.validation.x).toHaveLength(50);
      expect([...a.train.y, ...a.validation.y].filter((y) => y === 1)).toHaveLength(100);
    }
    expect(makeDataset({ ...data, seed: 8 })).not.toEqual(makeDataset(data));
  });
  it('labels clean points by the stated rule', () => {
    const clean = (dataset: DataConfig['dataset']) =>
      makeDataset({ ...data, dataset, noise: 0 }).train;
    const xor = clean('xor');
    xor.x.forEach(([a, b], i) => expect(xor.y[i]).toBe(a * b < 0 ? 1 : 0));
    const linear = clean('linear');
    linear.x.forEach(([a, b], i) => expect(linear.y[i]).toBe(0.8 * a + 0.6 * b > 0 ? 1 : 0));
    const circles = clean('circles');
    circles.x.forEach(([a, b], i) => expect(circles.y[i]).toBe(Math.hypot(a, b) < 0.7 ? 1 : 0));
  });
  it('rejects impossible settings', () => {
    expect(() => makeDataset({ ...data, points: 3 })).toThrow(/10 to 1000/);
    expect(() => makeDataset({ ...data, noise: 2 })).toThrow(/Noise/);
  });
});

describe('training', () => {
  const reach = (config: Partial<TrainerConfig>, set: Partial<DataConfig>, epochs: number) =>
    last(train({ ...base, ...config, data: { ...data, ...set } }, epochs));

  it.each([
    ['linear', [], 50, 0.97],
    ['xor', [4], 50, 0.97],
    ['circles', [6], 100, 0.97],
    ['moons', [6], 50, 0.85],
    ['spirals', [8, 8], 200, 0.95],
  ] as const)('learns %s', (dataset, hidden, epochs, accuracy) => {
    const r = reach(
      { hidden: [...hidden] },
      { dataset, noise: dataset === 'spirals' ? 0.03 : 0.1 },
      epochs,
    );
    expect(r.validation.accuracy).toBeGreaterThanOrEqual(accuracy);
    expect(r.train.accuracy).toBeGreaterThanOrEqual(accuracy - 0.02);
  });

  it('cannot separate XOR or circles with a linear model', () => {
    for (const dataset of ['xor', 'circles'] as const)
      for (const seed of [1, 2, 3]) {
        const config = { ...base, hidden: [], seed, data: { ...data, dataset } };
        for (const r of train(config, 100).history) {
          expect(r.train.accuracy).toBeLessThanOrEqual(0.75);
          expect(r.validation.accuracy).toBeLessThanOrEqual(0.75);
        }
      }
  });

  it('is deterministic for equal seeds and differs otherwise', () => {
    expect(train(base, 5)).toEqual(train(base, 5));
    expect(train({ ...base, seed: 2 }, 5).mlp).not.toEqual(train(base, 5).mlp);
    expect(epochOrder(1, 0, 20)).not.toEqual(epochOrder(1, 1, 20));
    expect([...epochOrder(1, 3, 20)].sort((a, b) => a - b)).toEqual([...Array(20).keys()]);
  });

  it('does not change the state passed in', () => {
    const set = makeDataset(data);
    const state = createTrainer(base, set);
    const copy = structuredClone(state);
    trainEpoch(state, set, base);
    expect(state).toEqual(copy);
  });

  it('reports divergence and keeps the last finite network', () => {
    const config: TrainerConfig = {
      ...base,
      activation: 'relu',
      optimizer: 'sgd',
      learningRate: 1e300,
    };
    const set = makeDataset(data);
    const start = createTrainer(config, set);
    const after = trainEpoch(start, set, config);
    expect(after.status).toBe('diverged');
    expect(after.message).toMatch(/learning rate/);
    expect(after.mlp).toBe(start.mlp);
    expect(after.epoch).toBe(0);
    expect(trainEpoch(after, set, config)).toBe(after);
  });

  it('notices a learning rate that is too high', () => {
    const config: TrainerConfig = {
      ...base,
      hidden: [6],
      optimizer: 'sgd',
      learningRate: 20,
      data: { ...data, dataset: 'circles' },
    };
    const s = train(config, 20);
    expect(last(s).train.loss).toBeGreaterThan(2);
    expect(diagnose(s.history)).toBe('worse-than-start');
    // The remedy the lesson suggests.
    expect(last(train({ ...config, learningRate: 0.3 }, 100)).train.accuracy).toBeGreaterThan(0.95);
  });

  it('is helped by a little weight decay and flattened by too much', () => {
    const config: TrainerConfig = {
      ...base,
      hidden: [8, 8, 8],
      seed: 3,
      data: { dataset: 'moons', points: 40, noise: 0.35, seed: 7, validationFraction: 0.5 },
    };
    const some = last(train({ ...config, weightDecay: 0.03 }, 400));
    expect(some.validation.loss).toBeCloseTo(0.24, 2);
    expect(some.validation.accuracy).toBe(0.95);
    const much = last(train({ ...config, weightDecay: 0.1 }, 400));
    expect(much.train.loss).toBeCloseTo(0.69, 2);
  });

  it('overfits a few noisy points, and early stopping finds the better epoch', () => {
    const config: TrainerConfig = {
      ...base,
      hidden: [8, 8, 8],
      seed: 3,
      data: { dataset: 'moons', points: 40, noise: 0.35, seed: 7, validationFraction: 0.5 },
    };
    const s = train(config, 400);
    const best = bestValidation(s.history);
    expect(best.epoch).toBe(47);
    expect(best.validation.loss).toBeCloseTo(0.17, 2);
    expect(last(s).train.accuracy).toBe(1);
    expect(last(s).validation.accuracy).toBe(0.7);
    expect(last(s).validation.loss).toBeCloseTo(1.7, 1);
    expect(diagnose(s.history)).toBe('overfitting');
    expect(diagnose(train(base, 50).history)).toBeNull();
  });
});

describe('predictGrid', () => {
  it('agrees with the forward pass, for the output and for a unit', () => {
    const net = initNetwork({ ...base, hidden: [3, 2] });
    const spec = { xDomain: [-1, 1], yDomain: [-2, 2], nx: 3, ny: 5 } as const;
    const trace = forward(net, [[1, -1]]);
    // x index 2, y index 1.
    const at = 1 * 3 + 2;
    const z = trace.output[0]![0]!;
    expect(predictGrid(net, spec)[at]).toBeCloseTo(1 / (1 + Math.exp(-z)), 6);
    expect(predictGrid(net, spec, { layer: 2, unit: 1 })[at]).toBeCloseTo(
      trace.layers[1]!.a[0]![1]!,
      6,
    );
    expect(() => predictGrid(net, spec, { layer: 2, unit: 5 })).toThrow(/not in the network/);
  });
});

interface Draft {
  version: number;
  model?: { hidden: unknown; activation: unknown };
  training: { learningRate: unknown };
  data: { points: unknown };
  weights: { weights: number[][]; bias: unknown }[];
}

describe('configuration JSON', () => {
  const trained = train({ ...base, hidden: [3, 2] }, 3);
  const config = { ...base, hidden: [3, 2] };
  const errorsFor = (edit: (o: Draft) => void) => {
    const o = JSON.parse(exportModelConfig(config, trained.mlp));
    edit(o);
    const r = parseModelConfig(JSON.stringify(o));
    return r.ok ? '' : r.errors.join(' ');
  };

  it('round-trips with and without weights', () => {
    expect(parseModelConfig(exportModelConfig(config))).toEqual({ ok: true, config });
    const r = parseModelConfig(exportModelConfig(config, trained.mlp));
    expect(r).toEqual({ ok: true, config, mlp: trained.mlp });
  });

  it('explains every kind of bad input without throwing', () => {
    const text = (t: string) => {
      const r = parseModelConfig(t);
      return r.ok ? '' : r.errors.join(' ');
    };
    expect(text('')).toMatch(/Paste or choose/);
    expect(text('{oops')).toMatch(/not valid JSON/);
    expect(text('[1]')).toMatch(/not a network configuration/);
    expect(text('x'.repeat(MAX_CONFIG_CHARS + 1))).toMatch(/at most/);
    expect(errorsFor((o) => (o.version = 2))).toMatch(/version 2/);
    expect(errorsFor((o) => delete o.model)).toMatch(/"model" section is missing/);
    expect(errorsFor((o) => (o.model!.hidden = [9]))).toMatch(/model\.hidden/);
    expect(errorsFor((o) => (o.model!.hidden = [1, 1, 1, 1, 1]))).toMatch(/at most 4/);
    expect(errorsFor((o) => (o.model!.activation = 'swishh'))).toMatch(/activation must be one of/);
    expect(errorsFor((o) => (o.training.learningRate = 'fast'))).toMatch(/learningRate/);
    expect(errorsFor((o) => (o.data.points = 1e9))).toMatch(/data\.points/);
    expect(errorsFor((o) => o.weights.pop())).toMatch(/3 layers/);
    expect(errorsFor((o) => o.weights[0]!.weights[0]!.push(1))).toMatch(/3×2 weight matrix/);
    expect(errorsFor((o) => (o.weights[2]!.bias = [null]))).toMatch(/1 finite bias value\./);
    // 1e999 is valid JSON syntax and parses to Infinity.
    const overflow = exportModelConfig(config).replace(
      /"learningRate": [\d.]+/,
      '"learningRate": 1e999',
    );
    expect(text(overflow)).toMatch(/learningRate/);
  });
});
