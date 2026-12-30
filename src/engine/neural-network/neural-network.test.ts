import { describe, expect, it } from 'vitest';
import { add, mul, sub, scale, tanh, value, backward as autodiffBackward } from '../autodiff';
import { activationIds } from '../activations';
import { numericalGradient } from '../calculus';
import { createRng } from '../core/random';
import { denseForward, denseForwardBatch } from './dense';
import { initDense, initStd } from './init';
import {
  backward,
  countParameters,
  flattenParameters,
  forward,
  initMlp,
  sgdStep,
  withParameters,
  type Mlp,
} from './mlp';

const layer = {
  weights: [
    [1, -2],
    [0.5, 0.5],
  ],
  bias: [0.5, -1],
};

describe('dense layer', () => {
  it('computes z = Wx + b term by term', () => {
    const r = denseForward(layer, [3, 1], { activation: 'relu' });
    expect(r.z).toEqual([1.5, 1]);
    expect(r.a).toEqual([1.5, 1]);
    expect(r.neurons[0]?.terms.map((t) => t.product)).toEqual([3, -2]);
    expect(r.neurons[0]?.weightedSum).toBe(1);
  });

  it('gives the same result in a batch, one example per row', () => {
    const X = [
      [3, 1],
      [-1, 4],
    ];
    const batch = denseForwardBatch(layer, X, { activation: 'tanh' });
    X.forEach((x, n) =>
      expect(batch.a[n]).toEqual(denseForward(layer, x, { activation: 'tanh' }).a),
    );
  });

  it('explains shape errors and does not mutate', () => {
    const copy = JSON.stringify(layer);
    expect(() => denseForward(layer, [1, 2, 3], { activation: 'relu' })).toThrow(/2 inputs/);
    expect(() =>
      denseForward({ weights: [[1]], bias: [0, 0] }, [1], { activation: 'relu' }),
    ).toThrow(/one bias/);
    denseForward(layer, [1, 2], { activation: 'relu' });
    expect(JSON.stringify(layer)).toBe(copy);
  });
});

describe('initialisation', () => {
  it('uses He and Xavier spreads', () => {
    expect(initStd('he', 8, 4)).toBeCloseTo(0.5, 12);
    expect(initStd('xavier', 5, 3)).toBeCloseTo(0.5, 12);
    const d = initDense(200, 200, 'he', createRng(1));
    const w = d.weights.flat();
    const rms = Math.sqrt(w.reduce((s, x) => s + x * x, 0) / w.length);
    expect(rms).toBeCloseTo(0.1, 2);
    expect(d.bias.every((b) => b === 0)).toBe(true);
  });

  it('is reproducible and JSON-serialisable', () => {
    const options = { sizes: [2, 5, 3, 1], activation: 'relu', seed: 7 } as const;
    const a = initMlp(options);
    expect(JSON.parse(JSON.stringify(a))).toEqual(a);
    expect(initMlp(options)).toEqual(a);
    expect(initMlp({ ...options, seed: 8 })).not.toEqual(a);
    expect(countParameters(a)).toBe(2 * 5 + 5 + 5 * 3 + 3 + 3 + 1);
  });
});

// The same small network computed with NumPy.
const reference: Mlp = {
  sizes: [2, 3, 2],
  hidden: 'tanh',
  output: 'identity',
  layers: [
    {
      weights: [
        [0.1, -0.2],
        [0.4, 0.3],
        [-0.5, 0.2],
      ],
      bias: [0.1, -0.1, 0.05],
    },
    {
      weights: [
        [0.2, -0.3, 0.5],
        [-0.4, 0.1, 0.3],
      ],
      bias: [0, 0.2],
    },
  ],
};
const X = [
  [1, 2],
  [-1, 0.5],
];
const Y = [
  [1, 0],
  [0, 1],
];
const squared = (mlp: Mlp, x: number[][], y: number[][]) =>
  forward(mlp, x).output.reduce(
    (s, row, n) => s + row.reduce((t, o, j) => t + 0.5 * (o - y[n]![j]!) ** 2, 0),
    0,
  ) / x.length;
const residual = (out: number[][], y: number[][]) =>
  out.map((row, n) => row.map((o, j) => o - y[n]![j]!));
const close = (a: number[], b: number[], digits: number) => {
  expect(a).toHaveLength(b.length);
  a.forEach((v, i) => expect(v).toBeCloseTo(b[i]!, digits));
};

describe('MLP forward and backward', () => {
  it('matches NumPy', () => {
    const trace = forward(reference, X);
    close(
      trace.output.flat(),
      [-0.279343612584, 0.335592402623, 0.366814047418, 0.377730633242],
      11,
    );
    const g = backward(reference, trace, { dOutput: residual(trace.output, Y) });
    close(
      g.layers[1]!.weights.flat(),
      [
        0.107975617352, -0.51988918991, 0.136805250972, -0.002108659016, 0.22485016011,
        -0.186249179437,
      ],
      11,
    );
    close(g.layers[1]!.bias, [-0.456264782583, -0.143338482068], 11);
    close(
      g.layers[0]!.weights.flat(),
      [
        -0.34698877201, -0.295141026253, 0.177999944435, 0.165026229611, -0.267722475708,
        -0.538199815799,
      ],
      11,
    );
    close(g.layers[0]!.bias, [-0.027919557796, 0.025221017028, -0.269926367214], 11);
    close(g.dInput.flat(), [0.312621973066, 0.028418185816, -0.028102703789, -0.110088299366], 11);
  });

  it('matches finite differences for every activation', () => {
    for (const activation of activationIds) {
      const mlp = initMlp({
        sizes: [3, 4, 3, 2],
        activation,
        outputActivation: 'sigmoid',
        seed: 3,
      });
      const rng = createRng(11);
      const x = [0, 1, 2, 3, 4].map(() => [rng.normal(), rng.normal(), rng.normal()]);
      const y = x.map(() => [rng.next(), rng.next()]);
      const trace = forward(mlp, x);
      const g = backward(mlp, trace, { dOutput: residual(trace.output, y) });
      const numeric = numericalGradient(
        (p) => squared(withParameters(mlp, p), x, y),
        flattenParameters(mlp.layers),
      );
      close(flattenParameters(g.layers), numeric, 7);
    }
  });

  it('accepts the gradient with respect to z', () => {
    const mlp = initMlp({ sizes: [2, 3, 1], activation: 'tanh', seed: 5 });
    const trace = forward(mlp, X);
    const d = [[1], [-2]];
    expect(backward(mlp, trace, { dZ: d })).toEqual(backward(mlp, trace, { dOutput: d }));
  });

  it('agrees with the scalar autodiff engine', () => {
    // One input, one tanh hidden unit, one linear output, one example.
    const mlp: Mlp = {
      sizes: [1, 1, 1],
      hidden: 'tanh',
      output: 'identity',
      layers: [
        { weights: [[0.7]], bias: [-0.3] },
        { weights: [[1.5]], bias: [0.2] },
      ],
    };
    const trace = forward(mlp, [[2]]);
    const g = backward(mlp, trace, { dOutput: [[trace.output[0]![0]! - 1]] });
    const [w1, b1, w2, b2] = [0.7, -0.3, 1.5, 0.2].map((v) => value(v));
    const h = tanh(add(mul(w1!, value(2)), b1!));
    const e = sub(add(mul(w2!, h), b2!), value(1));
    autodiffBackward(scale(mul(e, e), 0.5));
    close(
      flattenParameters(g.layers),
      [w1, b1, w2, b2].map((v) => v!.grad),
      12,
    );
  });

  it('takes a step that lowers the loss, without mutating', () => {
    const before = JSON.stringify(reference);
    const trace = forward(reference, X);
    const g = backward(reference, trace, { dOutput: residual(trace.output, Y) });
    expect(squared(sgdStep(reference, g, 0.1), X, Y)).toBeLessThan(squared(reference, X, Y));
    expect(JSON.stringify(reference)).toBe(before);
    expect(X).toEqual([
      [1, 2],
      [-1, 0.5],
    ]);
  });

  it('explains bad shapes', () => {
    const trace = forward(reference, X);
    expect(() => backward(reference, trace, { dOutput: [[1, 1]] })).toThrow(/\[2, 2\]/);
    expect(() => forward(reference, [[1, 2, 3]])).toThrow(/2 inputs/);
  });
});
