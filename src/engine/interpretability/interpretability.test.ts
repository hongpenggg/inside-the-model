import { describe, expect, it } from 'vitest';
import { numericalGradient } from '../calculus';
import { sigmoid } from '../core/numeric';
import { forward, type Mlp } from '../neural-network';
import {
  ablate,
  ablatedGrid,
  ablatedLogits,
  ascend,
  captureActivations,
  classHistogram,
  coActivation,
  correlationMatrix,
  duplicateUnit,
  gradientTimesInput,
  hiddenUnits,
  integratedGradients,
  makeRuleData,
  nearestDistance,
  occlusion,
  outputModel,
  pearson,
  project,
  randomStarts,
  rankUnits,
  redundantPairModel,
  replacements,
  ruleGradient,
  ruleScore,
  shiftRange,
  shiftWeights,
  tokenEffects,
  topExamples,
  toyModel,
  unchangedDirection,
  unitModel,
  unitValues,
  untrainedAttention,
  weightedSum,
  type ScalarModel,
} from '.';

/** A 2-2-1 tanh network small enough to follow by hand. */
const hand: Mlp = {
  sizes: [2, 2, 1],
  hidden: 'tanh',
  output: 'identity',
  layers: [
    {
      weights: [
        [1, 0],
        [0, 1],
      ],
      bias: [0, 0],
    },
    { weights: [[2, -1]], bias: [0.5] },
  ],
};

describe('toy models', () => {
  it('rebuild exactly from a seed and learn their rule', () => {
    const a = toyModel('rule');
    const b = toyModel('rule', 1);
    expect(b).toBe(a);
    for (const id of ['rule', 'plane', 'plane-relu'] as const) {
      const m = toyModel(id);
      const logits = ablatedLogits(m.mlp, m.test.x);
      const right = logits.filter((z, i) => Number(z >= 0) === m.test.y[i]).length;
      expect(right / logits.length).toBeGreaterThan(0.95);
    }
  });

  it('labels the five-input data by the stated rule, with shadow correlated but unused', () => {
    const data = makeRuleData(400, 11);
    expect(data.y).toEqual(data.x.map((x) => Number(x[0]! + 2 * x[1]! * x[2]! > 0)));
    expect(ruleScore([0.5, -1, 0.5, 9, 9])).toBe(-0.5);
    const column = (i: number) => data.x.map((r) => r[i]!);
    expect(pearson(column(0), column(3))!).toBeGreaterThan(0.85);
    expect(Math.abs(pearson(column(4), data.y)!)).toBeLessThan(0.1);
  });
});

describe('capture and statistics', () => {
  it('records each layer for each example', () => {
    const c = captureActivations(hand, [[1, -2]]);
    expect(c[0]).toEqual([[1, -2]]);
    expect(c[1]![0]![0]).toBeCloseTo(Math.tanh(1), 12);
    expect(c[2]![0]![0]).toBeCloseTo(2 * Math.tanh(1) - Math.tanh(-2) + 0.5, 12);
    expect(unitValues(c, { layer: 1, unit: 1 })[0]).toBeCloseTo(Math.tanh(-2), 12);
    expect(hiddenUnits(hand)).toEqual([
      { layer: 1, unit: 0 },
      { layer: 1, unit: 1 },
    ]);
  });

  it('finds the strongest examples', () => {
    expect(topExamples([1, 5, 3, 5], 2)).toEqual([
      { index: 1, value: 5 },
      { index: 3, value: 5 },
    ]);
    expect(topExamples([1, 5, 3], 1, 'lowest')).toEqual([{ index: 0, value: 1 }]);
  });

  it('computes Pearson correlation and leaves it undefined for a constant unit', () => {
    expect(pearson([1, 2, 3], [2, 4, 6])).toBeCloseTo(1, 12);
    expect(pearson([1, 2, 3], [3, 2, 1])).toBeCloseTo(-1, 12);
    // Deviations (-1, 0, 1) and (-1/3, 2/3, -1/3): the products cancel.
    expect(pearson([1, 2, 3], [1, 2, 1])).toBeCloseTo(0, 12);
    expect(pearson([1, 2, 3], [4, 4, 4])).toBeNull();
    expect(
      correlationMatrix([
        [1, 2],
        [0, 0],
      ])[0]![1],
    ).toBeNaN();
  });

  it('counts co-activation and bins by class', () => {
    expect(coActivation([1, 1, -1, -1], [1, -1, 1, -1])).toEqual({ both: 0.25, overlap: 1 / 3 });
    expect(coActivation([-1], [-1]).overlap).toBeNull();
    expect(classHistogram([0, 1, 1], [0, 0, 1], 2).counts).toEqual([
      [1, 1],
      [0, 1],
    ]);
  });

  it('has a ReLU unit that never fires, so its correlations are undefined', () => {
    const m = toyModel('plane-relu');
    const c = captureActivations(m.mlp, m.train.x);
    const dead = unitValues(c, { layer: 1, unit: 4 });
    expect(dead.every((v) => v === 0)).toBe(true);
    expect(pearson(dead, unitValues(c, { layer: 1, unit: 0 }))).toBeNull();
  });
});

describe('ablation', () => {
  it('overwrites a unit and recomputes what follows', () => {
    const x = [[1, -2]];
    const removed = replacements(hand, [{ layer: 1, unit: 0 }], 'zero', x);
    expect(ablatedLogits(hand, x, removed)[0]).toBeCloseTo(-Math.tanh(-2) + 0.5, 12);
    const input = replacements(hand, [{ layer: 0, unit: 1 }], 'zero', x);
    expect(ablatedLogits(hand, x, input)[0]).toBeCloseTo(2 * Math.tanh(1) + 0.5, 12);
    expect(ablatedLogits(hand, x)[0]).toBeCloseTo(forward(hand, x).output[0]![0]!, 12);
  });

  it('uses the mean over the reference examples', () => {
    const [r] = replacements(hand, [{ layer: 0, unit: 0 }], 'mean', [
      [1, 0],
      [3, 0],
    ]);
    expect(r!.value).toBe(2);
    expect(() => replacements(hand, [{ layer: 2, unit: 0 }], 'zero', [])).toThrow(/no unit/);
  });

  it('keeps the function when a unit is duplicated', () => {
    const copy = duplicateUnit(hand, { layer: 1, unit: 0 });
    expect(copy.sizes).toEqual([2, 3, 1]);
    expect(copy.layers[1]!.weights).toEqual([[1, -1, 1]]);
    expect(forward(copy, [[1, -2]]).output[0]![0]).toBeCloseTo(
      forward(hand, [[1, -2]]).output[0]![0]!,
      12,
    );
  });

  it('shows a redundant pair that only matters when both are removed', () => {
    const m = redundantPairModel();
    for (const mode of ['zero', 'mean'] as const) {
      const base = ablate(m.mlp, m.test, [], mode, m.train.x).accuracy;
      const drop = (units: typeof m.pair | [(typeof m.pair)[0]]) =>
        base - ablate(m.mlp, m.test, units, mode, m.train.x).accuracy;
      expect(drop([m.pair[0]])).toBeLessThan(0.05);
      expect(drop([m.pair[1]])).toBeLessThan(0.05);
      expect(drop(m.pair)).toBeGreaterThan(0.2);
    }
  });

  it('ranks units by the increase in loss', () => {
    const m = toyModel('plane');
    const ranked = rankUnits(m.mlp, m.test, 'zero', m.train.x);
    expect(ranked).toHaveLength(6);
    expect(ranked[0]!.unit).toEqual({ layer: 1, unit: 0 });
    ranked
      .slice(1)
      .forEach((r, i) => expect(r.lossIncrease).toBeLessThanOrEqual(ranked[i]!.lossIncrease));
  });

  it('evaluates a grid in predictGrid order', () => {
    const g = ablatedGrid(hand, [], 1, 2);
    expect(g[1]).toBeCloseTo(sigmoid(forward(hand, [[1, -1]]).output[0]![0]!), 6);
  });
});

describe('gradients and attribution', () => {
  const m = toyModel('rule');
  const x = m.test.x[15]!;
  const zero = [0, 0, 0, 0, 0];

  it.each(['rule', 'plane', 'plane-relu'] as const)(
    'matches finite differences for every unit of the %s network',
    (id) => {
      const net = toyModel(id);
      const at0 = net.test.x[3]!;
      for (const u of [...hiddenUnits(net.mlp), { layer: 2, unit: 0 }]) {
        const model = unitModel(net.mlp, u);
        const numeric = numericalGradient((v) => model.f(v), at0);
        model.grad(at0).forEach((g, i) => expect(g).toBeCloseTo(numeric[i]!, 6));
      }
      const p = outputModel(net.mlp, 'probability');
      const numeric = numericalGradient((v) => p.f(v), at0);
      p.grad(at0).forEach((g, i) => expect(g).toBeCloseTo(numeric[i]!, 6));
    },
  );

  it('recovers analytic integrated gradients', () => {
    // f = x1 x2 from the origin: each input receives half of the product.
    const product: ScalarModel = { f: ([a, b]) => a! * b!, grad: ([a, b]) => [b!, a!] };
    const r = integratedGradients(product, [3, 4], [0, 0], 50);
    r.attributions.forEach((a) => expect(a).toBeCloseTo(6, 9));
    expect(r.gap).toBeCloseTo(0, 9);
    // f = 1 - ReLU(1 - x), the saturation example in the integrated gradients paper.
    const saturating: ScalarModel = {
      f: ([a]) => 1 - Math.max(0, 1 - a!),
      grad: ([a]) => [a! < 1 ? 1 : 0],
    };
    expect(gradientTimesInput(saturating, [2])).toEqual([0]);
    expect(integratedGradients(saturating, [2], [0], 100).attributions[0]).toBeCloseTo(1, 9);
    expect(occlusion(saturating, [2], [0])).toEqual([1]);
  });

  it('gives the rule its own shares', () => {
    const rule: ScalarModel = { f: ruleScore, grad: ruleGradient };
    const r = integratedGradients(rule, [0.5, 0.5, 0.8, 1, 1], zero);
    // signal gets itself; left and right share 2 x 0.5 x 0.8 equally.
    [0.5, 0.4, 0.4, 0, 0].forEach((v, i) => expect(r.attributions[i]).toBeCloseTo(v, 9));
  });

  it('is complete for the trained network, and closer with more steps', () => {
    const p = outputModel(m.mlp, 'probability');
    const coarse = integratedGradients(p, x, zero, 4);
    const fine = integratedGradients(p, x, zero, 256);
    expect(Math.abs(fine.gap)).toBeLessThan(1e-4);
    expect(Math.abs(fine.gap)).toBeLessThan(Math.abs(coarse.gap));
    expect(() => integratedGradients(p, x, [0], 4)).toThrow(/baseline/);
  });

  it('shows saturation: gradient times input near 0 although signal matters', () => {
    const p = outputModel(m.mlp, 'probability');
    expect(p.f(x)).toBeGreaterThan(0.999);
    expect(Math.abs(gradientTimesInput(p, x)[0]!)).toBeLessThan(0.001);
    expect(integratedGradients(p, x, zero).attributions[0]).toBeGreaterThan(0.6);
    expect(occlusion(p, x, zero)[0]).toBeGreaterThan(0.6);
  });
});

describe('feature visualization', () => {
  it('projects onto the norm limit', () => {
    expect(project([3, 4], 1)).toEqual([0.6, 0.8]);
    expect(project([0.3, 0.4], 1)).toEqual([0.3, 0.4]);
  });

  it('climbs a linear unit to the edge of the limit', () => {
    const linear: ScalarModel = { f: ([a, b]) => 3 * a! + 4 * b!, grad: () => [3, 4] };
    const r = ascend(linear, [0, 0], { maxNorm: 2, steps: 100 });
    const last = r.steps.at(-1)!;
    expect(last.value).toBeCloseTo(10, 2);
    expect(last.x[0]).toBeCloseTo(1.2, 2);
    expect(last.onLimit).toBe(true);
  });

  it('never goes down, stays inside the limit and reports a flat unit', () => {
    const m = toyModel('plane');
    const starts = randomStarts(3, 2, 5);
    expect(randomStarts(3, 2, 5)).toEqual(starts);
    for (const s of starts) {
      const { steps } = ascend(unitModel(m.mlp, { layer: 1, unit: 0 }), s, { maxNorm: 1.5 });
      steps.slice(1).forEach((p, i) => expect(p.value).toBeGreaterThanOrEqual(steps[i]!.value));
      steps.forEach((p) => expect(Math.hypot(...p.x)).toBeLessThanOrEqual(1.5 + 1e-9));
    }
    const dead = unitModel(toyModel('plane-relu').mlp, { layer: 1, unit: 4 });
    const flat = ascend(dead, [0.2, 0.2], { maxNorm: 1.5 });
    expect(flat.flat).toBe(true);
    expect(flat.steps).toHaveLength(1);
    expect(
      nearestDistance(
        [0, 0],
        [
          [3, 4],
          [6, 8],
        ],
      ),
    ).toBe(5);
  });
});

describe('attention weights and explanation', () => {
  const values = [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
  ];
  const w = [0.4, 0.3, 0.2, 0.1];

  it('builds rows that sum to 1 from random, untrained projections', () => {
    const { weights } = untrainedAttention(5, 3);
    weights.forEach((r) => expect(r.reduce((a, b) => a + b)).toBeCloseTo(1, 12));
    expect(untrainedAttention(5, 3).weights).toEqual(weights);
  });

  it('finds weights that differ and give the same output', () => {
    const n = unchangedDirection(values);
    n.forEach((v) => expect(Math.abs(v)).toBeCloseTo(1, 12));
    expect(n.reduce((a, b) => a + b)).toBeCloseTo(0, 12);
    expect(n[0]).toBe(-1);
    shiftWeights(w, n, shiftRange(w, n)[1]).forEach((v, i) =>
      expect(v).toBeCloseTo([0.2, 0.5, 0, 0.3][i]!, 12),
    );
    const [lo, hi] = shiftRange(w, n);
    expect(hi - lo).toBeCloseTo(0.3, 12);
    for (const t of [lo, hi]) {
      const other = shiftWeights(w, n, t);
      expect(other.reduce((a, b) => a + b)).toBeCloseTo(1, 12);
      weightedSum(other, values).forEach((v, d) =>
        expect(v).toBeCloseTo(weightedSum(w, values)[d]!, 12),
      );
    }
    expect(() =>
      unchangedDirection([
        [0, 0],
        [1, 0],
        [2, 0],
        [3, 0],
      ]),
    ).toThrow(/one line/);
  });

  it('separates weight from contribution', () => {
    const [quiet, loud] = tokenEffects(
      [0.9, 0.1],
      [
        [0, 0],
        [1, 0],
      ],
    );
    expect(quiet!.contributionNorm).toBe(0);
    expect(loud!.contributionNorm).toBeCloseTo(0.1, 12);
    // Deleting the quiet token renormalises the other to weight 1.
    expect(quiet!.deletionChange).toBeCloseTo(0.9, 12);
  });
});

describe('cross-check against an independent NumPy implementation', () => {
  // NumPy re-implemented the forward pass from the exported weights, with finite-difference gradients.
  it('agrees on attribution for one confident example', () => {
    const m = toyModel('rule');
    const p = outputModel(m.mlp, 'probability');
    const x = m.test.x[15]!;
    const zero = [0, 0, 0, 0, 0];
    expect(p.f(x)).toBeCloseTo(0.999978, 6);
    expect(p.f(zero)).toBeCloseTo(0.245935, 6);
    expect(gradientTimesInput(p, x)[0]).toBeCloseTo(0.00017046, 7);
    const ig = integratedGradients(p, x, zero, 64);
    [0.741419, 0.014652, 0.010852, -0.011424, -0.001359].forEach((v, i) =>
      expect(ig.attributions[i]).toBeCloseTo(v, 6),
    );
    expect(occlusion(p, x, zero)[0]).toBeCloseTo(0.634984, 6);
  });

  it('agrees on zero and mean ablation', () => {
    const plane = toyModel('plane');
    const units = [
      { layer: 1, unit: 3 },
      { layer: 1, unit: 4 },
    ];
    const zero = ablate(plane.mlp, plane.test, units, 'zero', plane.train.x);
    expect(zero.accuracy).toBeCloseTo(26 / 60, 12);
    expect(zero.loss).toBeCloseTo(1.167901, 6);
    const average = ablate(plane.mlp, plane.test, units, 'mean', plane.train.x);
    expect(average.accuracy).toBeCloseTo(59 / 60, 12);
    const red = redundantPairModel();
    const acc = (u: typeof units, mode: 'zero' | 'mean') =>
      ablate(red.mlp, red.test, u, mode, red.train.x).accuracy;
    expect(acc([], 'zero')).toBeCloseTo(58 / 60, 12);
    expect(acc([red.pair[0]], 'zero')).toBeCloseTo(59 / 60, 12);
    expect(acc(red.pair, 'zero')).toBeCloseTo(37 / 60, 12);
    expect(acc([red.pair[0]], 'mean')).toBeCloseTo(56 / 60, 12);
    expect(acc(red.pair, 'mean')).toBeCloseTo(44 / 60, 12);
  });
});
