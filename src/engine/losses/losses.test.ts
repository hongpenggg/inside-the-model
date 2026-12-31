import { describe, expect, it } from 'vitest';
import { numericalGradient, gradientError } from '../calculus';
import { createRng, logSoftmax, softmax } from '../core';
import {
  bce,
  bceWithLogits,
  bceWithLogitsLoss,
  crossEntropy,
  fromAngle,
  hinge,
  infoNce,
  klDivergence,
  logitOf,
  mae,
  mse,
  mseLoss,
  naiveBceFromLogit,
  nll,
  outlierComparison,
  setProbability,
  symmetricInfoNce,
} from '.';

const close = (analytic: readonly number[], numeric: readonly number[], tol = 1e-6) => {
  expect(analytic).toHaveLength(numeric.length);
  analytic.forEach((g, i) => expect(gradientError(g, numeric[i]!)).toBeLessThan(tol));
};
const total = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

const P = [2.5, -1, 0.5];
const T = [1, 1, -1];

describe('regression losses', () => {
  it('matches hand values and NumPy', () => {
    const squared = mse(P, T);
    expect(squared.residuals).toEqual([1.5, -2, 1.5]);
    expect(squared.value).toBeCloseTo(8.5 / 3, 12);
    expect(total(squared.contributions)).toBeCloseTo(squared.value, 12);
    expect(mae(P, T).value).toBeCloseTo(5 / 3, 12);
  });
  it('has gradients that match finite differences', () => {
    for (const loss of [mse, mae]) {
      const r = loss(P, T);
      close(
        r.gradPredictions,
        numericalGradient((p) => loss(p, T).value, P),
      );
      close(
        r.gradTargets,
        numericalGradient((t) => loss(P, t).value, T),
      );
    }
  });
  it('is 0 with a zero gradient for a perfect prediction, including at the corner of |r|', () => {
    expect(mae([1, 2], [1, 2])).toMatchObject({ value: 0, gradPredictions: [0, 0] });
    expect(mse([1, 2], [1, 2])).toMatchObject({ value: 0, gradPredictions: [0, 0] });
  });
  it('shows an outlier weighing more on MSE than on MAE', () => {
    const c = outlierComparison([1, 2, 3, 10], [1.5, 1.5, 3.5, 2]);
    expect(c.index).toBe(3);
    expect(c.mse.with).toBeCloseTo((0.25 * 3 + 64) / 4, 12);
    expect(c.mse.without).toBeCloseTo(0.25, 12);
    expect(c.mae.without).toBeCloseTo(0.5, 12);
    expect(c.mse.share).toBeCloseTo(64 / 64.75, 12);
    expect(c.mae.share).toBeCloseTo(8 / 9.5, 12);
  });
  it('rejects mismatched lengths', () => {
    expect(() => mse([1], [1, 2])).toThrow(/same length/);
    expect(() => outlierComparison([1], [2])).toThrow(/at least two/);
  });
});

describe('hinge', () => {
  it('is flat beyond the margin and uses 0 at the kink', () => {
    const r = hinge([2, 1, 0.25, -1], [1, 1, 1, 1]);
    expect(r.contributions).toEqual([0, 0, 0.1875, 0.5]);
    expect(r.gradScores).toEqual([0, 0, -0.25, -0.25]);
    const s = [0.3, -0.4];
    close(
      hinge(s, [1, -1]).gradScores,
      numericalGradient((x) => hinge(x, [1, -1]).value, s),
    );
    expect(() => hinge([1], [0])).toThrow(/-1 or \+1/);
  });
});

describe('binary cross entropy', () => {
  const z = [0.8, -1.2];
  const y = [1, 0];
  it('agrees between the probability and logit forms, and with NumPy', () => {
    const r = bceWithLogits(z, y);
    expect(r.value).toBeCloseTo(0.3171915666429045, 12);
    expect(bce(r.probabilities, y).value).toBeCloseTo(r.value, 12);
    expect(logitOf(r.probabilities[0]!)).toBeCloseTo(0.8, 12);
  });
  it('has correct gradients', () => {
    close(
      bceWithLogits(z, y).gradLogits,
      numericalGradient((x) => bceWithLogits(x, y).value, z),
    );
    const p = [0.7, 0.2];
    close(
      bce(p, y).gradProbabilities,
      numericalGradient((x) => bce(x, y).value, p),
    );
  });
  it('is finite at extreme logits where the naive form is not', () => {
    const wrong = bceWithLogits([1000], [0]);
    expect(wrong.value).toBe(1000);
    expect(wrong.gradLogits).toEqual([1]);
    expect(bceWithLogits([-1000], [1])).toMatchObject({ value: 1000, gradLogits: [-1] });
    expect(bceWithLogits([1000], [1])).toMatchObject({ value: 0, gradLogits: [0] });
    expect(naiveBceFromLogit(1000, 0).value).toBe(Infinity);
    // 0 times ln 0 is NaN in floating point.
    expect(naiveBceFromLogit(1000, 1).value).toBeNaN();
    expect(naiveBceFromLogit(-1000, 1).value).toBe(Infinity);
    expect(bceWithLogits([40], [1]).gradLogits[0]).toBeLessThan(0);
  });
  it('handles probabilities of 0 and 1', () => {
    expect(bce([1], [1])).toMatchObject({ value: 0, gradProbabilities: [-1] });
    expect(bce([0], [0])).toMatchObject({ value: 0, gradProbabilities: [1] });
    expect(bce([0], [1]).value).toBe(Infinity);
    expect(() => bce([1.2], [1])).toThrow(/between 0 and 1/);
  });
});

describe('categorical cross entropy and NLL', () => {
  const z = [2, 1, 0.1];
  it('matches NumPy and has gradient p - y', () => {
    const r = crossEntropy(z, 0);
    expect(r.value).toBeCloseTo(0.41703001627783354, 12);
    expect(r.probabilities[1]).toBeCloseTo(0.24243297, 7);
    expect(r.gradLogits[0]).toBeCloseTo(r.probabilities[0]! - 1, 12);
    expect(r.gradLogits[2]).toBe(r.probabilities[2]);
    close(
      r.gradLogits,
      numericalGradient((x) => crossEntropy(x, 0).value, z),
    );
  });
  it('equals NLL of log-softmax', () => {
    const rng = createRng(3);
    for (let k = 0; k < 20; k++) {
      const logits = [0, 1, 2, 3].map(() => (rng.next() - 0.5) * 20);
      expect(nll(logSoftmax(logits), 2).value).toBeCloseTo(crossEntropy(logits, 2).value, 12);
    }
  });
  it('stays finite with logits of plus or minus 1000', () => {
    const r = crossEntropy([1000, -1000, 0], 1);
    expect(r.value).toBe(2000);
    expect(r.gradLogits).toEqual([1, -1, 0]);
    expect(crossEntropy([1000, -1000], 0).value).toBe(0);
    expect(softmax([1000, -1000])).toEqual([1, 0]);
  });
  it('takes log-probabilities only', () => {
    const lp = [-0.5, -1.5];
    close(
      nll(lp, 1).gradLogProbabilities,
      numericalGradient((x) => nll(x, 1).value, lp),
    );
    expect(nll([0, -Infinity], 1).value).toBe(Infinity);
    expect(() => nll([2, 1], 0)).toThrow(/log-softmax/);
    expect(() => nll([-1], 1)).toThrow(/target class/);
  });
});

describe('KL divergence', () => {
  const p = [0.8, 0.15, 0.05];
  const q = [0.4, 0.4, 0.2];
  it('matches NumPy and is asymmetric', () => {
    const forward = klDivergence(p, q);
    expect(forward.value).toBeCloseTo(0.3380786384402027, 12);
    expect(klDivergence(q, p).value).toBeCloseTo(0.3923317012046905, 12);
    expect(forward.contributions[1]).toBeCloseTo(-0.14712439, 7);
    expect(forward.crossEntropy).toBeCloseTo(forward.entropy + forward.value, 12);
    expect(klDivergence(p, p).value).toBe(0);
  });
  it('uses 0 log 0 = 0 and reports infinity with a reason', () => {
    expect(klDivergence([1, 0], [0.5, 0.5]).value).toBeCloseTo(Math.log(2), 12);
    expect(klDivergence([1, 0], [1, 0])).toMatchObject({ value: 0, explanation: null });
    const bad = klDivergence([0.5, 0.5], [1, 0]);
    expect(bad.value).toBe(Infinity);
    expect(bad.impossible).toEqual([1]);
    expect(bad.explanation).toMatch(/impossible/);
    expect(() => klDivergence([0.5, 0.2], [0.5, 0.5])).toThrow(/add to 1/);
  });
  it('has gradients for probabilities and for the logits of Q', () => {
    // Differentiate the formula itself: finite differences leave the simplex.
    const free = (a: number[], b: number[]) =>
      a.reduce((s, x, i) => s + x * Math.log(x / b[i]!), 0);
    const r = klDivergence(p, q);
    close(
      r.gradP,
      numericalGradient((x) => free(x, q), p),
    );
    close(
      r.gradQ,
      numericalGradient((x) => free(p, x), q),
    );
    const zq = [0.3, -0.2, 0.9];
    close(
      klDivergence(p, softmax(zq)).gradQLogits,
      numericalGradient((x) => klDivergence(p, softmax(x)).value, zq),
    );
  });
  it('rebalances a distribution after one entry is set', () => {
    expect(setProbability([0.5, 0.3, 0.2], 0, 0.8)).toEqual([
      0.8,
      expect.closeTo(0.12, 12),
      expect.closeTo(0.08, 12),
    ]);
    expect(setProbability([1, 0, 0], 0, 0.5)).toEqual([0.5, 0.25, 0.25]);
  });
});

describe('InfoNCE', () => {
  const A = [
    [1, 0.2],
    [-0.5, 1.5],
    [-1, -0.7],
  ];
  const B = [
    [0.9, 0.6],
    [0.1, 1],
    [-0.3, -2],
  ];
  it('matches NumPy, including the symmetric variant', () => {
    const r = infoNce(A, B, 0.5);
    expect(r.value).toBeCloseTo(0.22308094244096313, 12);
    expect(symmetricInfoNce(A, B, 0.5)).toBeCloseTo(0.22783032449339397, 12);
    expect(total(r.contributions)).toBeCloseTo(r.value, 12);
    r.probabilities.forEach((row) => expect(total(row)).toBeCloseTo(1, 12));
  });
  it('differentiates through the normalisation', () => {
    const r = infoNce(A, B, 0.5);
    const unflatten = (x: number[]) => [x.slice(0, 2), x.slice(2, 4), x.slice(4, 6)];
    close(
      r.gradAnchors.flat(),
      numericalGradient((x) => infoNce(unflatten(x), B, 0.5).value, A.flat()),
    );
    close(
      r.gradPositives.flat(),
      numericalGradient((x) => infoNce(A, unflatten(x), 0.5).value, B.flat()),
    );
    r.gradAnchors.forEach((g, i) =>
      expect(g[0]! * A[i]![0]! + g[1]! * A[i]![1]!).toBeCloseTo(0, 12),
    );
  });
  it('is ln N when nothing tells the candidates apart, and finite at tiny temperature', () => {
    const same = [fromAngle(0), fromAngle(0), fromAngle(0)];
    expect(infoNce(same, same, 0.1).value).toBeCloseTo(Math.log(3), 12);
    expect(
      infoNce([fromAngle(0), fromAngle(180)], [fromAngle(180), fromAngle(0)], 0.001).value,
    ).toBe(2000);
    expect(() => infoNce([[0, 0], fromAngle(0)], same.slice(0, 2), 1)).toThrow(/zero embedding/);
    expect(() => infoNce([fromAngle(0)], [fromAngle(0)], 1)).toThrow(/at least two/);
  });
});

describe('batch interface', () => {
  it('returns the mean loss and its gradient for every output', () => {
    expect(mseLoss([1, 3], [0, 1])).toEqual({ value: 2.5, gradOutput: [1, 2] });
    const r = bceWithLogitsLoss([0, 0], [1, 0]);
    expect(r.value).toBeCloseTo(Math.LN2, 12);
    expect(r.gradOutput).toEqual([-0.25, 0.25]);
  });
});
