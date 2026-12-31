import { describe, expect, it } from 'vitest';
import { range } from '../core';
import {
  causalMask,
  headSplitError,
  initAttention,
  multiHeadAttention,
  paddingMask,
  scaledDotProductAttention,
} from '.';

const round6 = (x: number) => Math.round(x * 1e6) / 1e6;
const wave = (shift: number) =>
  range(4).map((i) => range(4).map((j) => round6(Math.sin((4 * i + j) * 0.7 + shift))));
const X = range(3).map((i) => range(4).map((j) => round6(Math.cos((4 * i + j) * 0.9))));
const params = { wq: wave(0), wk: wave(1), wv: wave(2), wo: wave(3) };

const closeTo = (a: number[][], b: number[][], digits = 8) =>
  a.forEach((row, i) => row.forEach((x, j) => expect(x).toBeCloseTo(b[i]![j]!, digits)));

describe('multiHeadAttention', () => {
  it('matches an independent NumPy calculation with two heads and a causal mask', () => {
    const t = multiHeadAttention(X, params, 2, { mask: causalMask(3) });
    closeTo(t.output, [
      [0.2741243168, -0.1071029391, -0.4379574388, -0.5628343697],
      [-0.2690588602, -0.1062997433, 0.1064535354, 0.2691400437],
      [0.2278627523, 0.0290424019, -0.1834367306, -0.3096428832],
    ]);
    closeTo(t.heads[1]!.weights, [
      [1, 0, 0],
      [0.2285109755, 0.7714890245, 0],
      [0.4471853293, 0.1662850542, 0.3865296165],
    ]);
  });
  it('is plain attention followed by the output projection when there is one head', () => {
    const t = multiHeadAttention(X, params, 1);
    closeTo(t.concat, scaledDotProductAttention(t.q, t.k, t.v).output, 12);
  });
  it('takes keys and values from another sequence for cross-attention', () => {
    const t = multiHeadAttention(X.slice(0, 2), params, 2, { source: X });
    expect(t.heads[0]!.weights.map((r) => r.length)).toEqual([3, 3]);
    expect(t.output.length).toBe(2);
  });
  it('makes earlier outputs independent of later tokens under a causal mask', () => {
    const changed = [...X.slice(0, 2), [9, -9, 9, -9]];
    const mask = causalMask(3);
    const a = multiHeadAttention(X, params, 2, { mask }).output;
    const b = multiHeadAttention(changed, params, 2, { mask }).output;
    expect(b.slice(0, 2)).toEqual(a.slice(0, 2));
  });
  it('gives padding no weight', () => {
    const t = multiHeadAttention(X, params, 2, { mask: paddingMask([false, false, true]) });
    t.heads.forEach((h) => h.weights.forEach((r) => expect(r[2]).toBe(0)));
  });
  it('explains an impossible split', () => {
    expect(headSplitError(8, 3)).toContain('cannot be split evenly');
    expect(headSplitError(8, 4)).toBeNull();
    expect(() => multiHeadAttention(X, params, 3)).toThrow('cannot be split evenly');
    expect(initAttention(4, 1)).toEqual(initAttention(4, 1));
  });
});
