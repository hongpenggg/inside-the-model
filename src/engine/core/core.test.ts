import { describe, expect, it } from 'vitest';
import {
  createRng,
  EngineError,
  flatIndex,
  logSoftmax,
  logSumExp,
  range,
  sigmoid,
  softmax,
  softplus,
  strides,
  sum,
  tensor,
  unravel,
} from '.';

describe('softmax', () => {
  it('matches hand-computed values', () => {
    // exp(0), exp(ln 2), exp(ln 3) = 1, 2, 3
    const p = softmax([0, Math.log(2), Math.log(3)]);
    [1 / 6, 2 / 6, 3 / 6].forEach((e, i) => expect(p[i]).toBeCloseTo(e, 12));
  });
  it('is stable for huge logits and invariant to a constant shift', () => {
    expect(softmax([1000, 1000])).toEqual([0.5, 0.5]);
    const a = softmax([1, 2, 3]);
    softmax([1001, 1002, 1003]).forEach((v, i) => expect(v).toBeCloseTo(a[i]!, 12));
  });
  it('gives masked entries zero weight and rejects a fully masked row', () => {
    expect(softmax([1, -Infinity, 1])).toEqual([0.5, 0, 0.5]);
    expect(() => softmax([-Infinity, -Infinity])).toThrow(/masked/);
  });
  it('sharpens at low temperature and rejects zero', () => {
    expect(softmax([1, 2], 0.1)[1]).toBeGreaterThan(softmax([1, 2], 1)[1]!);
    expect(() => softmax([1, 2], 0)).toThrow(EngineError);
  });
  it('agrees with logSoftmax', () => {
    const z = [0.3, -1.2, 2.5];
    logSoftmax(z).forEach((v, i) => expect(Math.exp(v)).toBeCloseTo(softmax(z)[i]!, 12));
  });
});

describe('stable scalar functions', () => {
  it('logSumExp does not overflow', () => {
    expect(logSumExp([1000, 1000])).toBeCloseTo(1000 + Math.log(2), 9);
    expect(logSumExp([-Infinity, 0])).toBe(0);
  });
  it('sigmoid and softplus hold at the extremes', () => {
    expect(sigmoid(0)).toBe(0.5);
    expect(sigmoid(-800)).toBe(0);
    expect(sigmoid(800)).toBe(1);
    expect(sigmoid(-40)).toBeCloseTo(Math.exp(-40), 30);
    expect(softplus(800)).toBe(800);
    expect(softplus(0)).toBeCloseTo(Math.log(2), 12);
    expect(softplus(-40)).toBeCloseTo(Math.exp(-40), 30);
  });
});

describe('createRng', () => {
  it('repeats exactly for a seed and differs between seeds', () => {
    const draw = (seed: number) => {
      const r = createRng(seed);
      return range(5).map(() => r.next());
    };
    expect(draw(7)).toEqual(draw(7));
    expect(draw(7)).not.toEqual(draw(8));
  });
  it('produces normals with the requested mean and spread', () => {
    const r = createRng(1);
    const xs = range(20_000).map(() => r.normal(2, 3));
    const m = sum(xs) / xs.length;
    const sd = Math.sqrt(sum(xs.map((x) => (x - m) ** 2)) / xs.length);
    expect(m).toBeCloseTo(2, 0);
    expect(sd).toBeCloseTo(3, 0);
  });
  it('shuffles without changing the input or losing items', () => {
    const xs = range(10);
    const out = createRng(3).shuffle(xs);
    expect(xs).toEqual(range(10));
    expect([...out].sort((a, b) => a - b)).toEqual(xs);
  });
  it('never samples an outcome with zero probability', () => {
    const r = createRng(5);
    expect(range(500).every(() => r.categorical([0, 0.5, 0.5, 0]) % 3 !== 0)).toBe(true);
  });
});

describe('tensor', () => {
  it('computes row-major strides and round-trips indices', () => {
    expect(strides([2, 3, 4])).toEqual([12, 4, 1]);
    expect(flatIndex([2, 3, 4], [1, 2, 3])).toBe(23);
    expect(unravel([2, 3, 4], 23)).toEqual([1, 2, 3]);
    expect(range(24).every((i) => flatIndex([2, 3, 4], unravel([2, 3, 4], i)) === i)).toBe(true);
  });
  it('explains shape and index errors', () => {
    expect(() => tensor([2, 2], [1, 2, 3])).toThrow('holds 4 values, but 3 were given');
    expect(() => flatIndex([2, 2], [0, 2])).toThrow('out of range for axis 1');
  });
});
