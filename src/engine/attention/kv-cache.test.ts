import { describe, expect, it } from 'vitest';
import { createRng, range } from '../core';
import { causalMask, initAttention, multiHeadAttention } from '.';
import { decodeStepCount, decodeWithCache, decodeWithoutCache } from './kv-cache';

const rng = createRng(5);
const x = range(7).map(() => range(8).map(() => rng.normal()));

describe.each([1, 2, 4])('decoding with %i heads', (heads) => {
  const params = initAttention(8, 11);
  const cached = decodeWithCache(x, params, heads);
  const uncached = decodeWithoutCache(x, params, heads);
  it('equals full causal recomputation at every step', () => {
    cached.forEach((step, t) => {
      const full = multiHeadAttention(x.slice(0, t + 1), params, heads, {
        mask: causalMask(t + 1),
      });
      step.output.forEach((v, j) => {
        expect(Math.abs(v - full.output[t]![j]!)).toBeLessThan(1e-10);
        expect(Math.abs(uncached[t]!.output[j]! - full.output[t]![j]!)).toBeLessThan(1e-10);
      });
      step.weights.forEach((row, h) =>
        row.forEach((w, i) => expect(w).toBeCloseTo(full.heads[h]!.weights[t]![i]!, 10)),
      );
      expect(step.keys).toHaveLength(t + 1);
    });
  });
  it('counts exactly what the formula says', () => {
    range(x.length).forEach((t) => {
      expect(cached[t]!.count).toEqual(decodeStepCount(t + 1, 8, true));
      expect(uncached[t]!.count).toEqual(decodeStepCount(t + 1, 8, false));
    });
  });
  it('never rewrites a cached key', () => {
    cached.slice(1).forEach((s, i) => expect(s.keys.slice(0, -1)).toEqual(cached[i]!.keys));
  });
});

it('matches a hand count', () => {
  // d = 4, third token: cached 3 vectors x 16 + 2 x 3 x 4 + 16 = 88; uncached 7 x 16 + 24 + 16 = 152.
  expect(decodeStepCount(3, 4, true).total).toBe(88);
  expect(decodeStepCount(3, 4, false).total).toBe(152);
});
