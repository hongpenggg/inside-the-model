import { describe, expect, it } from 'vitest';
import { range } from '../core';
import {
  addLearnedPositions,
  applyRope,
  learnedPositionError,
  permutationTrace,
  ropePair,
  ropeThetas,
  rotatePair,
  sinusoidalEncoding,
  sinusoidalValue,
} from './positional';

const close = (a: number[][], b: number[][], digits = 7) => {
  expect(a.length).toBe(b.length);
  a.forEach((row, i) => row.forEach((x, j) => expect(x).toBeCloseTo(b[i]![j]!, digits)));
};
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * b[i]!, 0);

describe('sinusoidal encoding', () => {
  it('matches an independent NumPy implementation', () => {
    close(sinusoidalEncoding(4, 4), [
      [0, 1, 0, 1],
      [0.84147098, 0.54030231, 0.00999983, 0.99995],
      [0.90929743, -0.41614684, 0.01999867, 0.99980001],
      [0.14112001, -0.9899925, 0.0299955, 0.99955003],
    ]);
  });
  it('moves a fixed offset by rotating each sine and cosine pair', () => {
    const k = 5;
    for (const dim of [0, 2, 4]) {
      const freq = 10000 ** (-dim / 6);
      const [c, s] = rotatePair(
        [sinusoidalValue(3, dim + 1, 6), sinusoidalValue(3, dim, 6)],
        k * freq,
      );
      expect(c).toBeCloseTo(sinusoidalValue(3 + k, dim + 1, 6), 12);
      expect(s).toBeCloseTo(sinusoidalValue(3 + k, dim, 6), 12);
    }
  });
  it('rejects an odd width', () => {
    expect(() => sinusoidalEncoding(3, 5)).toThrow(/even/);
  });
});

describe('learned positions', () => {
  const table = [
    [1, 0],
    [0, 1],
  ];
  it('adds one row per position', () => {
    expect(addLearnedPositions([[2, 3]], table)).toEqual([[3, 3]]);
    expect(table).toEqual([
      [1, 0],
      [0, 1],
    ]);
  });
  it('explains a sequence longer than the table', () => {
    expect(learnedPositionError(2, 2)).toBeNull();
    expect(learnedPositionError(3, 2)).toMatch(/position 2, which has no learned vector/);
    expect(() =>
      addLearnedPositions(
        range(3).map(() => [0, 0]),
        table,
      ),
    ).toThrow(/2 rows/);
  });
});

describe('RoPE', () => {
  it('uses theta_i = 10000^(-2(i-1)/d)', () => {
    expect(ropeThetas(8).map((t) => Number(t.toPrecision(12)))).toEqual([1, 0.1, 0.01, 0.001]);
  });
  it('matches NumPy, using complex multiplication there', () => {
    close(
      applyRope([
        [1, 2, 3, 4],
        [1, 0, 0, 1],
        [0.5, -1, 2, 1],
      ]),
      [
        [1, 2, 3, 4],
        [0.54030231, 0.84147098, -0.00999983, 0.99995],
        [0.70122401, 0.87079555, 1.97960135, 1.03979734],
      ],
    );
  });
  it('gives a dot product that depends only on the offset and keeps lengths', () => {
    const q: [number, number] = [1.2, -0.5];
    const k: [number, number] = [0.3, 2];
    const a = ropePair(q, k, 3, 7, 0.4);
    const b = ropePair(q, k, 103, 107, 0.4);
    expect(b.dot).toBeCloseTo(a.dot, 10);
    expect(a.dot).toBeCloseTo(ropePair(q, k, 0, 4, 0.4).dot, 12);
    expect(Math.hypot(...a.q)).toBeCloseTo(Math.hypot(...q), 12);
    expect(ropePair(q, k, 3, 8, 0.4).dot).not.toBeCloseTo(a.dot, 3);
  });
  it('preserves the relative property across all pairs at once', () => {
    const q = [0.4, -1, 0.7, 0.2, 1, 0.5];
    const k = [1, 0.3, -0.2, 0.9, 0.1, -0.8];
    const score = (m: number, n: number) => dot(applyRope([q], [m])[0]!, applyRope([k], [n])[0]!);
    expect(score(2, 5)).toBeCloseTo(score(40, 43), 10);
  });
});

describe('permutation trace', () => {
  const x = [
    [1, 0, 0, 1],
    [0, 1, 1, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
  ];
  const order = [2, 0, 3, 1];
  it('shows that attention without positions is permutation equivariant', () => {
    const t = permutationTrace(x, order);
    expect(t.maxDifference).toBeLessThan(1e-12);
    t.shuffled.forEach((row, i) =>
      row.forEach((v, j) => expect(v).toBeCloseTo(t.original[order[i]!]![j]!, 12)),
    );
  });
  it('loses that property once positions are added', () => {
    const positions = sinusoidalEncoding(4, 4);
    expect(permutationTrace(x, order, { positions }).maxDifference).toBeGreaterThan(0.01);
    expect(permutationTrace(x, [0, 1, 2, 3], { positions }).maxDifference).toBe(0);
  });
  it('rejects an order that is not a permutation', () => {
    expect(() => permutationTrace(x, [0, 0, 1, 2])).toThrow(/exactly once/);
  });
});
