import { describe, expect, it } from 'vitest';
import { sum } from '../core';
import { scaledDotProductAttention } from '.';

describe('scaledDotProductAttention', () => {
  const Q = [
    [1, 0, 0, 0],
    [0, 2, 0, 0],
  ];
  const K = [
    [2, 0, 0, 0],
    [0, 2, 0, 0],
  ];
  const V = [
    [1, 0],
    [0, 1],
  ];
  it('matches a hand calculation', () => {
    const t = scaledDotProductAttention(Q, K, V);
    expect(t.scores).toEqual([
      [2, 0],
      [0, 4],
    ]);
    expect(t.scaled).toEqual([
      [1, 0],
      [0, 2],
    ]);
    const w = Math.E / (Math.E + 1);
    expect(t.weights[0]![0]).toBeCloseTo(w, 12);
    expect(t.output[0]![1]).toBeCloseTo(1 - w, 12);
  });
  it('has rows that sum to 1, and a mask removes positions entirely', () => {
    const mask = [
      [0, -Infinity],
      [0, 0],
    ];
    const t = scaledDotProductAttention(Q, K, V, { mask });
    t.weights.forEach((r) => expect(sum(r)).toBeCloseTo(1, 12));
    expect(t.weights[0]).toEqual([1, 0]);
    expect(t.output[0]).toEqual([1, 0]);
  });
  it('requires one value per key', () => {
    expect(() => scaledDotProductAttention(Q, K, [[1, 0]])).toThrow('2 keys and 1 values');
  });
});
