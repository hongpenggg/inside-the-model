import { describe, expect, it } from 'vitest';
import {
  add,
  addMatrices,
  angleBetween,
  cosineSimilarity,
  dot,
  identity,
  matmul,
  matvec,
  norm,
  project,
  subtract,
  transpose,
} from '.';

describe('vectors', () => {
  it('adds, subtracts, dots and measures', () => {
    expect(add([1, 2], [3, -4])).toEqual([4, -2]);
    expect(subtract([1, 2], [3, -4])).toEqual([-2, 6]);
    expect(dot([1, -2, 3], [4, 1, 2])).toBe(8);
    expect(norm([3, 4])).toBe(5);
  });
  it('covers aligned, orthogonal and opposed directions', () => {
    expect(cosineSimilarity([1, 2], [2, 4])).toBeCloseTo(1, 12);
    expect(cosineSimilarity([1, 0], [0, 5])).toBe(0);
    expect(cosineSimilarity([1, 1], [-2, -2])).toBeCloseTo(-1, 12);
    expect(angleBetween([1, 0], [0, 5])).toBeCloseTo(Math.PI / 2, 12);
  });
  it('returns null, not NaN, for a zero vector', () => {
    expect(cosineSimilarity([0, 0], [1, 1])).toBeNull();
    expect(angleBetween([1, 1], [0, 0])).toBeNull();
    expect(project([1, 1], [0, 0])).toBeNull();
  });
  it('leaves a projection residual orthogonal to the target', () => {
    const p = project([3, 1], [2, 3]);
    expect(dot(subtract([3, 1], p!), [2, 3])).toBeCloseTo(0, 12);
  });
  it('rejects mismatched lengths', () => {
    expect(() => dot([1], [1, 2])).toThrow('got 1 and 2');
  });
});

describe('matrices', () => {
  it('multiplies by hand-checked values', () => {
    const product = matmul(
      [
        [1, 2, 3],
        [4, 5, 6],
      ],
      [
        [7, 8],
        [9, 10],
        [11, 12],
      ],
    );
    expect(product).toEqual([
      [58, 64],
      [139, 154],
    ]);
  });
  it('explains an inner dimension mismatch', () => {
    expect(() => matmul([[1, 2]], [[1, 2]])).toThrow('inner dimensions must match, but 2 ≠ 1');
    expect(() => addMatrices([[1]], [[1, 2]])).toThrow('got 1×1 and 1×2');
  });
  it('has the identity and transpose properties', () => {
    const m = [
      [1, 2],
      [3, 4],
    ];
    expect(matmul(m, identity(2))).toEqual(m);
    expect(transpose(transpose(m))).toEqual(m);
    expect(matvec(m, [1, 1])).toEqual([3, 7]);
  });
});
