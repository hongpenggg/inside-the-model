// Expected values in this file were produced with NumPy (arange, transpose, reshape, indexing,
// concatenate, broadcast_shapes).
import { describe, expect, it } from 'vitest';
import {
  addTensors,
  broadcastShapes,
  broadcastTo,
  concat,
  createRng,
  multiplyTensors,
  parseShape,
  permute,
  randomShapePair,
  range,
  reshape,
  resolveShape,
  slice,
  tensor,
  transposeLast,
} from '.';

const x = tensor([2, 3, 4], range(24));

describe('reshape', () => {
  it('keeps flat order and fills in -1', () => {
    const r = reshape(x, [4, -1]);
    expect(r.tensor.shape).toEqual([4, 6]);
    expect(r.tensor.data).toEqual(range(24));
    expect(r.source).toEqual(range(24));
    expect(resolveShape(24, [-1])).toEqual([24]);
    expect(resolveShape(24, [2, -1, 2])).toEqual([2, 6, 2]);
  });
  it('explains impossible shapes', () => {
    expect(() => reshape(x, [5, -1])).toThrow('cannot be divided');
    expect(() => reshape(x, [5, 5])).toThrow('holds 25 values, but the tensor has 24');
    expect(() => reshape(x, [-1, -1])).toThrow('Only one size may be -1');
    expect(() => reshape(x, [-2, 12])).toThrow('0 or more');
    expect(() => resolveShape(0, [0, -1])).toThrow('cannot be worked out');
  });
  it('reads typed shapes', () => {
    expect(parseShape('6, -1')).toEqual([6, -1]);
    expect(parseShape('[2 3 4]')).toEqual([2, 3, 4]);
    expect(() => parseShape('2, a')).toThrow('not a whole number');
    expect(() => parseShape('  ')).toThrow('at least one size');
  });
});

describe('permute', () => {
  it('matches NumPy transpose', () => {
    const p = permute(x, [2, 0, 1]);
    expect(p.tensor.shape).toEqual([4, 2, 3]);
    expect(p.tensor.data).toEqual([
      0, 4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22, 3, 7, 11, 15, 19, 23,
    ]);
    // The values equal their old flat positions, so data and source agree.
    expect(p.source).toEqual(p.tensor.data);
  });
  it('transposes the last two axes', () => {
    const t = transposeLast(x);
    expect(t.tensor.shape).toEqual([2, 4, 3]);
    expect(t.tensor.data).toEqual([
      0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 12, 16, 20, 13, 17, 21, 14, 18, 22, 15, 19, 23,
    ]);
    expect(transposeLast(t.tensor).tensor).toEqual(x);
  });
  it('rejects a list that is not a permutation', () => {
    expect(() => permute(x, [0, 0, 1])).toThrow('exactly once');
    expect(() => permute(x, [0, 1])).toThrow('exactly once');
    expect(() => transposeLast(tensor([3], [1, 2, 3]))).toThrow('two axes');
  });
});

describe('slice', () => {
  it('drops an indexed axis and keeps a ranged one', () => {
    const a = slice(x, [1, { start: 0, stop: 2 }]);
    expect(a.tensor.shape).toEqual([2, 4]);
    expect(a.tensor.data).toEqual([12, 13, 14, 15, 16, 17, 18, 19]);
    const b = slice(x, [null, 1, { start: 1, stop: 3 }]);
    expect(b.tensor.shape).toEqual([2, 2]);
    expect(b.tensor.data).toEqual([5, 6, 17, 18]);
    expect(slice(x, [1, 2, 3]).tensor).toEqual({ shape: [], data: [23] });
    expect(slice(x, [{ start: 1, stop: 1 }]).tensor.shape).toEqual([0, 3, 4]);
  });
  it('rejects indices and ranges outside the axis', () => {
    expect(() => slice(x, [2])).toThrow('out of range for axis 0');
    expect(() => slice(x, [null, { start: 0, stop: 4 }])).toThrow('does not fit axis 1');
    expect(() => slice(x, [{ start: 1, stop: 0 }])).toThrow('ends before');
  });
});

describe('concat', () => {
  const a = tensor([2, 2], [0, 1, 2, 3]);
  it('matches NumPy concatenate along either axis', () => {
    const c = concat([a, tensor([2, 1], [100, 101])], 1);
    expect(c.tensor).toEqual({ shape: [2, 3], data: [0, 1, 100, 2, 3, 101] });
    expect(c.source[2]).toEqual({ input: 1, flat: 0 });
    expect(c.source[3]).toEqual({ input: 0, flat: 2 });
    expect(concat([a, tensor([1, 2], [100, 101])], 0).tensor).toEqual({
      shape: [3, 2],
      data: [0, 1, 2, 3, 100, 101],
    });
  });
  it('names the axis that differs', () => {
    expect(() => concat([a, tensor([1, 2], [1, 2])], 1)).toThrow('Axis 0 has size 2');
    expect(() => concat([a, tensor([2], [1, 2])], 0)).toThrow('same rank');
    expect(() => concat([a, a], 2)).toThrow('does not exist');
  });
});

describe('broadcasting', () => {
  it.each([
    [[3, 4], [4], [3, 4]],
    [
      [2, 1, 3],
      [4, 1],
      [2, 4, 3],
    ],
    [
      [2, 3, 4],
      [2, 1, 1],
      [2, 3, 4],
    ],
    [[1], [3, 3], [3, 3]],
    [
      [8, 1, 6, 1],
      [7, 1, 5],
      [8, 7, 6, 5],
    ],
    [[2, 0], [1], [2, 0]],
  ])('broadcasts %j with %j to %j', (a, b, shape) => {
    expect(broadcastShapes(a, b)).toMatchObject({ ok: true, shape });
  });
  it('names the clashing axis, counted from the right', () => {
    const r = broadcastShapes([3, 4], [3]);
    expect(r).toMatchObject({ ok: false, axis: -1 });
    expect(r.ok ? '' : r.reason).toContain('at axis -1');
    expect(r.ok ? '' : r.reason).toContain('4 and 3');
    expect(broadcastShapes([2, 3], [3, 2])).toMatchObject({ ok: false, axis: -1 });
    expect(broadcastShapes([2, 5, 1], [3, 1, 4])).toMatchObject({ ok: false, axis: -3 });
  });
  it('labels how each position is resolved', () => {
    expect(broadcastShapes([2, 1, 3], [4, 1]).axes.map((c) => c.rule)).toEqual([
      'stretch-b',
      'stretch-a',
      'stretch-b',
    ]);
    expect(broadcastShapes([2, 3], [3]).axes[0]).toMatchObject({ a: 2, b: null, result: 2 });
  });
  it('matches NumPy values and records where each came from', () => {
    const s = addTensors(tensor([3, 1], [1, 2, 3]), tensor([1, 4], [0, 10, 20, 30]));
    expect(s.tensor).toEqual({
      shape: [3, 4],
      data: [1, 11, 21, 31, 2, 12, 22, 32, 3, 13, 23, 33],
    });
    expect(s.sourceA[6]).toBe(1);
    expect(s.sourceB[6]).toBe(2);
    const m = multiplyTensors(tensor([2, 1, 3], [1, 2, 3, 4, 5, 6]), tensor([2, 1], [1, 2]));
    expect(m.tensor).toEqual({ shape: [2, 2, 3], data: [1, 2, 3, 2, 4, 6, 4, 5, 6, 8, 10, 12] });
  });
  it('refuses to stretch an axis that is not 1', () => {
    expect(() => broadcastTo(tensor([2], [1, 2]), [3])).toThrow('cannot be stretched');
    expect(() => addTensors(tensor([2], [1, 2]), tensor([3], [1, 2, 3]))).toThrow('at axis -1');
  });
  it('does not change its arguments', () => {
    const a = tensor([1, 2], [1, 2]);
    addTensors(a, tensor([2, 1], [1, 2]));
    expect(a).toEqual({ shape: [1, 2], data: [1, 2] });
  });
});

describe('randomShapePair', () => {
  it('repeats for a seed and produces both compatible and incompatible pairs', () => {
    const draw = (seed: number) => {
      const rng = createRng(seed);
      return range(200).map(() => randomShapePair(rng));
    };
    expect(draw(3)).toEqual(draw(3));
    const pairs = draw(3);
    const clashes = pairs.filter((p) => !broadcastShapes(p.a, p.b).ok).length;
    expect(clashes).toBeGreaterThan(30);
    expect(clashes).toBeLessThan(120);
    for (const p of pairs)
      for (const s of [p.a, p.b]) {
        expect(s.length).toBeGreaterThanOrEqual(1);
        expect(s.length).toBeLessThanOrEqual(3);
        expect(s.every((d) => d >= 1 && d <= 4)).toBe(true);
      }
  });
});
