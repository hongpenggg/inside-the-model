import { describe, expect, it } from 'vitest';
import { createRng, range } from '../core';
import { scaledDotProductAttention } from './scaled-dot-product';
import { attentionTraffic, blockwiseAttention, tileBytes } from './blockwise';

const rng = createRng(9);
const matrix = (r: number, c: number) => range(r).map(() => range(c).map(() => rng.normal(0, 2)));
const [q, k, v] = [matrix(9, 4), matrix(9, 4), matrix(9, 4)];
const dense = scaledDotProductAttention(q, k, v).output;
const sizes = range(10).map((i) => i + 1);

describe('blockwiseAttention', () => {
  it('equals dense attention for every tile size', () => {
    for (const queryBlock of sizes)
      for (const keyBlock of sizes) {
        const { output } = blockwiseAttention(q, k, v, { queryBlock, keyBlock });
        output.forEach((row, i) =>
          row.forEach((x, j) => expect(Math.abs(x - dense[i]![j]!)).toBeLessThan(1e-10)),
        );
      }
  });
  it('keeps the output of the keys seen so far after each tile', () => {
    const { tiles } = blockwiseAttention(q, k, v, { queryBlock: 9, keyBlock: 3 });
    const first = scaledDotProductAttention(q, k.slice(0, 3), v.slice(0, 3)).output;
    // The scale stays 1/sqrt(d), so the partial result is attention over the first three keys.
    tiles[0]!.output.forEach((row, i) =>
      row.forEach((x, j) => expect(x).toBeCloseTo(first[i]![j]!, 10)),
    );
    expect(tiles.map((t) => t.loadsKeys)).toEqual([true, true, true]);
  });
  it('does not overflow when a later tile holds a much larger score', () => {
    const big = blockwiseAttention([[1000]], [[0], [1000]], [[1], [2]], {
      queryBlock: 1,
      keyBlock: 1,
    });
    expect(big.output).toEqual([[2]]);
    expect(big.tiles[1]!.max).toEqual([1_000_000]);
  });
  it('counts the traffic that the formula predicts', () => {
    for (const queryBlock of [1, 2, 4, 9])
      for (const keyBlock of [1, 2, 4, 9]) {
        const { traffic, tiles } = blockwiseAttention(q, k, v, { queryBlock, keyBlock });
        const f = attentionTraffic({ n: 9, d: 4, queryBlock, keyBlock });
        expect(traffic).toEqual(f.blockwise);
        expect(tiles.reduce((s, t) => s + t.moved.read, 0)).toBe(traffic.read);
      }
  });
  it('matches a hand count', () => {
    // N = 8, d = 4, 4 bytes. Dense: read 2*32+64+64+32 = 224 numbers, written 64+64+32 = 160.
    const f = attentionTraffic({ n: 8, d: 4, queryBlock: 4, keyBlock: 4 });
    expect(f.dense).toEqual({ read: 896, written: 640 });
    // Two key blocks: read 64 + 2*8*10 = 224 numbers, written 2*8*6 = 96.
    expect(f.blockwise).toEqual({ read: 896, written: 384 });
    // rows 2, cols 4, d 4: 16 + 32 + 4 + 8 = 60 numbers.
    expect(tileBytes({ n: 8, d: 4, queryBlock: 2, keyBlock: 4 })).toBe(240);
  });
});
