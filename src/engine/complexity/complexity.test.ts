import { describe, expect, it } from 'vitest';
import {
  attentionMultiplyAdds,
  BYTES_PER_NUMBER,
  ffnMultiplyAdds,
  kvCacheBytes,
  scoreEntries,
  scoreMatrixBytes,
} from '.';

describe('complexity', () => {
  it('counts score matrices', () => {
    expect(scoreEntries({ batch: 2, heads: 3, n: 5 })).toBe(150);
    expect(
      scoreMatrixBytes({ batch: 1, heads: 8, n: 1024, bytesPerNumber: BYTES_PER_NUMBER.fp16 }),
    ).toBe(16 * 1024 * 1024);
  });
  it('sizes the key-value cache', () => {
    // 1 x 2 layers x 4 heads x 10 positions x 16 x 2 tensors x 2 bytes
    const o = { batch: 1, layers: 2, heads: 4, n: 10, headWidth: 16, bytesPerNumber: 2 };
    expect(kvCacheBytes(o)).toBe(5120);
    expect(kvCacheBytes({ ...o, n: 20 })).toBe(10240);
  });
  it('counts multiply-adds', () => {
    // n = 3, d = 4, 2 heads of width 2: projections 4*3*4*4 = 192, scores 36, values 36.
    expect(attentionMultiplyAdds({ n: 3, dModel: 4, heads: 2, headWidth: 2 })).toEqual({
      projections: 192,
      scores: 36,
      weightedValues: 36,
      total: 264,
    });
    expect(ffnMultiplyAdds({ n: 3, dModel: 4, dFF: 16 })).toBe(384);
  });
  it('rejects impossible sizes', () => {
    expect(() => scoreEntries({ batch: 1, heads: 1, n: 0 })).toThrow('n must be a whole number');
  });
});
