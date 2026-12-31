// Reference values computed with NumPy.
import { describe, expect, it } from 'vitest';
import { entropy, naiveSoftmax, softmaxTrace } from '.';

const close = (got: readonly number[], want: readonly number[]) =>
  want.forEach((w, i) => expect(got[i]).toBeCloseTo(w, 12));

describe('softmaxTrace', () => {
  it('matches NumPy for [2, 1, 0]', () => {
    const t = softmaxTrace([2, 1, 0]);
    expect(t.max).toBe(2);
    expect(t.shifted).toEqual([0, -1, -2]);
    close(t.probs, [0.6652409557748218, 0.24472847105479764, 0.09003057317038046]);
    close(t.logProbs, [-0.40760596444438046, -1.4076059644443804, -2.40760596444438]);
    expect(t.entropy).toBeCloseTo(0.8323955818399389, 12);
    expect(t.probSum).toBeCloseTo(1, 15);
  });
  it.each([
    [0.5, [0.8668133321973347, 0.11731042782619835, 0.015876239976466762], 0.44105744405816344],
    [2, [0.506480391055654, 0.3071958857184984, 0.1863237232258476], 1.0201913367268314],
  ])('applies temperature %f', (temperature, probs, h) => {
    const t = softmaxTrace([2, 1, 0], temperature);
    close(t.probs, probs);
    expect(t.entropy).toBeCloseTo(h, 12);
  });
  it('is unchanged by adding a constant, even a huge one', () => {
    close(softmaxTrace([1002, 1001, 1000]).probs, softmaxTrace([2, 1, 0]).probs);
    close(softmaxTrace([-998, -999, -1000]).probs, softmaxTrace([2, 1, 0]).probs);
  });
  it('keeps a finite log probability when the probability rounds to 0', () => {
    const t = softmaxTrace([0, -900]);
    expect(t.probs[1]).toBe(0);
    expect(t.logProbs[1]).toBe(-900);
    expect(t.entropy).toBe(0);
  });
});

describe('naiveSoftmax', () => {
  it('agrees with the stable form for small logits', () => {
    const n = naiveSoftmax([2, 1, 0]);
    expect(n.status).toBe('ok');
    close(n.probs, softmaxTrace([2, 1, 0]).probs);
  });
  it('returns Infinity and NaN as data when exp overflows', () => {
    const n = naiveSoftmax([1002, 1001, 1000]);
    expect(n.status).toBe('overflow');
    expect(n.exps).toEqual([Infinity, Infinity, Infinity]);
    expect(n.probs.every(Number.isNaN)).toBe(true);
  });
  it('gives finite entries 0 when only one exponential overflows', () => {
    const n = naiveSoftmax([710, 0]);
    expect(n.probs[0]).toBeNaN();
    expect(n.probs[1]).toBe(0);
  });
  it('returns NaN when every exponential underflows', () => {
    const n = naiveSoftmax([-998, -999]);
    expect(n.status).toBe('underflow');
    expect(n.total).toBe(0);
    expect(n.probs.every(Number.isNaN)).toBe(true);
  });
  it('overflows at a lower temperature', () => {
    expect(naiveSoftmax([100, 0], 1).status).toBe('ok');
    expect(naiveSoftmax([100, 0], 0.1).status).toBe('overflow');
  });
});

describe('entropy', () => {
  it('is 0 for certainty and log n for a uniform distribution', () => {
    expect(entropy([1, 0, 0])).toBe(0);
    expect(entropy([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(Math.log(4), 12);
  });
  it('rejects values that are not a distribution', () => {
    expect(() => entropy([0.5, 0.2])).toThrow('add to 1');
    expect(() => entropy([1.5, -0.5])).toThrow('between 0 and 1');
  });
});
