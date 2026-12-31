import { describe, expect, it } from 'vitest';
import { sum } from '../core';
import {
  draws,
  generate,
  inverseCdf,
  nextTokenStats,
  sampleLogits,
  tokenize,
  TOY_CORPUS,
  trainCountModel,
} from '.';

describe('count model', () => {
  const model = trainCountModel(['a b a b .', 'a c .'], { order: 2, k: 1 });
  it('counts and smooths as by hand', () => {
    // Stream: . a b a b . a c .   After "a": b, b, c.
    expect(model.vocab).toEqual(['.', 'a', 'b', 'c']);
    const s = nextTokenStats(model, ['a']);
    expect(s.counts).toEqual([0, 0, 2, 1]);
    expect(s.probabilities).toEqual([1 / 7, 1 / 7, 3 / 7, 2 / 7]);
    expect(s.logits[2]).toBeCloseTo(Math.log(3 / 7), 12);
  });
  it('uses the last two tokens for a trigram, and fewer when the context is shorter', () => {
    const tri = trainCountModel(TOY_CORPUS, { order: 3, k: 0.1 });
    expect(nextTokenStats(tri, ['on', 'the']).history).toEqual(['on', 'the']);
    expect(nextTokenStats(tri, ['the']).history).toEqual(['the']);
    const s = nextTokenStats(tri, ['on', 'the']);
    expect(s.total).toBe(3);
    expect(s.counts[tri.vocab.indexOf('mat')]).toBe(2);
    expect(s.counts[tri.vocab.indexOf('rug')]).toBe(1);
    expect(s.probabilities[tri.vocab.indexOf('mat')]).toBeCloseTo(
      2.1 / (3 + 0.1 * tri.vocab.length),
      12,
    );
    expect(sum(s.probabilities)).toBeCloseTo(1, 12);
  });
  it('is uniform after a history that never occurred', () => {
    const s = nextTokenStats(model, ['c', 'c'].slice(1));
    expect(s.total).toBe(1);
    expect(nextTokenStats(trainCountModel(['a b .']), ['b', 'a']).probabilities).toEqual([
      1 / 3,
      1 / 3,
      1 / 3,
    ]);
  });
  it('explains an unknown word', () => {
    expect(() => nextTokenStats(model, ['zebra'])).toThrow('"zebra" is not in the vocabulary');
    expect(tokenize('The cat.  Sat')).toEqual(['the', 'cat', '.', 'sat']);
  });
});

describe('sampling', () => {
  const logits = [Math.log(0.1), Math.log(0.6), Math.log(0.3)];
  it('keeps the distribution at temperature 1 and draws by the cumulative sum', () => {
    const t = sampleLogits(logits, { temperature: 1 }, 0.5);
    expect(t.probabilities[1]).toBeCloseTo(0.6, 12);
    expect(t.chosen).toBe(1); // cumulative 0.1, 0.7
    expect(inverseCdf([0.1, 0.6, 0.3], 0.05)).toBe(0);
    expect(inverseCdf([0.1, 0.6, 0.3], 0.99)).toBe(2);
  });
  it('squares the odds at temperature one half', () => {
    const t = sampleLogits(logits, { temperature: 0.5 }, 0);
    expect(t.probabilities[1]).toBeCloseTo(0.36 / 0.46, 12);
  });
  it('removes tokens with top-k and top-p and renormalises', () => {
    const k = sampleLogits(logits, { temperature: 1, topK: 2 }, 0);
    expect(k.kept).toEqual([false, true, true]);
    expect(k.probabilities[1]).toBeCloseTo(2 / 3, 12);
    expect(k.filtered[0]).toBe(-Infinity);
    expect(sampleLogits(logits, { temperature: 1, topP: 0.5 }, 0.9).kept).toEqual([
      false,
      true,
      false,
    ]);
    expect(sampleLogits(logits, { temperature: 1, topP: 0.6 }, 0.9).chosen).toBe(1);
  });
  it('takes the largest logit when greedy, whatever the draw', () => {
    const t = sampleLogits(logits, { temperature: 2, greedy: true }, 0.999);
    expect(t.chosen).toBe(1);
    expect(t.draw).toBeNull();
  });
  it('rejects a temperature of 0', () => {
    expect(() => sampleLogits(logits, { temperature: 0 }, 0)).toThrow('greater than 0');
  });
});

describe('generate', () => {
  const model = trainCountModel(TOY_CORPUS);
  const run = (seed: number, window = 8) =>
    generate(model, ['the', 'cat'], { steps: 6, window, seed, temperature: 1 });
  it('is reproducible and appends one token per step', () => {
    expect(run(3)).toEqual(run(3));
    const steps = run(3);
    steps
      .slice(1)
      .forEach((s, i) => expect(s.tokens).toEqual([...steps[i]!.tokens, steps[i]!.token]));
    expect(steps[0]!.sample.draw).toBe(draws(3, 1)[0]);
  });
  it('sees only the context window', () => {
    for (const s of run(3, 1)) {
      expect(s.context).toHaveLength(1);
      expect(s.stats.history).toHaveLength(1);
    }
  });
});
