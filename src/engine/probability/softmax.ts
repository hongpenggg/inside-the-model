import { assert, at, softmax, sum } from '../core';

/** Every intermediate of the stable computation. Temperature divides the logits. */
export interface SoftmaxTrace {
  logits: number[];
  temperature: number;
  /** The largest logit, subtracted before exponentiating. */
  max: number;
  /** (z - max) / temperature. The largest is exactly 0. */
  shifted: number[];
  /** exp(shifted), each in (0, 1]. */
  exps: number[];
  total: number;
  probs: number[];
  /** shifted - log(total): finite even where a probability rounds to 0. */
  logProbs: number[];
  probSum: number;
  /** Entropy in nats. */
  entropy: number;
}

export function softmaxTrace(logits: readonly number[], temperature = 1): SoftmaxTrace {
  // softmax() validates the logits and temperature.
  const probs = softmax(logits, temperature);
  const max = Math.max(...logits);
  const shifted = logits.map((z) => (z - max) / temperature);
  const exps = shifted.map(Math.exp);
  const total = sum(exps);
  return {
    logits: [...logits],
    temperature,
    max,
    shifted,
    exps,
    total,
    probs,
    logProbs: shifted.map((s) => s - Math.log(total)),
    probSum: sum(probs),
    entropy: entropy(probs),
  };
}

/**
 * Softmax written exactly as the formula reads, with no subtraction of the maximum. It is here to
 * show how floating-point arithmetic fails, so Infinity and NaN are returned as results.
 */
export interface NaiveSoftmax {
  exps: number[];
  total: number;
  probs: number[];
  /** overflow: exp() passed the largest double. underflow: every exponential rounded to 0. */
  status: 'ok' | 'overflow' | 'underflow';
}

export function naiveSoftmax(logits: readonly number[], temperature = 1): NaiveSoftmax {
  assert(temperature > 0, `Temperature must be greater than 0 (got ${temperature}).`);
  assert(logits.length > 0, 'Softmax needs at least one logit.');
  assert(logits.every(Number.isFinite), 'Softmax received a non-finite logit.');
  const exps = logits.map((z) => Math.exp(z / temperature));
  const total = sum(exps);
  return {
    exps,
    total,
    probs: exps.map((e) => e / total),
    status: total === Infinity ? 'overflow' : total === 0 ? 'underflow' : 'ok',
  };
}

/** Shannon entropy, -sum p log p, in nats. A term with p = 0 contributes 0. */
export function entropy(p: readonly number[]): number {
  assert(p.length > 0, 'Entropy needs at least one probability.');
  assert(
    p.every((x) => x >= 0 && x <= 1 + 1e-12),
    'Every probability must lie between 0 and 1.',
  );
  assert(Math.abs(sum(p) - 1) < 1e-6, `Probabilities must add to 1 (they add to ${sum(p)}).`);
  // The leading 0 - avoids returning -0 for a certain outcome.
  return 0 - sum(p.map((_, i) => (at(p, i) > 0 ? at(p, i) * Math.log(at(p, i)) : 0)));
}
