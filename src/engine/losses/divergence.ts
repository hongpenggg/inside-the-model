import { at, sum } from '../core';
import { assert } from '../core/validation';
import { assertPair } from './types';

function assertDistribution(p: readonly number[], name: string) {
  assert(
    p.every((x) => x >= 0 && x <= 1 + 1e-12),
    `Every probability in ${name} must lie between 0 and 1.`,
  );
  assert(
    Math.abs(sum(p) - 1) < 1e-6,
    `The probabilities in ${name} must add to 1 (they add to ${sum(p)}).`,
  );
}

export interface KlDivergence {
  /** D(P || Q) in nats. Infinity when Q gives 0 to something P can produce. */
  value: number;
  /** p ln(p / q) for each outcome. Can be negative; the total cannot. */
  contributions: number[];
  /** Entropy H(P). */
  entropy: number;
  /** Cross entropy H(P, Q) = H(P) + D(P || Q). */
  crossEntropy: number;
  /** ln(p / q) + 1, treating each entry of P as free. */
  gradP: number[];
  /** -p / q. */
  gradQ: number[];
  /** q - p: the gradient for the logits z of Q = softmax(z). */
  gradQLogits: number[];
  /** Outcomes where P > 0 and Q = 0. */
  impossible: number[];
  explanation: string | null;
}

/**
 * Kullback-Leibler divergence of Q from P, sum of p ln(p / q). Conventions: a term with p = 0 is 0,
 * and a term with p > 0 and q = 0 is Infinity. The result is returned as data with an explanation.
 */
export function klDivergence(p: readonly number[], q: readonly number[]): KlDivergence {
  assertPair(p, q, ['P', 'Q']);
  assertDistribution(p, 'P');
  assertDistribution(q, 'Q');
  const contributions = p.map((pi, i) => (pi === 0 ? 0 : pi * (Math.log(pi) - Math.log(at(q, i)))));
  const impossible = p.flatMap((pi, i) => (pi > 0 && at(q, i) === 0 ? [i] : []));
  const entropy = 0 - sum(p.map((pi) => (pi === 0 ? 0 : pi * Math.log(pi))));
  return {
    value: sum(contributions),
    contributions,
    entropy,
    crossEntropy: 0 - sum(p.map((pi, i) => (pi === 0 ? 0 : pi * Math.log(at(q, i))))),
    gradP: p.map((pi, i) => (pi === 0 ? -Infinity : Math.log(pi) - Math.log(at(q, i)) + 1)),
    gradQ: p.map((pi, i) => (pi === 0 ? 0 : -pi / at(q, i))),
    gradQLogits: q.map((qi, i) => qi - at(p, i)),
    impossible,
    explanation: impossible.length
      ? 'P gives probability to an outcome that Q says is impossible. ln(p / 0) is unbounded, so the divergence is infinite.'
      : null,
  };
}

/**
 * Sets one probability and rescales the others in proportion so that the total stays 1. If the others
 * are all 0, the remainder is shared between them equally.
 */
export function setProbability(p: readonly number[], index: number, value: number): number[] {
  assert(p.length > 1, 'A distribution needs at least two outcomes to rebalance.');
  assert(index >= 0 && index < p.length, `There is no outcome ${index}.`);
  const v = Math.min(1, Math.max(0, value));
  const rest = sum(p.filter((_, i) => i !== index));
  return p.map((x, i) => {
    if (i === index) return v;
    return rest > 0 ? (x * (1 - v)) / rest : (1 - v) / (p.length - 1);
  });
}
