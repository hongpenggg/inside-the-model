import { at, logSoftmax, sigmoid, softmax, softplus, sum } from '../core';
import { assert } from '../core/validation';
import { assertPair, type ElementLoss } from './types';

/*
 * All logarithms are natural, so losses are in nats.
 */

const assertProbability = (p: number) =>
  assert(p >= 0 && p <= 1, `A probability must lie between 0 and 1 (got ${p}).`);
const assertBinaryTargets = (ys: readonly number[]) =>
  assert(
    ys.every((y) => y >= 0 && y <= 1),
    'Every binary target must lie between 0 and 1.',
  );

/** The logit of a probability, ln(p / (1 - p)): the inverse of the sigmoid. */
export function logitOf(p: number): number {
  assertProbability(p);
  return Math.log(p) - Math.log1p(-p);
}

/** -weight * ln(p), with the convention that a term with weight 0 is 0 even when p is 0. */
const negLog = (weight: number, logP: number) => (weight === 0 ? 0 : 0 - weight * logP);

export interface BceLoss extends ElementLoss {
  gradProbabilities: number[];
}

/**
 * Binary cross entropy from probabilities: -[y ln p + (1 - y) ln(1 - p)], averaged. For showing the
 * formula. A probability of exactly 0 or 1 on the wrong side gives Infinity, which is returned as data.
 * Train with bceWithLogits instead.
 */
export function bce(probabilities: readonly number[], targets: readonly number[]): BceLoss {
  assertPair(probabilities, targets, ['Probabilities', 'Targets']);
  probabilities.forEach(assertProbability);
  assertBinaryTargets(targets);
  const n = probabilities.length;
  const contributions = probabilities.map((p, i) => {
    const y = at(targets, i);
    return (negLog(y, Math.log(p)) + negLog(1 - y, Math.log1p(-p))) / n;
  });
  return {
    value: sum(contributions),
    contributions,
    gradProbabilities: probabilities.map((p, i) => {
      const y = at(targets, i);
      return ((y === 0 ? 0 : -y / p) + (y === 1 ? 0 : (1 - y) / (1 - p))) / n;
    }),
  };
}

export interface BceWithLogitsLoss extends ElementLoss {
  probabilities: number[];
  gradLogits: number[];
}

/**
 * Binary cross entropy from logits: y softplus(-z) + (1 - y) softplus(z), averaged. Equal to
 * bce(sigmoid(z), y) but finite for every finite logit. The gradient is (sigmoid(z) - y) / n.
 */
export function bceWithLogits(
  logits: readonly number[],
  targets: readonly number[],
): BceWithLogitsLoss {
  assertPair(logits, targets, ['Logits', 'Targets']);
  assertBinaryTargets(targets);
  const n = logits.length;
  const contributions = logits.map((z, i) => {
    const y = at(targets, i);
    return (y * softplus(-z) + (1 - y) * softplus(z)) / n;
  });
  return {
    value: sum(contributions),
    contributions,
    probabilities: logits.map(sigmoid),
    // Written as two sigmoids so that sigmoid(40) - 1 does not round to 0.
    gradLogits: logits.map((z, i) => {
      const y = at(targets, i);
      return ((1 - y) * sigmoid(z) - y * sigmoid(-z)) / n;
    }),
  };
}

/**
 * Binary cross entropy written as the formula reads: sigmoid first, then the logarithms. It is here to
 * show floating-point failure, so Infinity and NaN are returned as results.
 */
export function naiveBceFromLogit(logit: number, target: number) {
  assert(Number.isFinite(logit), 'The logit must be a finite number.');
  const probability = 1 / (1 + Math.exp(-logit));
  return {
    probability,
    value: -(target * Math.log(probability) + (1 - target) * Math.log(1 - probability)),
  };
}

export interface CrossEntropyLoss {
  value: number;
  probabilities: number[];
  logProbabilities: number[];
  /** One entry per class: -y ln p, so only the target class is non-zero. */
  contributions: number[];
  /** p - y, where y is 1 for the target class and 0 elsewhere. */
  gradLogits: number[];
}

const assertClass = (target: number, classes: number) =>
  assert(
    Number.isInteger(target) && target >= 0 && target < classes,
    `The target class must be a whole number from 0 to ${classes - 1} (got ${target}).`,
  );

/** Categorical cross entropy of one example, computed from logits through logSoftmax. */
export function crossEntropy(logits: readonly number[], target: number): CrossEntropyLoss {
  assert(logits.every(Number.isFinite), 'Logits must all be finite numbers.');
  const probabilities = softmax(logits);
  const logProbabilities = logSoftmax(logits);
  assertClass(target, logits.length);
  const contributions = logits.map((_, i) => (i === target ? 0 - at(logProbabilities, i) : 0));
  // p - 1 for the target is computed as minus the other probabilities, which keeps tiny values.
  const others = sum(probabilities.filter((_, i) => i !== target));
  return {
    value: at(contributions, target),
    probabilities,
    logProbabilities,
    contributions,
    gradLogits: probabilities.map((p, i) => (i === target ? 0 - others : p)),
  };
}

export interface NllLoss {
  value: number;
  /** -1 at the target and 0 elsewhere. */
  gradLogProbabilities: number[];
}

/**
 * Negative log-likelihood of one example, from log-probabilities: minus the entry for the target.
 * nll(logSoftmax(z), t) equals crossEntropy(z, t). An entry of -Infinity is allowed.
 */
export function nll(logProbabilities: readonly number[], target: number): NllLoss {
  assert(logProbabilities.length > 0, 'NLL needs at least one log-probability.');
  assert(
    logProbabilities.every((v) => v <= 1e-12),
    'A log-probability cannot be above 0. Apply log-softmax to logits first.',
  );
  assertClass(target, logProbabilities.length);
  return {
    value: 0 - at(logProbabilities, target),
    gradLogProbabilities: logProbabilities.map((_, i) => (i === target ? -1 : 0)),
  };
}
