import { assert } from './validation';

export const sum = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0);
export const mean = (xs: readonly number[]) => {
  assert(xs.length > 0, 'The mean of an empty list is undefined.');
  return sum(xs) / xs.length;
};
export const clamp = (x: number, min: number, max: number) => Math.min(max, Math.max(min, x));
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);
export const linspace = (min: number, max: number, n: number) =>
  n === 1 ? [min] : range(n).map((i) => min + ((max - min) * i) / (n - 1));

/** log(sum(exp(x))) computed by factoring out the maximum, so it does not overflow. */
export function logSumExp(xs: readonly number[]): number {
  assert(xs.length > 0, 'logSumExp needs at least one value.');
  const m = Math.max(...xs);
  if (m === -Infinity) return -Infinity;
  return m + Math.log(sum(xs.map((x) => Math.exp(x - m))));
}

/**
 * Softmax with temperature. Subtracts the maximum before exponentiating. An entry of -Infinity
 * (a masked position) receives probability 0; if every entry is masked the result is undefined.
 */
export function softmax(logits: readonly number[], temperature = 1): number[] {
  assert(temperature > 0, `Temperature must be greater than 0 (got ${temperature}).`);
  assert(logits.length > 0, 'Softmax needs at least one logit.');
  const m = Math.max(...logits);
  assert(m !== -Infinity, 'Every position is masked, so softmax is undefined.');
  assert(Number.isFinite(m) && !logits.some(Number.isNaN), 'Softmax received a non-finite logit.');
  const exps = logits.map((z) => Math.exp((z - m) / temperature));
  const total = sum(exps);
  return exps.map((e) => e / total);
}

export function logSoftmax(logits: readonly number[]): number[] {
  const lse = logSumExp(logits);
  return logits.map((z) => z - lse);
}

/** Logistic sigmoid; uses the form that never overflows for the sign of x. */
export function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

/** log(1 + exp(x)) without overflow for large x or loss of precision for very negative x. */
export const softplus = (x: number) => Math.max(x, 0) + Math.log1p(Math.exp(-Math.abs(x)));
