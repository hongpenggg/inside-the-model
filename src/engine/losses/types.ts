import { assert } from '../core';

/** Mean over the elements, with every intermediate a learner should see. */
export interface ElementLoss {
  /** The loss: the sum of `contributions`. */
  value: number;
  /** Each element's share of the mean, so they add up to `value`. */
  contributions: number[];
}

export function assertPair(a: readonly number[], b: readonly number[], names: [string, string]) {
  assert(a.length > 0, `${names[0]} must not be empty.`);
  assert(
    a.length === b.length,
    `${names[0]} and ${names[1]} must have the same length (got ${a.length} and ${b.length}).`,
  );
  assert(a.every(Number.isFinite), `${names[0]} must all be finite numbers.`);
  assert(b.every(Number.isFinite), `${names[1]} must all be finite numbers.`);
}
