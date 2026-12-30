import { range } from '../core';
import { addMatrices, type Matrix } from '../linear-algebra';

/** Additive masks: 0 keeps a query-key pair and -Infinity removes it. Shape [queries, keys]. */

/** Position i may look at positions 0..i only. */
export const causalMask = (n: number): number[][] =>
  range(n).map((i) => range(n).map((j) => (j <= i ? 0 : -Infinity)));

/** Nobody may look at a padding token. A row for a padding query is still computed; its output is ignored. */
export const paddingMask = (
  isPadding: readonly boolean[],
  queries = isPadding.length,
): number[][] => range(queries).map(() => isPadding.map((p) => (p ? -Infinity : 0)));

export const combineMasks = (a: Matrix, b: Matrix): number[][] => addMatrices(a, b);
