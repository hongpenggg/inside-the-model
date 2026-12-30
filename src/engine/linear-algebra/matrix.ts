import { assert, at, range, tensor, type Tensor } from '../core';
import { dot, type Vector } from './vector';

/** Row-major nested arrays: m[row][column]. */
export type Matrix = readonly (readonly number[])[];

export const rowsOf = (m: Matrix) => m.length;
export const colsOf = (m: Matrix) => m[0]?.length ?? 0;
export const shapeOf = (m: Matrix): [number, number] => [rowsOf(m), colsOf(m)];
export const column = (m: Matrix, j: number): number[] => m.map((r) => at(r, j));

export function assertRectangular(m: Matrix, label = 'Matrix'): void {
  const cols = colsOf(m);
  assert(
    m.every((r) => r.length === cols),
    `${label} must have rows of equal length.`,
  );
}

/** Explains why two shapes cannot be multiplied, or returns null when they can. */
export function multiplyShapeError(
  a: readonly [number, number],
  b: readonly [number, number],
): string | null {
  if (a[1] === b[0]) return null;
  return `Cannot multiply ${a[0]}×${a[1]} by ${b[0]}×${b[1]}: the inner dimensions must match, but ${a[1]} ≠ ${b[0]}.`;
}

export function matmul(a: Matrix, b: Matrix): number[][] {
  assertRectangular(a, 'Left matrix');
  assertRectangular(b, 'Right matrix');
  const error = multiplyShapeError(shapeOf(a), shapeOf(b));
  assert(error === null, error ?? '');
  const cols = range(colsOf(b)).map((j) => column(b, j));
  return a.map((row) => cols.map((c) => dot(row, c)));
}

export function matvec(m: Matrix, x: Vector): number[] {
  const error = multiplyShapeError(shapeOf(m), [x.length, 1]);
  assert(error === null, error ?? '');
  return m.map((row) => dot(row, x));
}

export const transpose = (m: Matrix): number[][] => range(colsOf(m)).map((j) => column(m, j));
export const mapMatrix = (m: Matrix, f: (x: number, i: number, j: number) => number): number[][] =>
  m.map((r, i) => r.map((x, j) => f(x, i, j)));
export const zeros = (r: number, c: number): number[][] =>
  range(r).map(() => new Array<number>(c).fill(0));
export const identity = (n: number): number[][] =>
  range(n).map((i) => range(n).map((j) => (i === j ? 1 : 0)));

export function addMatrices(a: Matrix, b: Matrix): number[][] {
  assert(
    rowsOf(a) === rowsOf(b) && colsOf(a) === colsOf(b),
    `Matrices must have the same shape to be added (got ${shapeOf(a).join('×')} and ${shapeOf(b).join('×')}).`,
  );
  return mapMatrix(a, (x, i, j) => x + at(at(b, i), j));
}

export const matrixToTensor = (m: Matrix): Tensor => tensor(shapeOf(m), m.flat());
