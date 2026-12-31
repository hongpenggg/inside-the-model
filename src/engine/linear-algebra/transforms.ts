import { assert, at, range } from '../core';
import { assertRectangular, column, matmul, matvec, shapeOf, type Matrix } from './matrix';

function assert2x2(m: Matrix): [number, number, number, number] {
  assertRectangular(m);
  const [rows, cols] = shapeOf(m);
  assert(rows === 2 && cols === 2, `This needs a 2×2 matrix (got ${rows}×${cols}).`);
  return [at(at(m, 0), 0), at(at(m, 0), 1), at(at(m, 1), 0), at(at(m, 1), 1)];
}

/** ad − bc: the signed factor by which the matrix scales area. Negative means orientation flips. */
export function det2(m: Matrix): number {
  const [a, b, c, d] = assert2x2(m);
  return a * d - b * c;
}

/**
 * A determinant this small compared with the two products it is the difference of is treated as zero,
 * so rounding error (0.1 × 0.6 − 0.2 × 0.3) does not produce an enormous meaningless inverse.
 */
export const SINGULAR_TOLERANCE = 1e-9;

export function isSingular2(m: Matrix): boolean {
  const [a, b, c, d] = assert2x2(m);
  return Math.abs(a * d - b * c) <= SINGULAR_TOLERANCE * (Math.abs(a * d) + Math.abs(b * c));
}

/** The matrix that undoes m, or null when m is singular. */
export function inverse2(m: Matrix): number[][] | null {
  if (isSingular2(m)) return null;
  const [a, b, c, d] = assert2x2(m);
  const det = a * d - b * c;
  return [
    [d / det, -b / det],
    [-c / det, a / det],
  ];
}

/** Removes rounding residue such as cos(90°) = 6e-17. */
const snap = (v: number) => (Math.abs(v) < 1e-12 ? 0 : v);

/** Anticlockwise rotation by an angle in radians. */
export function rotation(angle: number): number[][] {
  const c = snap(Math.cos(angle));
  const s = snap(Math.sin(angle));
  return [
    [c, snap(-s)],
    [s, c],
  ];
}
export const scaling = (sx: number, sy: number): number[][] => [
  [sx, 0],
  [0, sy],
];
/** Mirror image in the horizontal axis, the vertical axis, or the line y = x. */
export function reflection(axis: 'x' | 'y' | 'diagonal'): number[][] {
  if (axis === 'diagonal')
    return [
      [0, 1],
      [1, 0],
    ];
  return axis === 'x' ? scaling(1, -1) : scaling(-1, 1);
}
/** Slides points sideways in proportion to their height. */
export const shear = (k: number): number[][] => [
  [1, k],
  [0, 1],
];
/** Both columns point the same way, so the whole plane lands on one line. */
export const collapse = (): number[][] => [
  [1, 2],
  [0.5, 1],
];

export type Point = [number, number];
const toPoint = (v: readonly number[]): Point => [at(v, 0), at(v, 1)];

/** Images of the grid lines x = k and y = k for k from −extent to extent, each as its two endpoints. */
export function transformGrid(m: Matrix, extent: number): [Point, Point][] {
  assert2x2(m);
  const image = (x: number, y: number) => toPoint(matvec(m, [x, y]));
  return range(2 * extent + 1).flatMap((i): [Point, Point][] => {
    const k = i - extent;
    return [
      [image(k, -extent), image(k, extent)],
      [image(-extent, k), image(extent, k)],
    ];
  });
}

/** Corners of the image of the unit square, in order. Its area is |det(m)|. */
export function unitSquareImage(m: Matrix): Point[] {
  assert2x2(m);
  return [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ].map((corner) => toPoint(matvec(m, corner)));
}

export interface MatmulTerm {
  /** Position along the shared (inner) dimension. */
  k: number;
  a: number;
  b: number;
  product: number;
  runningSum: number;
}

export interface MatmulCell {
  row: number;
  col: number;
  terms: MatmulTerm[];
  value: number;
}

export interface MatmulTrace {
  /** One entry per output cell, row by row. */
  cells: MatmulCell[];
  result: number[][];
  shape: [number, number];
  inner: number;
}

/** Every scalar product behind each cell of the matrix product ab. */
export function traceMatmul(a: Matrix, b: Matrix): MatmulTrace {
  const result = matmul(a, b);
  const [rows, cols] = shapeOf(result);
  const inner = shapeOf(b)[0];
  const cells = range(rows).flatMap((row) =>
    range(cols).map((col): MatmulCell => {
      const bCol = column(b, col);
      let runningSum = 0;
      const terms = at(a, row).map((x, k) => {
        const y = at(bCol, k);
        const product = x * y;
        runningSum += product;
        return { k, a: x, b: y, product, runningSum };
      });
      return { row, col, terms, value: at(at(result, row), col) };
    }),
  );
  return { cells, result, shape: [rows, cols], inner };
}

/** A copy with the requested shape: existing entries are kept and new ones are filled in. */
export function resizeMatrix(m: Matrix, rows: number, cols: number, fill = 1): number[][] {
  return range(rows).map((i) => range(cols).map((j) => m[i]?.[j] ?? fill));
}
