import { describe, expect, it } from 'vitest';
import { EngineError } from '../core';
import { identity, matmul, matvec } from './matrix';
import {
  collapse,
  det2,
  inverse2,
  isSingular2,
  reflection,
  resizeMatrix,
  rotation,
  scaling,
  shear,
  traceMatmul,
  transformGrid,
  unitSquareImage,
} from './transforms';

const closeTo = (actual: number[][], expected: number[][]) =>
  actual.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(expected[i]![j]!, 10)));

/** Area of a polygon by the shoelace formula, independent of the determinant code. */
const area = (p: [number, number][]) =>
  Math.abs(
    p.reduce((acc, [x, y], i) => {
      const [u, v] = p[(i + 1) % p.length]!;
      return acc + x * v - u * y;
    }, 0),
  ) / 2;

describe('determinant and inverse', () => {
  it('matches hand calculations', () => {
    expect(
      det2([
        [4, 7],
        [2, 6],
      ]),
    ).toBe(10);
    closeTo(
      inverse2([
        [4, 7],
        [2, 6],
      ])!,
      [
        [0.6, -0.7],
        [-0.2, 0.4],
      ],
    );
    closeTo(
      inverse2([
        [2, 1],
        [0, 1],
      ])!,
      [
        [0.5, -0.5],
        [0, 1],
      ],
    );
  });

  it('returns null for singular matrices, including ones hidden by rounding', () => {
    expect(inverse2(collapse())).toBeNull();
    expect(
      inverse2([
        [0, 0],
        [0, 0],
      ]),
    ).toBeNull();
    expect(
      inverse2([
        [0.1, 0.2],
        [0.3, 0.6],
      ]),
    ).toBeNull();
    expect(
      isSingular2([
        [1, 1],
        [1, 1 + 1e-12],
      ]),
    ).toBe(true);
  });

  it('judges singularity relative to the size of the entries', () => {
    closeTo(inverse2(scaling(1e-6, 1e-6))!, [
      [1e6, 0],
      [0, 1e6],
    ]);
  });

  it('undoes the matrix from both sides, and det is multiplicative', () => {
    const a = [
      [2, -1],
      [3, 0.5],
    ];
    const b = [
      [1, 4],
      [-2, 1],
    ];
    closeTo(matmul(a, inverse2(a)!), identity(2));
    closeTo(matmul(inverse2(a)!, a), identity(2));
    expect(det2(matmul(a, b))).toBeCloseTo(det2(a) * det2(b), 10);
  });

  it('rejects other shapes', () => {
    expect(() =>
      det2([
        [1, 2, 3],
        [4, 5, 6],
      ]),
    ).toThrow(EngineError);
  });
});

describe('standard transformations', () => {
  it('rotates, scales, reflects and shears', () => {
    expect(rotation(Math.PI / 2)).toEqual([
      [0, -1],
      [1, 0],
    ]);
    expect(rotation(0)).toEqual(identity(2));
    expect(det2(rotation(0.7))).toBeCloseTo(1, 12);
    expect(matvec(scaling(2, 3), [1, 1])).toEqual([2, 3]);
    expect(matvec(reflection('x'), [1, 2])).toEqual([1, -2]);
    expect(matvec(reflection('y'), [1, 2])).toEqual([-1, 2]);
    expect(matvec(reflection('diagonal'), [1, 2])).toEqual([2, 1]);
    expect(matvec(shear(1), [1, 2])).toEqual([3, 2]);
  });

  it('composes right to left', () => {
    const [w, v] = [shear(1), rotation(Math.PI / 2)];
    expect(matvec(matmul(v, w), [1, 2])).toEqual(matvec(v, matvec(w, [1, 2])));
    expect(matvec(matmul(v, w), [1, 2])).toEqual([-2, 3]);
    expect(matvec(matmul(w, v), [1, 2])).toEqual([-1, 1]);
  });
});

describe('plane geometry', () => {
  it('maps the unit square to a parallelogram of area |det|', () => {
    for (const m of [
      [
        [2, 1],
        [0, 1],
      ],
      [
        [0, 1],
        [1, 0],
      ],
      [
        [-1.5, 2],
        [0.5, 1],
      ],
      collapse(),
    ])
      expect(area(unitSquareImage(m))).toBeCloseTo(Math.abs(det2(m)), 10);
  });

  it('draws grid lines as images of the original lines', () => {
    const lines = transformGrid(
      [
        [2, 1],
        [0, 1],
      ],
      1,
    );
    expect(lines).toHaveLength(6);
    // The line x = 1, from (1, -1) to (1, 1).
    expect(lines[4]).toEqual([
      [1, -1],
      [3, 1],
    ]);
  });
});

describe('traceMatmul', () => {
  const a = [
    [1, 2, 3],
    [4, 5, 6],
  ];
  const b = [
    [7, 8],
    [9, 10],
    [11, 12],
  ];

  it('records every scalar product and running sum', () => {
    const t = traceMatmul(a, b);
    expect(t.shape).toEqual([2, 2]);
    expect(t.inner).toBe(3);
    expect(t.result).toEqual([
      [58, 64],
      [139, 154],
    ]);
    expect(t.cells.map((c) => [c.row, c.col, c.value])).toEqual([
      [0, 0, 58],
      [0, 1, 64],
      [1, 0, 139],
      [1, 1, 154],
    ]);
    expect(t.cells[0]!.terms.map((x) => x.product)).toEqual([7, 18, 33]);
    expect(t.cells[0]!.terms.map((x) => x.runningSum)).toEqual([7, 25, 58]);
    for (const c of t.cells) expect(c.terms.at(-1)!.runningSum).toBe(c.value);
  });

  it('explains incompatible shapes and leaves its arguments alone', () => {
    expect(() => traceMatmul(a, a)).toThrow(/inner dimensions must match/);
    const copy = structuredClone(a);
    traceMatmul(a, b);
    resizeMatrix(a, 4, 4);
    expect(a).toEqual(copy);
  });

  it('resizes while keeping existing entries', () => {
    expect(resizeMatrix([[5, 6]], 2, 3)).toEqual([
      [5, 6, 1],
      [1, 1, 1],
    ]);
    expect(resizeMatrix(a, 1, 2)).toEqual([[1, 2]]);
  });
});
