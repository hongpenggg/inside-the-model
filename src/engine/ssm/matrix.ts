import { assert, range } from '../core';
import { addMatrices, identity, mapMatrix, matmul, shapeOf, type Matrix } from '../linear-algebra';

export const assertSquare = (m: Matrix, label = 'Matrix') => {
  const [r, c] = shapeOf(m);
  assert(r > 0 && r === c, `${label} must be square (got ${r}×${c}).`);
  assert(
    m.every((row) => row.length === c && row.every(Number.isFinite)),
    `${label} must contain only finite numbers.`,
  );
};

export const scaleMatrix = (m: Matrix, s: number) => mapMatrix(m, (v) => v * s);

/** Largest absolute row sum. */
export const infNorm = (m: Matrix) =>
  Math.max(0, ...m.map((r) => r.reduce((s, v) => s + Math.abs(v), 0)));

/**
 * Matrix exponential by scaling and squaring: halve the matrix until its norm is at most 0.5, sum the
 * Taylor series of the small matrix, then square the result back up.
 */
export function expm(m: Matrix): number[][] {
  assertSquare(m, 'The matrix to exponentiate');
  const n = m.length;
  const norm = infNorm(m);
  assert(
    norm < 700,
    `The exponential of this matrix would overflow (norm ${norm.toPrecision(3)}).`,
  );
  const squarings = norm > 0.5 ? Math.ceil(Math.log2(norm / 0.5)) : 0;
  const small = scaleMatrix(m, 2 ** -squarings);
  let term = identity(n);
  let sum = identity(n);
  // 0.5^k / k! is below 1e-18 by k = 16, so 18 terms reach double precision.
  for (let k = 1; k <= 18; k++) {
    term = scaleMatrix(matmul(term, small), 1 / k);
    sum = addMatrices(sum, term);
  }
  for (let s = 0; s < squarings; s++) sum = matmul(sum, sum);
  return sum;
}

/** Solves M X = R by Gaussian elimination with partial pivoting. */
export function solve(m: Matrix, rhs: Matrix): number[][] {
  assertSquare(m, 'The system matrix');
  const n = m.length;
  const cols = rhs[0]?.length ?? 0;
  assert(rhs.length === n, `The right-hand side needs ${n} rows (got ${rhs.length}).`);
  const a: number[][] = m.map((row, i) => [...row, ...(rhs[i] ?? [])]);
  const get = (i: number, j: number) => a[i]?.[j] ?? 0;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(get(r, c)) > Math.abs(get(p, c))) p = r;
    assert(
      Math.abs(get(p, c)) > 1e-12 * Math.max(1, infNorm(m)),
      'This matrix is singular, so the step has no solution. Choose another step size.',
    );
    const pivotRow = a[p] as number[];
    a[p] = a[c] as number[];
    a[c] = pivotRow;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = get(r, c) / get(c, c);
      a[r] = (a[r] as number[]).map((v, j) => v - f * get(c, j));
    }
  }
  return range(n).map((i) => range(cols).map((j) => get(i, n + j) / get(i, i)));
}
