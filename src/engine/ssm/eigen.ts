/** Eigenvalues of small real matrices, as complex numbers. Used to say whether a system is stable. */
import { assert, at, range } from '../core';
import type { Matrix } from '../linear-algebra';
import { assertSquare, infNorm } from './matrix';

export interface Complex {
  re: number;
  im: number;
}

const c = (re: number, im = 0): Complex => ({ re, im });
const add = (a: Complex, b: Complex) => c(a.re + b.re, a.im + b.im);
const sub = (a: Complex, b: Complex) => c(a.re - b.re, a.im - b.im);
const mul = (a: Complex, b: Complex) => c(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
const conj = (a: Complex) => c(a.re, -a.im);
export const modulus = (a: Complex) => Math.hypot(a.re, a.im);

function csqrt(a: Complex): Complex {
  const m = modulus(a);
  const re = Math.sqrt(Math.max(0, (m + a.re) / 2));
  const im = Math.sqrt(Math.max(0, (m - a.re) / 2));
  return c(re, a.im < 0 ? -im : im);
}

/** The two roots of λ² − trace λ + det = 0 for a 2×2 block. */
function eig2(a: Complex, b: Complex, d: Complex, e: Complex): [Complex, Complex] {
  const half = mul(add(a, e), c(0.5));
  const diff = mul(sub(a, e), c(0.5));
  const root = csqrt(add(mul(diff, diff), mul(b, d)));
  return [add(half, root), sub(half, root)];
}

/**
 * Shifted QR iteration with deflation. Triangular matrices are read off their diagonal, which is exact
 * even when eigenvalues repeat. Meant for matrices of a few rows.
 */
export function eigenvalues(m: Matrix): Complex[] {
  assertSquare(m, 'The matrix');
  const n = m.length;
  const lower = m.every((row, i) => row.every((v, j) => j >= i || v === 0));
  const upper = m.every((row, i) => row.every((v, j) => j <= i || v === 0));
  if (lower || upper) return m.map((row, i) => c(at(row, i)));

  const h: Complex[][] = m.map((row) => row.map((v) => c(v)));
  const get = (i: number, j: number) => at(at(h, i), j);
  const put = (i: number, j: number, v: Complex) => {
    at(h, i)[j] = v;
  };
  const tol = 1e-15 * Math.max(1, infNorm(m));
  const out: Complex[] = [];
  let size = n;
  let iterations = 0;
  while (size > 0) {
    assert(iterations++ < 2000, 'The eigenvalue iteration did not converge for this matrix.');
    if (size === 1) {
      out.push(get(0, 0));
      break;
    }
    const last = size - 1;
    // The last row has separated from the rest: its diagonal entry is an eigenvalue.
    if (range(last).every((j) => modulus(get(last, j)) <= tol)) {
      out.push(get(last, last));
      size--;
      continue;
    }
    if (size === 2) {
      out.push(...eig2(get(0, 0), get(0, 1), get(1, 0), get(1, 1)));
      break;
    }
    const [p, q] = eig2(
      get(last - 1, last - 1),
      get(last - 1, last),
      get(last, last - 1),
      get(last, last),
    );
    const d = get(last, last);
    let shift = modulus(sub(p, d)) < modulus(sub(q, d)) ? p : q;
    // An occasional unusual shift breaks cycles such as those of permutation matrices.
    if (iterations % 17 === 0) shift = add(shift, c(modulus(get(last, last - 1)), 0.5));
    for (let i = 0; i < size; i++) put(i, i, sub(get(i, i), shift));
    // QR by Givens rotations, then multiply in the other order.
    const rotations: { i: number; k: number; cs: Complex; sn: Complex }[] = [];
    for (let k = 0; k < size - 1; k++) {
      for (let i = k + 1; i < size; i++) {
        const x = get(k, k);
        const y = get(i, k);
        const r = Math.hypot(modulus(x), modulus(y));
        if (modulus(y) === 0 || r === 0) continue;
        const cs = c(x.re / r, x.im / r);
        const sn = c(y.re / r, y.im / r);
        for (let j = 0; j < size; j++) {
          const u = get(k, j);
          const v = get(i, j);
          put(k, j, add(mul(conj(cs), u), mul(conj(sn), v)));
          put(i, j, sub(mul(cs, v), mul(sn, u)));
        }
        rotations.push({ i, k, cs, sn });
      }
    }
    for (const { i, k, cs, sn } of rotations) {
      for (let row = 0; row < size; row++) {
        const u = get(row, k);
        const v = get(row, i);
        put(row, k, add(mul(u, cs), mul(v, sn)));
        put(row, i, sub(mul(v, conj(cs)), mul(u, conj(sn))));
      }
    }
    for (let i = 0; i < size; i++) put(i, i, add(get(i, i), shift));
  }
  // Largest real part first; a conjugate pair differs only by rounding there, so order it by sign.
  return out.sort((a, b) => (Math.abs(b.re - a.re) > 1e-9 ? b.re - a.re : b.im - a.im));
}

export type Stability = 'stable' | 'marginal' | 'unstable';

const classify = (excess: number): Stability =>
  excess < -1e-9 ? 'stable' : excess > 1e-9 ? 'unstable' : 'marginal';

/** Continuous time dh/dt = A h: stable when every eigenvalue has a negative real part. */
export function continuousStability(A: Matrix) {
  const values = eigenvalues(A);
  const abscissa = Math.max(...values.map((v) => v.re));
  return { eigenvalues: values, abscissa, status: classify(abscissa) };
}

/** Discrete time h_t = Ā h_{t−1}: stable when every eigenvalue has magnitude below 1. */
export function discreteStability(Abar: Matrix) {
  const values = eigenvalues(Abar);
  const radius = Math.max(...values.map(modulus));
  return { eigenvalues: values, radius, status: classify(radius - 1) };
}
