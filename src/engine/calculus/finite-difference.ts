import { assert, assertFinite } from '../core/validation';

export type DifferenceMethod = 'forward' | 'central';

type Scalar = (x: number) => number;

const assertStep = (h: number) =>
  assert(h > 0 && Number.isFinite(h), `The step h must be greater than 0 (got ${h}).`);

/** (f(x + h) - f(x)) / h. The error shrinks in proportion to h. */
export function forwardDifference(f: Scalar, x: number, h: number): number {
  assertStep(h);
  return (f(x + h) - f(x)) / h;
}

/** (f(x + h) - f(x - h)) / 2h. The error shrinks in proportion to h squared. */
export function centralDifference(f: Scalar, x: number, h: number): number {
  assertStep(h);
  return (f(x + h) - f(x - h)) / (2 * h);
}

export const finiteDifference = (method: DifferenceMethod, f: Scalar, x: number, h: number) =>
  method === 'forward' ? forwardDifference(f, x, h) : centralDifference(f, x, h);

/** Step used for gradient checks: about 1e-5, scaled up for coordinates larger than 1. */
export const defaultStep = (x: number) => 1e-5 * Math.max(1, Math.abs(x));

/**
 * The slopes just left and just right of x. Where a function is differentiable they agree; at a corner
 * such as |x| at 0 they do not.
 */
export function oneSidedSlopes(f: Scalar, x: number, h = 1e-7): { left: number; right: number } {
  assertStep(h);
  const y = f(x);
  return { left: (y - f(x - h)) / h, right: (f(x + h) - y) / h };
}

/**
 * Central-difference gradient of a function of a vector. Does not modify x, and f receives a fresh copy
 * each time. `h` is the step for coordinates of size up to 1 and grows with the coordinate.
 */
export function numericalGradient(
  f: (x: number[]) => number,
  x: readonly number[],
  h = 1e-5,
): number[] {
  assertStep(h);
  return x.map((xi, i) => {
    assertFinite(xi, `x[${i}]`);
    const step = h * Math.max(1, Math.abs(xi));
    const plus = x.slice();
    const minus = x.slice();
    plus[i] = xi + step;
    minus[i] = xi - step;
    // Divide by the distance actually represented in floating point, not by 2 * step.
    const width = xi + step - (xi - step);
    return (
      (assertFinite(f(plus), `f near x[${i}]`) - assertFinite(f(minus), `f near x[${i}]`)) / width
    );
  });
}

/**
 * Jacobian of a vector-valued function by central differences. Row i, column j holds the derivative of
 * output i with respect to input j.
 */
export function numericalJacobian(
  f: (x: number[]) => number[],
  x: readonly number[],
  h = 1e-5,
): number[][] {
  const outputs = f(x.slice()).length;
  return Array.from({ length: outputs }, (_, i) =>
    numericalGradient(
      (v) => {
        const out = f(v);
        assert(out.length === outputs, 'The function changed its number of outputs.');
        return out[i] ?? NaN;
      },
      x,
      h,
    ),
  );
}

/** |a - b| relative to the larger of the two, but never divided by less than 1. */
export const gradientError = (a: number, b: number) =>
  Math.abs(a - b) / Math.max(1, Math.abs(a), Math.abs(b));
