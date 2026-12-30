import { centralDifference, defaultStep } from './finite-difference';
import type { ScalarFunction } from './functions';

/** Every value in the forward and backward pass through y = f(g(x)). */
export interface ChainTrace {
  x: number;
  /** u = g(x) */
  u: number;
  /** y = f(u) */
  y: number;
  /** du/dx = g'(x) */
  localInner: number;
  /** dy/du = f'(u) */
  localOuter: number;
  /** dy/dx = f'(u) g'(x) */
  product: number;
  /** Central difference of the whole composition. */
  numeric: number;
}

type Piece = Pick<ScalarFunction, 'f' | 'derivative'>;

/** Values that cannot be computed are NaN, never Infinity. */
const defined = (v: number) => (Number.isFinite(v) ? v : NaN);

export function chainRule(outer: Piece, inner: Piece, x: number): ChainTrace {
  const u = defined(inner.f(x));
  const y = defined(Number.isNaN(u) ? NaN : outer.f(u));
  const localInner = Number.isNaN(u) ? NaN : defined(inner.derivative(x));
  const localOuter = Number.isNaN(y) ? NaN : defined(outer.derivative(u));
  return {
    x,
    u,
    y,
    localInner,
    localOuter,
    product: defined(localOuter * localInner),
    // Either side of a pole can cancel to a plausible number, so check only where y exists.
    numeric: Number.isNaN(y)
      ? NaN
      : defined(centralDifference((t) => outer.f(inner.f(t)), x, defaultStep(x))),
  };
}
