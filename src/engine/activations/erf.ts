/**
 * Error function to close to double precision. Math has no erf, and the common polynomial shortcuts are
 * only good to about 1e-7, so this uses a power series near 0 and a continued fraction in the tails.
 */
const TWO_OVER_SQRT_PI = 2 / Math.sqrt(Math.PI);
const SERIES_LIMIT = 2.5;

/** erf(x) = 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1)). */
function series(x: number): number {
  const x2 = x * x;
  let power = x;
  let total = x;
  for (let n = 1; n < 100; n++) {
    power *= -x2 / n;
    const term = power / (2 * n + 1);
    total += term;
    if (Math.abs(term) < 1e-18) break;
  }
  return TWO_OVER_SQRT_PI * total;
}

/** erfc for x > 2.5: exp(-x^2)/sqrt(pi) divided by x + (1/2)/(x + 1/(x + (3/2)/(x + ...))). */
function continuedFraction(x: number): number {
  let tail = x;
  for (let k = 80; k >= 1; k--) tail = x + k / 2 / tail;
  return Math.exp(-x * x) / (Math.sqrt(Math.PI) * tail);
}

export function erf(x: number): number {
  if (Math.abs(x) <= SERIES_LIMIT) return series(x);
  return Math.sign(x) * (1 - continuedFraction(Math.abs(x)));
}

/** 1 - erf(x), keeping relative precision where the result is tiny. */
export function erfc(x: number): number {
  if (x > SERIES_LIMIT) return continuedFraction(x);
  return 1 - erf(x);
}
