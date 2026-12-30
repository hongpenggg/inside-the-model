const MINUS = '\u2212';

/** Fixed-width number for display: true minus sign, and scientific notation outside a readable range. */
export function fmt(x: number, digits = 3): string {
  if (Number.isNaN(x)) return 'undefined';
  if (x === Infinity) return '∞';
  if (x === -Infinity) return `${MINUS}∞`;
  const abs = Math.abs(x);
  const body =
    abs !== 0 && (abs >= 1e6 || abs < 0.5 * 10 ** -digits)
      ? abs.toExponential(2).replace('e+', 'e').replace('-', MINUS)
      : abs.toFixed(digits);
  return x < 0 ? MINUS + body : body;
}

/** For grid cells, where width must not vary: a value too small to show reads as nearly zero. */
export const fmtCell = (x: number, digits = 3) =>
  x !== 0 && Math.abs(x) < 0.5 * 10 ** -digits ? '≈0' : fmt(x, digits);

export const fmtInt = (x: number) => x.toLocaleString('en-US', { maximumFractionDigits: 0 });
export const fmtPercent = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
export const fmtVec = (xs: readonly number[], digits = 2) =>
  `[${xs.map((x) => fmt(x, digits)).join(', ')}]`;
export const cx = (...parts: (string | false | null | undefined)[]) =>
  parts.filter(Boolean).join(' ');
