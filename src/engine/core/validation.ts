/** Thrown for invalid shapes, ranges or non-finite values. The message is shown to users. */
export class EngineError extends Error {
  override name = 'EngineError';
}

export function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new EngineError(message);
}

export function assertFinite(value: number, label = 'value'): number {
  assert(Number.isFinite(value), `${label} is not a finite number (got ${value}).`);
  return value;
}

/** Index with a bounds check, so out-of-range access fails loudly instead of yielding undefined. */
export function at<T>(xs: readonly T[], i: number): T {
  const value = xs[i];
  assert(
    i >= 0 && i < xs.length && value !== undefined,
    `Index ${i} is out of range 0..${xs.length - 1}.`,
  );
  return value;
}
