export interface Scale {
  (value: number): number;
  invert(pixel: number): number;
  domain: readonly [number, number];
  range: readonly [number, number];
}

/** Linear map from data values to pixels. A zero-width domain is widened so it never divides by 0. */
export function linearScale(
  domain: readonly [number, number],
  range: readonly [number, number],
): Scale {
  const [d0, rawD1] = domain;
  const d1 = rawD1 === d0 ? d0 + 1 : rawD1;
  const [r0, r1] = range;
  const k = (r1 - r0) / (d1 - d0);
  return Object.assign((v: number) => r0 + (v - d0) * k, {
    invert: (p: number) => d0 + (p - r0) / k,
    domain: [d0, d1] as const,
    range,
  });
}

/** Round tick values (steps of 1, 2 or 5 times a power of ten) covering the domain. */
export function ticks([min, max]: readonly [number, number], count = 6): number[] {
  const span = max - min;
  if (!(span > 0) || !Number.isFinite(span)) return [min];
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const error = raw / power;
  const step = power * (error >= 7.07 ? 10 : error >= 3.16 ? 5 : error >= 1.41 ? 2 : 1);
  const out: number[] = [];
  for (let i = Math.ceil(min / step - 1e-9); i * step <= max + step * 1e-9; i++) {
    out.push(Number((i * step).toPrecision(12)));
  }
  return out;
}

/** Min and max of the finite values, padded by a fraction of the span. */
export function extent(values: readonly number[], pad = 0): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (lo > hi) return [0, 1];
  const p = (hi - lo || Math.abs(hi) || 1) * pad;
  return [lo - p, hi + p];
}
