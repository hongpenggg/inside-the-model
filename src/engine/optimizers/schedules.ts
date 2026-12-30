import { assert } from '../core/validation';

export type Schedule =
  | { kind: 'constant' }
  /** Multiply the rate by `factor` every `every` steps. */
  | { kind: 'step'; every: number; factor: number }
  /** Half a cosine from the base rate to `floor` over `total` steps, then stays at `floor`. */
  | { kind: 'cosine'; total: number; floor?: number }
  /** Linear rise over `warmup` steps, then the cosine decay over the rest of `total`. */
  | { kind: 'warmup-cosine'; warmup: number; total: number; floor?: number };

function cosine(base: number, floor: number, progress: number): number {
  const p = Math.min(1, Math.max(0, progress));
  return floor + 0.5 * (base - floor) * (1 + Math.cos(Math.PI * p));
}

/**
 * The learning rate for update number `t`, counting from 0. During warm-up the rate is
 * base * (t + 1) / warmup, so the first step is not wasted at 0 and step warmup - 1 reaches `base`.
 */
export function learningRate(schedule: Schedule, t: number, base: number): number {
  if (schedule.kind === 'constant') return base;
  if (schedule.kind === 'step') {
    assert(schedule.every >= 1, 'Step decay needs an interval of at least 1 step.');
    return base * schedule.factor ** Math.floor(t / schedule.every);
  }
  const { total, floor = 0 } = schedule;
  assert(total >= 1, 'A schedule needs at least 1 step.');
  if (schedule.kind === 'cosine') return cosine(base, floor, t / total);
  const { warmup } = schedule;
  assert(warmup >= 0 && warmup < total, 'Warm-up must be shorter than the whole run.');
  if (t < warmup) return (base * (t + 1)) / warmup;
  return cosine(base, floor, (t - warmup) / (total - warmup));
}

/** Scales the whole gradient down when its length exceeds maxNorm, keeping its direction. */
export function clipByNorm(grad: readonly number[], maxNorm: number) {
  assert(maxNorm > 0, `The clipping threshold must be greater than 0 (got ${maxNorm}).`);
  const norm = Math.hypot(...grad);
  const clipped = norm > maxNorm;
  const scale = clipped ? maxNorm / norm : 1;
  return { grad: grad.map((g) => g * scale), norm, scale, clipped };
}
