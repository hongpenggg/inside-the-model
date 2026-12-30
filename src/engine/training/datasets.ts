/**
 * Two-class datasets in the plane, drawn from a seed. Coordinates lie roughly in [-1.3, 1.3] so that
 * no feature scaling is needed. Noise is Gaussian jitter added to the positions after the labels are
 * fixed, so a noisy point can end up on the wrong side of the true boundary.
 */
import { createRng, type Rng } from '../core/random';
import { assert, at } from '../core/validation';

export const DATASET_KINDS = ['linear', 'xor', 'circles', 'moons', 'spirals'] as const;
export type DatasetKind = (typeof DATASET_KINDS)[number];

export const DATASET_LABELS: Record<DatasetKind, string> = {
  linear: 'Linear',
  xor: 'XOR',
  circles: 'Circles',
  moons: 'Moons',
  spirals: 'Spirals',
};

export interface DataConfig {
  dataset: DatasetKind;
  /** Total number of points, training and validation together. */
  points: number;
  /** Standard deviation of the jitter. */
  noise: number;
  seed: number;
  /** Share of the points held out for validation. */
  validationFraction: number;
}

export interface Points {
  x: [number, number][];
  /** 0 or 1. */
  y: number[];
}

export interface Dataset {
  train: Points;
  validation: Points;
}

export const DATA_LIMITS = {
  points: [10, 1000],
  noise: [0, 0.6],
  validationFraction: [0.1, 0.8],
} as const;

/** A point of the clean shape for one class. */
function sample(kind: DatasetKind, label: number, rng: Rng): [number, number] {
  if (kind === 'linear') {
    // Rejection sampling: a margin of 0.1 around the true line 0.8 x1 + 0.6 x2 = 0.
    for (;;) {
      const a = rng.uniform(-1, 1);
      const b = rng.uniform(-1, 1);
      const d = 0.8 * a + 0.6 * b;
      if (Math.abs(d) > 0.1 && Number(d > 0) === label) return [a, b];
    }
  }
  if (kind === 'xor') {
    // Class 1 sits in the two quadrants where the coordinates have opposite signs.
    const a = rng.uniform(0.1, 1) * (rng.next() < 0.5 ? -1 : 1);
    const b = rng.uniform(0.1, 1) * Math.sign(a) * (label === 1 ? -1 : 1);
    return [a, b];
  }
  if (kind === 'circles') {
    const angle = rng.uniform(0, 2 * Math.PI);
    const r = (label === 1 ? 0.4 : 1) + rng.uniform(-0.08, 0.08);
    return [r * Math.cos(angle), r * Math.sin(angle)];
  }
  if (kind === 'moons') {
    const t = rng.uniform(0, Math.PI);
    const [a, b] = label === 0 ? [Math.cos(t), Math.sin(t)] : [1 - Math.cos(t), 0.5 - Math.sin(t)];
    return [0.85 * (a - 0.5), 0.85 * (b - 0.25)];
  }
  // Two spiral arms, one the other turned half way round.
  const t = rng.uniform(0.15, 1);
  const angle = 3 * Math.PI * t + label * Math.PI;
  return [1.2 * t * Math.cos(angle), 1.2 * t * Math.sin(angle)];
}

/** The classes alternate, then the points are shuffled and the last share is held out. */
export function makeDataset({
  dataset,
  points,
  noise,
  seed,
  validationFraction,
}: DataConfig): Dataset {
  const inRange = (v: number, [lo, hi]: readonly [number, number]) => v >= lo && v <= hi;
  assert(DATASET_KINDS.includes(dataset), `There is no dataset called "${dataset}".`);
  assert(
    Number.isInteger(points) && inRange(points, DATA_LIMITS.points),
    `Use ${DATA_LIMITS.points[0]} to ${DATA_LIMITS.points[1]} points (got ${points}).`,
  );
  assert(inRange(noise, DATA_LIMITS.noise), `Noise must be from 0 to 0.6 (got ${noise}).`);
  assert(
    inRange(validationFraction, DATA_LIMITS.validationFraction),
    `The validation share must be from 0.1 to 0.8 (got ${validationFraction}).`,
  );
  const rng = createRng(seed);
  const all = rng.shuffle(
    Array.from({ length: points }, (_, i) => {
      const y = i % 2;
      const [a, b] = sample(dataset, y, rng);
      return { x: [a + rng.normal(0, noise), b + rng.normal(0, noise)] as [number, number], y };
    }),
  );
  const held = Math.round(points * validationFraction);
  const part = (from: number, to: number): Points => ({
    x: Array.from({ length: to - from }, (_, i) => at(all, from + i).x),
    y: Array.from({ length: to - from }, (_, i) => at(all, from + i).y),
  });
  return { train: part(0, points - held), validation: part(points - held, points) };
}
