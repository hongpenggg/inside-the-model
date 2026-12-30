import { assert, at } from './validation';

export interface Rng {
  /** Uniform in [0, 1). */
  next(): number;
  uniform(min: number, max: number): number;
  /** Standard normal scaled to the given mean and standard deviation (Box-Muller). */
  normal(mean?: number, std?: number): number;
  /** Integer in [0, n). */
  int(n: number): number;
  /** A shuffled copy (Fisher-Yates). */
  shuffle<T>(xs: readonly T[]): T[];
  /** Index drawn from a normalised probability vector. */
  categorical(p: readonly number[]): number;
}

/** Deterministic generator (mulberry32). The same seed always yields the same stream. */
export function createRng(seed: number): Rng {
  let state = seed >>> 0;
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const int = (n: number) => Math.floor(next() * n);
  return {
    next,
    int,
    uniform: (min, max) => min + (max - min) * next(),
    normal: (mean = 0, std = 1) => {
      const u = 1 - next();
      const v = next();
      return mean + std * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    },
    shuffle: (xs) => {
      const out = [...xs];
      for (let i = out.length - 1; i > 0; i--) {
        const j = int(i + 1);
        const tmp = at(out, i);
        out[i] = at(out, j);
        out[j] = tmp;
      }
      return out;
    },
    categorical: (p) => {
      assert(p.length > 0, 'Cannot sample from an empty distribution.');
      let r = next();
      for (let i = 0; i < p.length; i++) {
        r -= at(p, i);
        if (r < 0) return i;
      }
      // Rounding can leave a sliver of mass: return the last outcome with non-zero probability.
      return p.findLastIndex((v) => v > 0);
    },
  };
}
