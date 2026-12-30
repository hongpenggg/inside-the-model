import { assert, at, createRng, softmax } from '../core';

export interface SamplingOptions {
  temperature: number;
  /** Keep only the k highest logits. 0 keeps all of them. */
  topK?: number;
  /** Keep the smallest set of most likely tokens whose probability reaches p (nucleus). 1 keeps all. */
  topP?: number;
  /** Take the highest logit instead of drawing at random. */
  greedy?: boolean;
}

export interface SampleTrace {
  logits: number[];
  /** logits / temperature. */
  scaled: number[];
  /** Which tokens survive top-k and top-p. */
  kept: boolean[];
  /** scaled, with -Infinity for removed tokens. */
  filtered: number[];
  /** softmax of filtered. */
  probabilities: number[];
  /** The uniform number in [0, 1) used for the draw, or null for greedy choice. */
  draw: number | null;
  chosen: number;
}

/** Indices from the largest value to the smallest. Equal values keep their original order. */
const ranking = (xs: readonly number[]) =>
  xs
    .map((_, i) => i)
    .sort((a, b) => (at(xs, b) === at(xs, a) ? a - b : at(xs, b) > at(xs, a) ? 1 : -1));

/** The index whose slice of the cumulative distribution contains u. */
export function inverseCdf(p: readonly number[], u: number): number {
  let cumulative = 0;
  for (let i = 0; i < p.length; i++) {
    cumulative += at(p, i);
    if (u < cumulative) return i;
  }
  return p.findLastIndex((x) => x > 0);
}

export function sampleLogits(
  logits: readonly number[],
  { temperature, topK = 0, topP = 1, greedy = false }: SamplingOptions,
  u: number,
): SampleTrace {
  assert(temperature > 0, `Temperature must be greater than 0 (got ${temperature}).`);
  assert(Number.isInteger(topK) && topK >= 0, 'Top-k must be a whole number, 0 or more.');
  assert(topP > 0 && topP <= 1, 'Top-p must be above 0 and at most 1.');
  const scaled = logits.map((z) => z / temperature);
  const order = ranking(scaled);
  let survivors = topK === 0 ? order : order.slice(0, topK);
  if (topP < 1) {
    const p = softmax(survivors.map((i) => at(scaled, i)));
    let mass = 0;
    let size = 0;
    while (size < p.length && mass < topP - 1e-12) mass += at(p, size++);
    survivors = survivors.slice(0, size);
  }
  const kept = logits.map((_, i) => survivors.includes(i));
  const filtered = scaled.map((z, i) => (kept[i] ? z : -Infinity));
  const probabilities = softmax(filtered);
  return {
    logits: [...logits],
    scaled,
    kept,
    filtered,
    probabilities,
    draw: greedy ? null : u,
    chosen: greedy ? at(order, 0) : inverseCdf(probabilities, u),
  };
}

/** The first n numbers of the seeded stream, one per generated token. */
export function draws(seed: number, n: number): number[] {
  const rng = createRng(seed);
  return Array.from({ length: n }, () => rng.next());
}
