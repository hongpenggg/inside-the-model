import { assert, at, clamp } from '../core';

export type Vector = readonly number[];

function sameLength(a: Vector, b: Vector) {
  assert(
    a.length === b.length,
    `Vectors must have the same length (got ${a.length} and ${b.length}).`,
  );
}

export function add(a: Vector, b: Vector): number[] {
  sameLength(a, b);
  return a.map((x, i) => x + at(b, i));
}
export function subtract(a: Vector, b: Vector): number[] {
  sameLength(a, b);
  return a.map((x, i) => x - at(b, i));
}
export const scale = (a: Vector, k: number): number[] => a.map((x) => x * k);
export function dot(a: Vector, b: Vector): number {
  sameLength(a, b);
  return a.reduce((acc, x, i) => acc + x * at(b, i), 0);
}
export const norm = (a: Vector): number => Math.hypot(...a);

/** Cosine similarity, or null when either vector is zero and the angle is undefined. */
export function cosineSimilarity(a: Vector, b: Vector): number | null {
  const denominator = norm(a) * norm(b);
  const numerator = dot(a, b);
  return denominator === 0 ? null : clamp(numerator / denominator, -1, 1);
}

/** Angle in radians in [0, pi], or null when either vector is zero. */
export function angleBetween(a: Vector, b: Vector): number | null {
  const c = cosineSimilarity(a, b);
  return c === null ? null : Math.acos(c);
}

/** Orthogonal projection of a onto b, or null when b is the zero vector. */
export function project(a: Vector, b: Vector): number[] | null {
  const bb = dot(b, b);
  const ab = dot(a, b);
  return bb === 0 ? null : scale(b, ab / bb);
}
