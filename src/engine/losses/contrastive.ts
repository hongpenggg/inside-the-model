import { at, logSoftmax, range, sum } from '../core';
import { assert } from '../core/validation';

export interface InfoNce {
  /** Mean cross entropy over the rows, in nats. */
  value: number;
  /** Cosine similarity of anchor i (row) and positive j (column). */
  similarities: number[][];
  /** similarities / temperature. */
  logits: number[][];
  /** Softmax of each row of logits. */
  probabilities: number[][];
  /** Cross entropy of row i with target column i. */
  perExample: number[];
  /** perExample / N, which add up to value. */
  contributions: number[];
  /** d value / d similarity. */
  gradSimilarities: number[][];
  /** Gradients for the embeddings as given, through the normalisation. Orthogonal to each embedding. */
  gradAnchors: number[][];
  gradPositives: number[][];
}

const dotProduct = (a: readonly number[], b: readonly number[]) =>
  sum(a.map((x, i) => x * at(b, i)));

function normalise(v: readonly number[]) {
  const length = Math.hypot(...v);
  assert(length > 0, 'A zero embedding has no direction, so cosine similarity is undefined.');
  return { unit: v.map((x) => x / length), length };
}

/** Chain rule through u = a / |a|: remove the part of g along u, then divide by the length. */
function throughNorm(g: number[], { unit, length }: { unit: number[]; length: number }) {
  const along = dotProduct(g, unit);
  return g.map((x, i) => (x - along * at(unit, i)) / length);
}

/**
 * InfoNCE, one direction. There are N anchor and positive pairs. For anchor i the candidates are all N
 * positives: positive i is the correct one and the other N - 1 are negatives. The score is cosine
 * similarity divided by the temperature, and the loss is the mean cross entropy of the rows with the
 * diagonal as target.
 */
export function infoNce(
  anchors: readonly (readonly number[])[],
  positives: readonly (readonly number[])[],
  temperature: number,
): InfoNce {
  const n = anchors.length;
  assert(n >= 2, 'InfoNCE needs at least two pairs, or there is no negative to compare with.');
  assert(positives.length === n, 'There must be one positive for every anchor.');
  assert(temperature > 0, `Temperature must be greater than 0 (got ${temperature}).`);
  const dims = at(anchors, 0).length;
  assert(
    [...anchors, ...positives].every((v) => v.length === dims && v.every(Number.isFinite)),
    'Every embedding must have the same length and only finite numbers.',
  );
  const a = anchors.map(normalise);
  const b = positives.map(normalise);
  const similarities = a.map((x) => b.map((y) => dotProduct(x.unit, y.unit)));
  const logits = similarities.map((row) => row.map((s) => s / temperature));
  const logProbs = logits.map(logSoftmax);
  const probabilities = logProbs.map((row) => row.map(Math.exp));
  const perExample = logProbs.map((row, i) => 0 - at(row, i));
  const contributions = perExample.map((l) => l / n);
  const gradSimilarities = probabilities.map((row, i) =>
    row.map((p, j) => (p - (i === j ? 1 : 0)) / (n * temperature)),
  );
  // d value / d unit anchor i = sum over j of G[i][j] * unit positive j, and the reverse for positives.
  const gradAnchors = a.map((x, i) =>
    throughNorm(
      range(dims).map((d) => sum(b.map((y, j) => at(at(gradSimilarities, i), j) * at(y.unit, d)))),
      x,
    ),
  );
  const gradPositives = b.map((y, j) =>
    throughNorm(
      range(dims).map((d) => sum(a.map((x, i) => at(at(gradSimilarities, i), j) * at(x.unit, d)))),
      y,
    ),
  );
  return {
    value: sum(contributions),
    similarities,
    logits,
    probabilities,
    perExample,
    contributions,
    gradSimilarities,
    gradAnchors,
    gradPositives,
  };
}

/** The symmetric variant used by CLIP: the mean of the two directions. */
export const symmetricInfoNce = (
  anchors: readonly (readonly number[])[],
  positives: readonly (readonly number[])[],
  temperature: number,
) =>
  (infoNce(anchors, positives, temperature).value +
    infoNce(positives, anchors, temperature).value) /
  2;

export const fromAngle = (degrees: number): [number, number] => [
  Math.cos((degrees * Math.PI) / 180),
  Math.sin((degrees * Math.PI) / 180),
];
