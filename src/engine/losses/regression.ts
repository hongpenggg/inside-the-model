import { at, mean } from '../core';
import { assert } from '../core/validation';
import { assertPair, type ElementLoss } from './types';

export interface RegressionLoss extends ElementLoss {
  /** prediction - target. */
  residuals: number[];
  gradPredictions: number[];
  /** Always the negative of gradPredictions. */
  gradTargets: number[];
}

function regression(
  predictions: readonly number[],
  targets: readonly number[],
  term: (r: number) => number,
  slope: (r: number) => number,
): RegressionLoss {
  assertPair(predictions, targets, ['Predictions', 'Targets']);
  const n = predictions.length;
  const residuals = predictions.map((p, i) => p - at(targets, i));
  const contributions = residuals.map((r) => term(r) / n);
  const gradPredictions = residuals.map((r) => slope(r) / n);
  return {
    value: contributions.reduce((a, b) => a + b, 0),
    contributions,
    residuals,
    gradPredictions,
    gradTargets: gradPredictions.map((g) => 0 - g),
  };
}

/** Mean squared error: the mean of (p - t)^2. No factor of one half, so the gradient is 2r/n. */
export const mse = (predictions: readonly number[], targets: readonly number[]) =>
  regression(
    predictions,
    targets,
    (r) => r * r,
    (r) => 2 * r,
  );

/**
 * Mean absolute error: the mean of |p - t|. It has a corner where p = t. The subgradient used there
 * is 0, the choice PyTorch also makes.
 */
export const mae = (predictions: readonly number[], targets: readonly number[]) =>
  regression(predictions, targets, Math.abs, Math.sign);

export interface HingeLoss extends ElementLoss {
  /** label * score. A margin of at least 1 costs nothing. */
  margins: number[];
  gradScores: number[];
}

/**
 * Hinge loss: the mean of max(0, 1 - y s) for labels y of -1 or +1. At the kink (y s = 1) the
 * subgradient used is 0, the same as on the flat side.
 */
export function hinge(scores: readonly number[], labels: readonly number[]): HingeLoss {
  assertPair(scores, labels, ['Scores', 'Labels']);
  assert(
    labels.every((y) => y === 1 || y === -1),
    'Hinge loss needs labels of -1 or +1.',
  );
  const n = scores.length;
  const margins = scores.map((s, i) => s * at(labels, i));
  const contributions = margins.map((m) => Math.max(0, 1 - m) / n);
  return {
    value: contributions.reduce((a, b) => a + b, 0),
    contributions,
    margins,
    gradScores: margins.map((m, i) => (m < 1 ? 0 - at(labels, i) / n : 0)),
  };
}

export interface OutlierComparison {
  /** The element with the largest absolute residual. */
  index: number;
  mse: { with: number; without: number; share: number };
  mae: { with: number; without: number; share: number };
}

/** How much the single worst element moves each loss. `share` is its fraction of the total. */
export function outlierComparison(
  predictions: readonly number[],
  targets: readonly number[],
): OutlierComparison {
  const squared = mse(predictions, targets);
  const absolute = mae(predictions, targets);
  assert(predictions.length > 1, 'Comparing with and without an element needs at least two.');
  const sizes = squared.residuals.map(Math.abs);
  const index = sizes.indexOf(Math.max(...sizes));
  const describe = (r: RegressionLoss, term: (x: number) => number) => ({
    with: r.value,
    without: mean(r.residuals.filter((_, i) => i !== index).map(term)),
    share: r.value === 0 ? 0 : at(r.contributions, index) / r.value,
  });
  return {
    index,
    mse: describe(squared, (x) => x * x),
    mae: describe(absolute, Math.abs),
  };
}
