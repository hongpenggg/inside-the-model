import { assert, mean } from '../core';
import { colsOf, rowsOf, type Matrix } from '../linear-algebra';

/** Learned scale and shift, one of each per feature. */
export interface NormParams {
  gain: number[];
  bias: number[];
}

export const DEFAULT_NORM_EPS = 1e-5;

export const initNorm = (width: number): NormParams => ({
  gain: Array.from({ length: width }, () => 1),
  bias: Array.from({ length: width }, () => 0),
});

export interface LayerNormTrace {
  /** One value per row (position): the mean over that row's features. */
  mean: number[];
  /** Population variance over the features (divides by d, not d - 1), as in PyTorch. */
  variance: number[];
  /** sqrt(variance + eps). */
  std: number[];
  /** (x - mean) / std. */
  normalized: number[][];
  /** gain * normalized + bias. */
  output: number[][];
}

/**
 * Layer normalization (Ba et al. 2016, arXiv 1607.06450) of each row over its features. Rows never
 * see each other, so it behaves the same for any batch or sequence length.
 */
export function layerNorm(x: Matrix, params: NormParams, eps = DEFAULT_NORM_EPS): LayerNormTrace {
  const width = colsOf(x);
  assert(rowsOf(x) > 0 && width > 0, 'LayerNorm needs at least one row and one feature.');
  assert(
    params.gain.length === width && params.bias.length === width,
    `LayerNorm needs one gain and one bias per feature (${width}).`,
  );
  assert(eps >= 0, 'eps cannot be negative.');
  const means = x.map((row) => mean(row));
  const variance = x.map((row, i) => mean(row.map((v) => (v - (means[i] ?? 0)) ** 2)));
  const std = variance.map((v) => Math.sqrt(v + eps));
  assert(
    std.every((s) => s > 0),
    'A row is constant and eps is 0, so LayerNorm would divide by zero.',
  );
  const normalized = x.map((row, i) => row.map((v) => (v - (means[i] ?? 0)) / (std[i] ?? 1)));
  const output = normalized.map((row) =>
    row.map((v, j) => v * (params.gain[j] ?? 1) + (params.bias[j] ?? 0)),
  );
  return { mean: means, variance, std, normalized, output };
}

export interface RmsNormTrace {
  /** Mean of the squares of each row. No mean is subtracted. */
  meanSquare: number[];
  /** sqrt(meanSquare + eps). */
  rms: number[];
  normalized: number[][];
  output: number[][];
}

/** Root mean square normalization (Zhang and Sennrich 2019, arXiv 1910.07467): no mean, no bias. */
export function rmsNorm(x: Matrix, gain: readonly number[], eps = DEFAULT_NORM_EPS): RmsNormTrace {
  const width = colsOf(x);
  assert(rowsOf(x) > 0 && width > 0, 'RMSNorm needs at least one row and one feature.');
  assert(gain.length === width, `RMSNorm needs one gain per feature (${width}).`);
  assert(eps >= 0, 'eps cannot be negative.');
  const meanSquare = x.map((row) => mean(row.map((v) => v * v)));
  const rms = meanSquare.map((v) => Math.sqrt(v + eps));
  assert(
    rms.every((s) => s > 0),
    'A row is all zeros and eps is 0, so RMSNorm would divide by zero.',
  );
  const normalized = x.map((row, i) => row.map((v) => v / (rms[i] ?? 1)));
  const output = normalized.map((row) => row.map((v, j) => v * (gain[j] ?? 1)));
  return { meanSquare, rms, normalized, output };
}
