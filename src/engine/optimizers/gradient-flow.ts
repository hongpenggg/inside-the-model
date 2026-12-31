/**
 * Vanishing and exploding gradients, measured: a chain of identical-width layers h' = act(W h) is run
 * forwards on a random input, then a gradient of length 1 is pushed back from the last layer by
 * multiplying with each layer's local derivative and weight matrix.
 */
import { sigmoid } from '../core/numeric';
import { createRng } from '../core/random';
import { at, assert } from '../core/validation';

export const ACTIVATIONS = ['linear', 'tanh', 'sigmoid', 'relu'] as const;
export type Activation = (typeof ACTIVATIONS)[number];

const ACT: Record<Activation, { f(z: number): number; df(z: number): number }> = {
  linear: { f: (z) => z, df: () => 1 },
  tanh: { f: Math.tanh, df: (z) => 1 - Math.tanh(z) ** 2 },
  sigmoid: { f: sigmoid, df: (z) => sigmoid(z) * (1 - sigmoid(z)) },
  // The derivative at exactly 0 is taken as 0, as PyTorch does.
  relu: { f: (z) => Math.max(0, z), df: (z) => (z > 0 ? 1 : 0) },
};

export interface FlowLayer {
  /** 1 is the layer nearest the input. */
  layer: number;
  /** Length of the gradient with respect to this layer's input. */
  gradNorm: number;
  /** gradNorm divided by the length arriving from the layer above. */
  factor: number;
  /** Mean of the activation derivative over the layer's units. */
  meanSlope: number;
  /** Root-mean-square activation coming out of the layer. */
  activationRms: number;
}

export interface GradientFlow {
  /** Ordered from the input (layer 1) to the output. */
  layers: FlowLayer[];
  /** gradient length at the input divided by the length at the output, which is 1. */
  overall: number;
}

/**
 * Weights are independent normals with standard deviation scale / sqrt(width), so `scale` is the
 * factor by which one linear layer stretches a typical vector.
 */
export function gradientFlow({
  depth,
  activation,
  scale,
  width = 16,
  seed = 0,
}: {
  depth: number;
  activation: Activation;
  scale: number;
  width?: number;
  seed?: number;
}): GradientFlow {
  assert(Number.isInteger(depth) && depth >= 1, 'The chain needs at least one layer.');
  assert(scale > 0, 'The weight scale must be greater than 0.');
  const rng = createRng(seed);
  const { f, df } = ACT[activation];
  const normal = () => Array.from({ length: width }, () => rng.normal());
  const dot = (a: readonly number[], b: readonly number[]) =>
    a.reduce((s, x, i) => s + x * at(b, i), 0);

  let h = normal();
  const forward = Array.from({ length: depth }, () => {
    const W = Array.from({ length: width }, () =>
      normal().map((w) => (w * scale) / Math.sqrt(width)),
    );
    const z = W.map((row) => dot(row, h));
    h = z.map(f);
    return { W, z, rms: Math.sqrt(dot(h, h) / width) };
  });

  const seedGrad = normal();
  const length = Math.hypot(...seedGrad);
  let g = seedGrad.map((x) => x / length);
  const layers: FlowLayer[] = [];
  for (let l = depth - 1; l >= 0; l--) {
    const { W, z, rms } = at(forward, l);
    const slopes = z.map(df);
    const local = g.map((x, i) => x * at(slopes, i));
    const above = Math.hypot(...g);
    // W transposed times the locally scaled gradient.
    g = Array.from({ length: width }, (_, j) =>
      W.reduce((s, row, i) => s + at(row, j) * at(local, i), 0),
    );
    const gradNorm = Math.hypot(...g);
    layers.unshift({
      layer: l + 1,
      gradNorm,
      factor: above > 0 ? gradNorm / above : 0,
      meanSlope: slopes.reduce((a, b) => a + b, 0) / width,
      activationRms: rms,
    });
  }
  return { layers, overall: at(layers, 0).gradNorm };
}
