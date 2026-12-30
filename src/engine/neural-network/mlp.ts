/**
 * A multilayer perceptron stored as plain JSON.
 *
 * Conventions
 * - sizes = [inputs, hidden..., outputs], so there are sizes.length - 1 layers.
 * - layers[l].weights[j][i] connects unit i of the previous layer to unit j: shape [out, in].
 * - Batches are matrices whose ROWS are examples: X is [N, inputs], the output is [N, outputs].
 * - Every layer except the last uses `hidden`; the last uses `output`.
 *
 * Gradient convention (batch average)
 * - You pass backward() one row per example holding the gradient of THAT example's loss l_n, either
 *   with respect to the output a (`dOutput`) or to the last layer's z (`dZ`, e.g. probabilities minus
 *   one-hot targets for softmax cross-entropy). Do not divide by N yourself.
 * - It returns the gradient of L = (1/N) sum_n l_n for every weight and bias.
 * - `delta` and `dInput` are per example and are NOT divided by N: delta[n] is dl_n / dz.
 */
import { getActivation, type ActivationId } from '../activations';
import { createRng } from '../core/random';
import { assert, at } from '../core/validation';
import { denseForwardBatch, denseShape, type DenseParams } from './dense';
import { initDense, initSchemeFor, type InitScheme } from './init';

export interface Mlp {
  sizes: number[];
  hidden: ActivationId;
  output: ActivationId;
  leakySlope?: number;
  layers: DenseParams[];
}

export interface MlpLayerTrace {
  /** [N, in]: what the layer received. */
  input: number[][];
  /** [N, out]: before the activation. */
  z: number[][];
  /** [N, out]: after the activation. */
  a: number[][];
  activation: ActivationId;
}

export interface MlpTrace {
  layers: MlpLayerTrace[];
  /** The last layer's a. */
  output: number[][];
}

export interface MlpLayerGradients {
  weights: number[][];
  bias: number[];
  /** [N, out]: dl_n / dz for each example. */
  delta: number[][];
}

export interface MlpGradients {
  layers: MlpLayerGradients[];
  /** [N, inputs]: dl_n / dx for each example. */
  dInput: number[][];
}

export type Upstream =
  | { dOutput: readonly (readonly number[])[] }
  | {
      dZ: readonly (readonly number[])[];
    };

export interface InitMlpOptions {
  sizes: readonly number[];
  /** Hidden layers. */
  activation: ActivationId;
  outputActivation?: ActivationId;
  seed: number;
  /** Defaults to He for ReLU-like activations and Xavier otherwise, chosen per layer. */
  init?: InitScheme;
  leakySlope?: number;
  /** Spread of random biases. 0, the default, starts every bias at 0. */
  biasStd?: number;
}

export function initMlp({
  sizes,
  activation,
  outputActivation = 'identity',
  seed,
  init,
  leakySlope,
  biasStd = 0,
}: InitMlpOptions): Mlp {
  assert(sizes.length >= 2, 'A network needs at least an input size and an output size.');
  const rng = createRng(seed);
  const layers = sizes.slice(1).map((out, l) => {
    const phi = l === sizes.length - 2 ? outputActivation : activation;
    const layer = initDense(at(sizes, l), out, init ?? initSchemeFor(phi), rng);
    return biasStd === 0 ? layer : { ...layer, bias: layer.bias.map(() => rng.normal(0, biasStd)) };
  });
  return {
    sizes: [...sizes],
    hidden: activation,
    output: outputActivation,
    ...(leakySlope === undefined ? {} : { leakySlope }),
    layers,
  };
}

export const layerActivation = (mlp: Mlp, l: number): ActivationId =>
  l === mlp.layers.length - 1 ? mlp.output : mlp.hidden;

export const countParameters = (mlp: Mlp) =>
  mlp.layers.reduce((n, l) => n + l.weights.length * ((l.weights[0]?.length ?? 0) + 1), 0);

export function forward(mlp: Mlp, X: readonly (readonly number[])[]): MlpTrace {
  assert(mlp.layers.length > 0, 'The network has no layers.');
  const layers: MlpLayerTrace[] = [];
  let input = X.map((row) => [...row]);
  for (let l = 0; l < mlp.layers.length; l++) {
    const layer = at(mlp.layers, l);
    const [inputs, outputs] = denseShape(layer);
    assert(
      inputs === mlp.sizes[l] && outputs === mlp.sizes[l + 1],
      `Layer ${l + 1} has shape ${outputs}×${inputs}, which does not match the sizes ${mlp.sizes.join(', ')}.`,
    );
    const activation = layerActivation(mlp, l);
    const { z, a } = denseForwardBatch(layer, input, { activation, leakySlope: mlp.leakySlope });
    layers.push({ input, z, a, activation });
    input = a;
  }
  return { layers, output: input };
}

export function backward(mlp: Mlp, trace: MlpTrace, upstream: Upstream): MlpGradients {
  const N = trace.output.length;
  const outputs = at(mlp.sizes, mlp.sizes.length - 1);
  const seed = 'dZ' in upstream ? upstream.dZ : upstream.dOutput;
  assert(
    seed.length === N && seed.every((row) => row.length === outputs),
    `The upstream gradient must have shape [${N}, ${outputs}], one row per example.`,
  );
  const layers = new Array<MlpLayerGradients>(mlp.layers.length);
  let downstream: readonly (readonly number[])[] = seed;
  for (let l = mlp.layers.length - 1; l >= 0; l--) {
    const { weights } = at(mlp.layers, l);
    const { input, z, activation } = at(trace.layers, l);
    const phi = getActivation(activation, { slope: mlp.leakySlope });
    const isSeedZ = l === mlp.layers.length - 1 && 'dZ' in upstream;
    const delta = downstream.map((row, n) =>
      row.map((g, j) => (isSeedZ ? g : g * phi.derivative(at(z, n)[j] as number))),
    );
    const inputs = at(mlp.sizes, l);
    const gw = weights.map(() => new Array<number>(inputs).fill(0));
    const gb = new Array<number>(weights.length).fill(0);
    const dIn = delta.map(() => new Array<number>(inputs).fill(0));
    for (let n = 0; n < N; n++) {
      const x = at(input, n);
      const d = at(delta, n);
      const out = at(dIn, n);
      for (let j = 0; j < weights.length; j++) {
        const dj = d[j] as number;
        const row = at(weights, j);
        const g = at(gw, j);
        gb[j] = (gb[j] as number) + dj / N;
        for (let i = 0; i < inputs; i++) {
          g[i] = (g[i] as number) + (dj * (x[i] as number)) / N;
          out[i] = (out[i] as number) + dj * (row[i] as number);
        }
      }
    }
    layers[l] = { weights: gw, bias: gb, delta };
    downstream = dIn;
  }
  return { layers, dInput: downstream.map((row) => [...row]) };
}

/** A new network one gradient-descent step away: every parameter minus learningRate times gradient. */
export function sgdStep(mlp: Mlp, grads: MlpGradients, learningRate: number): Mlp {
  return {
    ...mlp,
    layers: mlp.layers.map((layer, l) => {
      const g = at(grads.layers, l);
      return {
        weights: layer.weights.map((row, j) =>
          row.map((w, i) => w - learningRate * (at(g.weights, j)[i] as number)),
        ),
        bias: layer.bias.map((b, j) => b - learningRate * at(g.bias, j)),
      };
    }),
  };
}

/** All parameters (or gradients) as one list: layer by layer, the weights row by row, then the biases. */
export const flattenParameters = (layers: readonly DenseParams[]): number[] =>
  layers.flatMap((l) => [...l.weights.flat(), ...l.bias]);

/** A copy of the network with its parameters replaced, in the order flattenParameters uses. */
export function withParameters(mlp: Mlp, params: readonly number[]): Mlp {
  assert(
    params.length === countParameters(mlp),
    `The network has ${countParameters(mlp)} parameters, but ${params.length} were given.`,
  );
  let k = 0;
  const take = () => at(params, k++);
  return {
    ...mlp,
    layers: mlp.layers.map((l) => ({
      weights: l.weights.map((row) => row.map(take)),
      bias: l.bias.map(take),
    })),
  };
}
