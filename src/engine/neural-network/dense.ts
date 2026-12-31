/**
 * A dense (fully connected) layer.
 *
 * Conventions: `weights[j][i]` connects input i to neuron j, so weights has shape [outputs, inputs].
 * For one example x is a column vector and z = W x + b, a = phi(z). In a batch each ROW of X is one
 * example, so Z = X W^T + b has shape [examples, outputs].
 */
import { getActivation, type ActivationId } from '../activations';
import { assert, at } from '../core/validation';

export interface DenseParams {
  weights: number[][];
  bias: number[];
}

export interface DenseOptions {
  activation: ActivationId;
  /** Used by leaky ReLU only. */
  leakySlope?: number;
}

export interface NeuronTrace {
  terms: { weight: number; input: number; product: number; runningSum: number }[];
  /** Sum of the products, before the bias. */
  weightedSum: number;
  bias: number;
  z: number;
  a: number;
}

export interface DenseTrace {
  z: number[];
  a: number[];
  neurons: NeuronTrace[];
}

/** Checks shapes and returns [inputs, outputs]. */
export function denseShape({ weights, bias }: DenseParams): [number, number] {
  const inputs = weights[0]?.length ?? 0;
  assert(
    weights.length > 0 && inputs > 0,
    'A dense layer needs at least one neuron and one input.',
  );
  assert(
    weights.every((row) => row.length === inputs),
    'Every neuron in a layer needs the same number of weights.',
  );
  assert(
    bias.length === weights.length,
    `Each neuron has one bias: the layer has ${weights.length} neurons but ${bias.length} biases.`,
  );
  return [inputs, weights.length];
}

const checkInput = (x: readonly number[], inputs: number) => {
  assert(
    x.length === inputs,
    `The layer expects ${inputs} inputs, one per weight in each neuron, but received ${x.length}.`,
  );
  assert(x.every(Number.isFinite), 'Every input must be a finite number.');
};

const finite = (v: number) => {
  assert(Number.isFinite(v), 'The layer produced a number too large to represent.');
  return v;
};

export function denseForward(
  layer: DenseParams,
  x: readonly number[],
  { activation, leakySlope }: DenseOptions,
): DenseTrace {
  const [inputs] = denseShape(layer);
  checkInput(x, inputs);
  const phi = getActivation(activation, { slope: leakySlope });
  const neurons = layer.weights.map((row, j): NeuronTrace => {
    let runningSum = 0;
    const terms = row.map((weight, i) => {
      const input = at(x, i);
      const product = weight * input;
      runningSum += product;
      return { weight, input, product, runningSum };
    });
    const bias = at(layer.bias, j);
    const z = finite(runningSum + bias);
    return { terms, weightedSum: runningSum, bias, z, a: finite(phi.f(z)) };
  });
  return { z: neurons.map((n) => n.z), a: neurons.map((n) => n.a), neurons };
}

/** Batched forward pass without per-term traces. Rows of X are examples. */
export function denseForwardBatch(
  layer: DenseParams,
  X: readonly (readonly number[])[],
  { activation, leakySlope }: DenseOptions,
): { z: number[][]; a: number[][] } {
  const [inputs] = denseShape(layer);
  assert(X.length > 0, 'The batch is empty.');
  const phi = getActivation(activation, { slope: leakySlope });
  const z = X.map((x) => {
    checkInput(x, inputs);
    return layer.weights.map((row, j) => {
      let sum = layer.bias[j] as number;
      for (let i = 0; i < inputs; i++) sum += (row[i] as number) * (x[i] as number);
      return finite(sum);
    });
  });
  return { z, a: z.map((row) => row.map((v) => finite(phi.f(v)))) };
}
