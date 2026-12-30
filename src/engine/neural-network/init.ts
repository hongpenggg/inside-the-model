/**
 * Random starting weights. Both schemes draw from a normal distribution with mean 0 and set biases to 0.
 * - Xavier (Glorot): variance 2 / (inputs + outputs). Suits tanh, sigmoid and linear layers.
 * - He (Kaiming): variance 2 / inputs. Suits ReLU and its relatives, which zero about half the signal.
 */
import type { ActivationId } from '../activations';
import type { Rng } from '../core/random';
import { assert } from '../core/validation';
import type { DenseParams } from './dense';

export type InitScheme = 'xavier' | 'he';

export const initSchemeFor = (activation: ActivationId): InitScheme =>
  activation === 'sigmoid' || activation === 'tanh' || activation === 'identity' ? 'xavier' : 'he';

export function initStd(scheme: InitScheme, inputs: number, outputs: number): number {
  return Math.sqrt(2 / (scheme === 'he' ? inputs : inputs + outputs));
}

export function initDense(
  inputs: number,
  outputs: number,
  scheme: InitScheme,
  rng: Rng,
): DenseParams {
  assert(
    Number.isInteger(inputs) && inputs > 0 && Number.isInteger(outputs) && outputs > 0,
    `Layer sizes must be whole numbers above 0 (got ${inputs} and ${outputs}).`,
  );
  const std = initStd(scheme, inputs, outputs);
  return {
    weights: Array.from({ length: outputs }, () =>
      Array.from({ length: inputs }, () => rng.normal(0, std)),
    ),
    bias: new Array<number>(outputs).fill(0),
  };
}
