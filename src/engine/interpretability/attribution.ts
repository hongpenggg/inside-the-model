/**
 * Input attribution: split one output into one number per input. All three methods describe the
 * function they are given. None of them can see how the training labels were made.
 */
import { sigmoid } from '../core/numeric';
import { assert, at } from '../core/validation';
import { backward, forward, layerActivation, type Mlp } from '../neural-network';
import type { Unit } from './capture';

/** A function of the inputs with its gradient. */
export interface ScalarModel {
  f(x: readonly number[]): number;
  grad(x: readonly number[]): number[];
}

/** One unit's value as a function of the network's input, with its exact gradient. */
export function unitModel(mlp: Mlp, { layer, unit }: Unit): ScalarModel {
  assert(
    layer >= 1 && layer <= mlp.layers.length && unit >= 0 && unit < at(mlp.sizes, layer),
    'That unit is not in the network.',
  );
  const head: Mlp = {
    ...mlp,
    sizes: mlp.sizes.slice(0, layer + 1),
    layers: mlp.layers.slice(0, layer),
    output: layerActivation(mlp, layer - 1),
  };
  return {
    f: (x) => at(at(forward(head, [x]).output, 0), unit),
    grad: (x) => {
      const trace = forward(head, [x]);
      const dOutput = [Array.from({ length: at(mlp.sizes, layer) }, (_, j) => Number(j === unit))];
      return at(backward(head, trace, { dOutput }).dInput, 0);
    },
  };
}

export type Target = 'logit' | 'probability';

/** The network's output: the logit z, or the probability sigmoid(z). */
export function outputModel(mlp: Mlp, target: Target): ScalarModel {
  const z = unitModel(mlp, { layer: mlp.layers.length, unit: 0 });
  if (target === 'logit') return z;
  return {
    f: (x) => sigmoid(z.f(x)),
    grad: (x) => {
      const p = sigmoid(z.f(x));
      return z.grad(x).map((g) => p * (1 - p) * g);
    },
  };
}

const sameLength = (x: readonly number[], baseline: readonly number[]) =>
  assert(x.length === baseline.length, 'The baseline needs one value for every input.');

/** Gradient at x times x. It has no baseline argument: zero is built into the product. */
export function gradientTimesInput(model: ScalarModel, x: readonly number[]): number[] {
  return model.grad(x).map((g, i) => g * at(x, i));
}

export interface IntegratedGradients {
  attributions: number[];
  /** f(x) - f(baseline): what the attributions should add up to. */
  difference: number;
  /** Sum of the attributions minus `difference`: the error of the numerical integral. */
  gap: number;
}

/**
 * Integrated gradients (Sundararajan, Taly and Yan, 2017): the gradient averaged along the straight
 * line from the baseline to x, times (x - baseline). The integral is approximated with the midpoint
 * rule on `steps` intervals.
 */
export function integratedGradients(
  model: ScalarModel,
  x: readonly number[],
  baseline: readonly number[],
  steps = 64,
): IntegratedGradients {
  sameLength(x, baseline);
  assert(Number.isInteger(steps) && steps >= 1, 'Use at least 1 integration step.');
  const total = x.map(() => 0);
  for (let k = 0; k < steps; k++) {
    const t = (k + 0.5) / steps;
    const g = model.grad(x.map((v, i) => at(baseline, i) + t * (v - at(baseline, i))));
    g.forEach((gi, i) => {
      total[i] = at(total, i) + gi / steps;
    });
  }
  const attributions = total.map((g, i) => g * (at(x, i) - at(baseline, i)));
  const difference = model.f(x) - model.f(baseline);
  return {
    attributions,
    difference,
    gap: attributions.reduce((a, b) => a + b, 0) - difference,
  };
}

/** How far the output falls when one input at a time is set to its baseline value. */
export function occlusion(
  model: ScalarModel,
  x: readonly number[],
  baseline: readonly number[],
): number[] {
  sameLength(x, baseline);
  const full = model.f(x);
  return x.map((_, i) => full - model.f(x.map((v, j) => (j === i ? at(baseline, i) : v))));
}
