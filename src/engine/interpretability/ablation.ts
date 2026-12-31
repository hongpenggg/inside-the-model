/**
 * Ablation: replace a unit's value with something uninformative and watch what changes. "zero" writes
 * 0. "mean" writes the unit's average over the reference examples, which keeps the typical input to
 * later layers. The network is not retrained.
 */
import { mean, sigmoid } from '../core/numeric';
import { assert, at } from '../core/validation';
import { denseForwardBatch } from '../neural-network/dense';
import { layerActivation, type Mlp } from '../neural-network';
import { captureActivations, hiddenUnits, unitValues, type Unit } from './capture';
import { score, toyModel, type LabelledData, type ToyModel } from './models';

export type AblationMode = 'zero' | 'mean';

export interface Replacement extends Unit {
  value: number;
}

const checkUnit = (mlp: Mlp, { layer, unit }: Unit) =>
  assert(
    layer >= 0 && layer < mlp.sizes.length - 1 && unit >= 0 && unit < at(mlp.sizes, layer),
    `There is no unit ${unit + 1} in layer ${layer} that can be removed.`,
  );

/** The value each removed unit is replaced by. Means are taken over `reference`, unablated. */
export function replacements(
  mlp: Mlp,
  units: readonly Unit[],
  mode: AblationMode,
  reference: readonly (readonly number[])[],
): Replacement[] {
  units.forEach((u) => checkUnit(mlp, u));
  const captured = mode === 'mean' ? captureActivations(mlp, reference) : [];
  return units.map((u) => ({
    ...u,
    value: mode === 'zero' ? 0 : mean(unitValues(captured, u)),
  }));
}

/** The logit of every example with the listed units overwritten on the way through. */
export function ablatedLogits(
  mlp: Mlp,
  X: readonly (readonly number[])[],
  replaced: readonly Replacement[] = [],
): number[] {
  const overwrite = (values: readonly (readonly number[])[], layer: number) =>
    values.map((row) => {
      const out = [...row];
      for (const r of replaced) if (r.layer === layer) out[r.unit] = r.value;
      return out;
    });
  let a = overwrite(X, 0);
  mlp.layers.forEach((layer, l) => {
    const activation = layerActivation(mlp, l);
    a = overwrite(denseForwardBatch(layer, a, { activation, leakySlope: mlp.leakySlope }).a, l + 1);
  });
  return a.map((row) => at(row, 0));
}

export interface AblationResult {
  loss: number;
  accuracy: number;
  logits: number[];
  /** Mean absolute change in the predicted probability. */
  meanChange: number;
  /** Examples whose predicted class is different from the intact network's. */
  flipped: number;
}

export function ablate(
  mlp: Mlp,
  data: LabelledData,
  units: readonly Unit[],
  mode: AblationMode,
  reference: readonly (readonly number[])[],
): AblationResult {
  const intact = ablatedLogits(mlp, data.x);
  const logits = ablatedLogits(mlp, data.x, replacements(mlp, units, mode, reference));
  let change = 0;
  let flipped = 0;
  logits.forEach((z, i) => {
    change += Math.abs(sigmoid(z) - sigmoid(at(intact, i)));
    if (z >= 0 !== at(intact, i) >= 0) flipped++;
  });
  return { ...score(logits, data.y), logits, meanChange: change / logits.length, flipped };
}

export interface Importance {
  unit: Unit;
  lossIncrease: number;
  accuracyDrop: number;
  meanChange: number;
}

/** Each unit removed on its own, largest increase in loss first. Defaults to the hidden units. */
export function rankUnits(
  mlp: Mlp,
  data: LabelledData,
  mode: AblationMode,
  reference: readonly (readonly number[])[],
  units: readonly Unit[] = hiddenUnits(mlp),
): Importance[] {
  const base = ablate(mlp, data, [], mode, reference);
  return units
    .map((unit) => {
      const r = ablate(mlp, data, [unit], mode, reference);
      return {
        unit,
        lossIncrease: r.loss - base.loss,
        accuracyDrop: base.accuracy - r.accuracy,
        meanChange: r.meanChange,
      };
    })
    .sort((a, b) => b.lossIncrease - a.lossIncrease);
}

/**
 * A network computing exactly the same function with one hidden unit made into two identical copies,
 * each carrying half of the outgoing weight. The copy is the last unit of that layer. This builds, on
 * purpose, the redundancy that single-unit ablation is blind to.
 */
export function duplicateUnit(mlp: Mlp, { layer, unit }: Unit): Mlp {
  assert(layer >= 1 && layer < mlp.sizes.length - 1, 'Only a hidden unit can be duplicated.');
  checkUnit(mlp, { layer, unit });
  const layers = mlp.layers.map((l, k) => {
    if (k === layer - 1)
      return {
        weights: [...l.weights, [...at(l.weights, unit)]],
        bias: [...l.bias, at(l.bias, unit)],
      };
    if (k === layer)
      return {
        weights: l.weights.map((row) => {
          const half = at(row, unit) / 2;
          const out = [...row, half];
          out[unit] = half;
          return out;
        }),
        bias: [...l.bias],
      };
    return l;
  });
  return { ...mlp, sizes: mlp.sizes.map((n, i) => (i === layer ? n + 1 : n)), layers };
}

/**
 * The probability of class 1 over a square grid of a two-input network with units replaced, laid out
 * like predictGrid: values[j * n + i] at the i-th x1 and j-th x2.
 */
export function ablatedGrid(
  mlp: Mlp,
  replaced: readonly Replacement[],
  extent: number,
  n: number,
): Float32Array {
  assert(mlp.sizes[0] === 2, 'The grid needs a network with exactly 2 inputs.');
  assert(n >= 2, 'A grid needs at least two points in each direction.');
  const axis = (i: number) => -extent + (2 * extent * i) / (n - 1);
  const points = Array.from({ length: n * n }, (_, k) => [axis(k % n), axis(Math.floor(k / n))]);
  return Float32Array.from(ablatedLogits(mlp, points, replaced), sigmoid);
}

/** Which unit of which two-input network the redundant pair is built from. */
export const REDUNDANT_SOURCE = { seed: 5, unit: 2 } as const;

/**
 * A two-input network with one hidden unit split into two identical halves (units 3 and 7, counted
 * from 1). It computes the same function as the network it was built from.
 */
export function redundantPairModel(): ToyModel & { pair: [Unit, Unit] } {
  const source = toyModel('plane', REDUNDANT_SOURCE.seed);
  const original: Unit = { layer: 1, unit: REDUNDANT_SOURCE.unit };
  const mlp = duplicateUnit(source.mlp, original);
  return { ...source, mlp, pair: [original, { layer: 1, unit: at(source.mlp.sizes, 1) }] };
}
