/** Recording what every unit does over a set of examples. */
import { assert, at } from '../core/validation';
import { forward, type Mlp } from '../neural-network';

/** `layer` 0 is the inputs, 1 the first hidden layer. `unit` counts from 0. */
export interface Unit {
  layer: number;
  unit: number;
}

/** values[layer][example][unit]; layer 0 is the input itself. */
export function captureActivations(mlp: Mlp, X: readonly (readonly number[])[]): number[][][] {
  assert(X.length > 0, 'There are no examples.');
  const trace = forward(mlp, X);
  return [X.map((r) => [...r]), ...trace.layers.map((l) => l.a)];
}

export const hiddenUnits = (mlp: Mlp): Unit[] =>
  mlp.sizes
    .slice(1, -1)
    .flatMap((n, l) => Array.from({ length: n }, (_, unit) => ({ layer: l + 1, unit })));

/** One unit's value on every example. */
export function unitValues(captured: readonly number[][][], { layer, unit }: Unit): number[] {
  return at(captured, layer).map((row) => at(row, unit));
}

export interface TopExample {
  index: number;
  value: number;
}

/** The k examples on which the values are largest (or smallest), ties broken by position. */
export function topExamples(
  values: readonly number[],
  k: number,
  direction: 'highest' | 'lowest' = 'highest',
): TopExample[] {
  const sign = direction === 'highest' ? 1 : -1;
  return values
    .map((value, index) => ({ index, value }))
    .sort((a, b) => sign * (b.value - a.value) || a.index - b.index)
    .slice(0, Math.max(0, k));
}
