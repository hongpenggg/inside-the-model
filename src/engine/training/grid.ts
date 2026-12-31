/** Fast evaluation of a two-input network over a grid, for drawing its decision boundary. */
import { getActivation } from '../activations';
import { sigmoid } from '../core/numeric';
import { assert, at } from '../core/validation';
import { layerActivation, type Mlp } from '../neural-network';

export interface GridSpec {
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  nx: number;
  ny: number;
}

/** `layer` counts from 1 (the first hidden layer); `unit` counts from 0. */
export interface UnitRef {
  layer: number;
  unit: number;
}

/**
 * values[j * nx + i] is the value at the i-th x and j-th y, both increasing. Without `unit` it is the
 * probability of class 1; with `unit` it is that unit's activation.
 */
export function predictGrid(
  mlp: Mlp,
  { xDomain, yDomain, nx, ny }: GridSpec,
  unit?: UnitRef,
): Float32Array {
  assert(nx >= 2 && ny >= 2, 'A grid needs at least two points in each direction.');
  assert(mlp.sizes[0] === 2, 'The grid needs a network with exactly 2 inputs.');
  const depth = unit ? unit.layer : mlp.layers.length;
  assert(
    depth >= 1 &&
      depth <= mlp.layers.length &&
      (!unit || (unit.unit >= 0 && unit.unit < at(mlp.sizes, depth))),
    'That unit is not in the network.',
  );
  const layers = mlp.layers.slice(0, depth).map((l, k) => ({
    inputs: at(mlp.sizes, k),
    outputs: at(mlp.sizes, k + 1),
    weights: Float64Array.from(l.weights.flat()),
    bias: Float64Array.from(l.bias),
    f: getActivation(layerActivation(mlp, k), { slope: mlp.leakySlope }).f,
  }));
  const widest = Math.max(...mlp.sizes);
  let a = new Float64Array(widest);
  let b = new Float64Array(widest);
  const out = new Float32Array(nx * ny);
  for (let j = 0; j < ny; j++) {
    const y = yDomain[0] + ((yDomain[1] - yDomain[0]) * j) / (ny - 1);
    for (let i = 0; i < nx; i++) {
      a[0] = xDomain[0] + ((xDomain[1] - xDomain[0]) * i) / (nx - 1);
      a[1] = y;
      for (const layer of layers) {
        const { inputs, outputs, weights, bias, f } = layer;
        for (let r = 0; r < outputs; r++) {
          let sum = bias[r] as number;
          for (let c = 0; c < inputs; c++)
            sum += (weights[r * inputs + c] as number) * (a[c] as number);
          b[r] = f(sum);
        }
        [a, b] = [b, a];
      }
      out[j * nx + i] = unit ? (a[unit.unit] as number) : sigmoid(a[0] as number);
    }
  }
  return out;
}
