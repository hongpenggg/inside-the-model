import { assert, at } from './validation';

/** Row-major dense tensor of small size, for inspection and display rather than for speed. */
export interface Tensor {
  readonly shape: readonly number[];
  readonly data: readonly number[];
}

export const sizeOf = (shape: readonly number[]) => shape.reduce((a, b) => a * b, 1);
export const formatShape = (shape: readonly number[]) => `[${shape.join(', ')}]`;

export function tensor(shape: readonly number[], data: readonly number[]): Tensor {
  assert(
    shape.every((d) => Number.isInteger(d) && d >= 0),
    `Every dimension must be a whole number (got ${formatShape(shape)}).`,
  );
  assert(
    sizeOf(shape) === data.length,
    `Shape ${formatShape(shape)} holds ${sizeOf(shape)} values, but ${data.length} were given.`,
  );
  return { shape: [...shape], data: [...data] };
}

/** Steps to move one position along each axis in the flat data array. */
export function strides(shape: readonly number[]): number[] {
  const out = new Array<number>(shape.length).fill(1);
  for (let i = shape.length - 2; i >= 0; i--) out[i] = at(out, i + 1) * at(shape, i + 1);
  return out;
}

export function flatIndex(shape: readonly number[], index: readonly number[]): number {
  assert(
    index.length === shape.length,
    `A rank-${shape.length} tensor needs ${shape.length} indices, but ${index.length} were given.`,
  );
  const s = strides(shape);
  return index.reduce((acc, i, axis) => {
    const dim = at(shape, axis);
    assert(i >= 0 && i < dim, `Index ${i} is out of range for axis ${axis} with size ${dim}.`);
    return acc + i * at(s, axis);
  }, 0);
}

export const getValue = (t: Tensor, index: readonly number[]) =>
  at(t.data, flatIndex(t.shape, index));

/** The multi-dimensional index of a position in the flat data array. */
export function unravel(shape: readonly number[], flat: number): number[] {
  let rest = flat;
  return strides(shape).map((s) => {
    const i = Math.floor(rest / s);
    rest %= s;
    return i;
  });
}
