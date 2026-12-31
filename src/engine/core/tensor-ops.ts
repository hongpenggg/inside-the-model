/**
 * Shape operations on the dense row-major Tensor. Each operation also reports, for every position of
 * its result, the flat position in the input that the value came from.
 */
import { range } from './numeric';
import type { Rng } from './random';
import { flatIndex, formatShape, sizeOf, strides, tensor, unravel, type Tensor } from './tensor';
import { assert, at } from './validation';

export interface Mapped {
  tensor: Tensor;
  /** source[i] is the flat input position that output position i was copied from. */
  source: number[];
}

/** Builds a result by asking, for each output index, which flat input position supplies it. */
function gather(
  input: Tensor,
  shape: readonly number[],
  from: (index: number[]) => number,
): Mapped {
  const source = range(sizeOf(shape)).map((i) => from(unravel(shape, i)));
  return {
    tensor: tensor(
      shape,
      source.map((s) => at(input.data, s)),
    ),
    source,
  };
}

/** Reads "2, -1, 4" or "[2, 3]" as a list of sizes. */
export function parseShape(text: string): number[] {
  const body = text
    .trim()
    .replace(/^[[(]/, '')
    .replace(/[\])]$/, '');
  const parts = body
    .split(/[,×x\s]+/)
    .map((p) => p.trim())
    .filter((p) => p !== '');
  assert(parts.length > 0, 'Type at least one size, for example 6, 4.');
  return parts.map((p) => {
    assert(/^-?\d+$/.test(p), `"${p}" is not a whole number.`);
    return Number(p);
  });
}

/** Fills in a single -1 and checks that the new shape holds exactly `size` values. */
export function resolveShape(size: number, shape: readonly number[]): number[] {
  const unknown = shape.filter((d) => d === -1).length;
  assert(unknown <= 1, 'Only one size may be -1, because only one can be worked out.');
  assert(
    shape.every((d) => Number.isInteger(d) && d >= -1),
    `Sizes must be 0 or more, or a single -1 (got ${formatShape(shape)}).`,
  );
  if (unknown === 0) {
    assert(
      sizeOf(shape) === size,
      `Shape ${formatShape(shape)} holds ${sizeOf(shape)} values, but the tensor has ${size}. A reshape cannot add or drop values.`,
    );
    return [...shape];
  }
  const known = sizeOf(shape.filter((d) => d !== -1));
  assert(known !== 0, 'With a size of 0, the -1 could be any number, so it cannot be worked out.');
  assert(
    size % known === 0,
    `${size} values cannot be divided into ${formatShape(shape)}: the other sizes multiply to ${known}, which does not divide ${size}.`,
  );
  return shape.map((d) => (d === -1 ? size / known : d));
}

/** Same values in the same flat order, grouped differently. */
export function reshape(t: Tensor, shape: readonly number[]): Mapped {
  const next = resolveShape(t.data.length, shape);
  return { tensor: tensor(next, t.data), source: range(t.data.length) };
}

/** Reorders the axes: axis k of the result is axis order[k] of the input. */
export function permute(t: Tensor, order: readonly number[]): Mapped {
  const rank = t.shape.length;
  assert(
    order.length === rank &&
      range(rank).every((axis) => order.filter((o) => o === axis).length === 1),
    `A permutation of a rank-${rank} tensor must list each axis from 0 to ${rank - 1} exactly once (got ${formatShape(order)}).`,
  );
  const shape = order.map((axis) => at(t.shape, axis));
  return gather(t, shape, (index) => {
    const original = new Array<number>(rank).fill(0);
    order.forEach((axis, k) => (original[axis] = at(index, k)));
    return flatIndex(t.shape, original);
  });
}

/** Swaps the last two axes: the matrix transpose, applied to every leading index. */
export function transposeLast(t: Tensor): Mapped {
  const rank = t.shape.length;
  assert(rank >= 2, 'Transposing needs at least two axes.');
  const order = range(rank);
  order[rank - 2] = rank - 1;
  order[rank - 1] = rank - 2;
  return permute(t, order);
}

/** One entry per axis: an index (drops the axis), a half-open range (keeps it), or null for all. */
export type SliceSpec = number | { start: number; stop: number } | null;

export function slice(t: Tensor, specs: readonly SliceSpec[]): Mapped {
  assert(
    specs.length <= t.shape.length,
    `A rank-${t.shape.length} tensor takes at most ${t.shape.length} slice entries.`,
  );
  const picks = t.shape.map((size, axis) => {
    const spec = specs[axis] ?? null;
    if (spec === null) return { keep: true, positions: range(size) };
    if (typeof spec === 'number') {
      assert(
        Number.isInteger(spec) && spec >= 0 && spec < size,
        `Index ${spec} is out of range for axis ${axis} with size ${size}.`,
      );
      return { keep: false, positions: [spec] };
    }
    const { start, stop } = spec;
    assert(
      Number.isInteger(start) && Number.isInteger(stop) && start >= 0 && stop <= size,
      `Range ${start}:${stop} does not fit axis ${axis} with size ${size}.`,
    );
    assert(start <= stop, `Range ${start}:${stop} ends before it starts.`);
    return { keep: true, positions: range(stop - start).map((i) => start + i) };
  });
  const shape = picks.filter((p) => p.keep).map((p) => p.positions.length);
  return gather(t, shape, (index) => {
    let k = 0;
    return flatIndex(
      t.shape,
      picks.map((p) => at(p.positions, p.keep ? at(index, k++) : 0)),
    );
  });
}

export interface Concatenated {
  tensor: Tensor;
  /** For each output position: which input it came from and where in that input. */
  source: { input: number; flat: number }[];
}

export function concat(inputs: readonly Tensor[], axis: number): Concatenated {
  const first = at(inputs, 0);
  const rank = first.shape.length;
  assert(
    Number.isInteger(axis) && axis >= 0 && axis < rank,
    `Axis ${axis} does not exist in a rank-${rank} tensor.`,
  );
  inputs.forEach((t) => {
    assert(
      t.shape.length === rank,
      `Concatenation needs tensors of the same rank (got ${formatShape(first.shape)} and ${formatShape(t.shape)}).`,
    );
    t.shape.forEach((d, k) =>
      assert(
        k === axis || d === first.shape[k],
        `Axis ${k} has size ${first.shape[k]} in one tensor and ${d} in another. Only axis ${axis}, the one being joined, may differ.`,
      ),
    );
  });
  const shape = first.shape.map((d, k) =>
    k === axis ? inputs.reduce((n, t) => n + at(t.shape, axis), 0) : d,
  );
  const source = range(sizeOf(shape)).map((i) => {
    const index = unravel(shape, i);
    let position = at(index, axis);
    let input = 0;
    while (position >= at(at(inputs, input).shape, axis)) {
      position -= at(at(inputs, input).shape, axis);
      input++;
    }
    index[axis] = position;
    return { input, flat: flatIndex(at(inputs, input).shape, index) };
  });
  const data = source.map((s) => at(at(inputs, s.input).data, s.flat));
  return { tensor: tensor(shape, data), source };
}

export type AxisRule = 'equal' | 'stretch-a' | 'stretch-b' | 'clash';

/** How one right-aligned position of two shapes compares. a or b is null where a shape ran out. */
export interface AxisComparison {
  /** Position counted from the right: -1 is the last axis. */
  axis: number;
  a: number | null;
  b: number | null;
  result: number | null;
  rule: AxisRule;
}

export type BroadcastResult = { axes: AxisComparison[] } & (
  { ok: true; shape: number[] } | { ok: false; axis: number; reason: string }
);

/**
 * Right-aligns two shapes. At each position the sizes must be equal or one of them 1; a missing axis
 * counts as size 1.
 */
export function broadcastShapes(a: readonly number[], b: readonly number[]): BroadcastResult {
  const rank = Math.max(a.length, b.length);
  const axes = range(rank).map((k): AxisComparison => {
    const da = a[k - (rank - a.length)] ?? null;
    const db = b[k - (rank - b.length)] ?? null;
    const x = da ?? 1;
    const y = db ?? 1;
    const rule: AxisRule =
      x === y ? 'equal' : x === 1 ? 'stretch-a' : y === 1 ? 'stretch-b' : 'clash';
    const result = rule === 'clash' ? null : rule === 'stretch-a' ? y : x;
    return { axis: k - rank, a: da, b: db, result, rule };
  });
  // NumPy reports the first clash met when reading from the right.
  const clash = axes.findLast((c) => c.rule === 'clash');
  if (clash)
    return {
      ok: false,
      axes,
      axis: clash.axis,
      reason: `Shapes ${formatShape(a)} and ${formatShape(b)} cannot be broadcast: at axis ${clash.axis}, counting from the right, the sizes are ${clash.a} and ${clash.b}. Sizes must be equal, or one of them must be 1.`,
    };
  return { ok: true, axes, shape: axes.map((c) => c.result ?? 1) };
}

/** Stretches a tensor to a larger shape by reading size-1 and missing axes repeatedly. */
export function broadcastTo(t: Tensor, shape: readonly number[]): Mapped {
  const result = broadcastShapes(t.shape, shape);
  assert(
    result.ok && formatShape(result.shape) === formatShape(shape),
    `Shape ${formatShape(t.shape)} cannot be stretched to ${formatShape(shape)}.`,
  );
  const lead = shape.length - t.shape.length;
  const s = strides(t.shape);
  return gather(t, shape, (index) =>
    t.shape.reduce((flat, d, k) => flat + (d === 1 ? 0 : at(index, k + lead)) * at(s, k), 0),
  );
}

export interface Combined {
  tensor: Tensor;
  /** Flat positions in each operand that produced each output value. */
  sourceA: number[];
  sourceB: number[];
}

function elementwise(a: Tensor, b: Tensor, f: (x: number, y: number) => number): Combined {
  const result = broadcastShapes(a.shape, b.shape);
  assert(result.ok, result.ok ? '' : result.reason);
  const left = broadcastTo(a, result.shape);
  const right = broadcastTo(b, result.shape);
  return {
    tensor: tensor(
      result.shape,
      left.tensor.data.map((x, i) => f(x, at(right.tensor.data, i))),
    ),
    sourceA: left.source,
    sourceB: right.source,
  };
}

export const addTensors = (a: Tensor, b: Tensor) => elementwise(a, b, (x, y) => x + y);
export const multiplyTensors = (a: Tensor, b: Tensor) => elementwise(a, b, (x, y) => x * y);

/** A practice question for the broadcasting rule. About one pair in three is incompatible. */
export function randomShapePair(rng: Rng): { a: number[]; b: number[] } {
  const rank = 2 + rng.int(2);
  const full = range(rank).map(() => 2 + rng.int(3));
  const a = [...full];
  const b = [...full];
  // Put size-1 axes on one side or the other, and sometimes drop leading axes from one shape.
  full.forEach((_, k) => {
    const roll = rng.next();
    if (roll < 0.25) a[k] = 1;
    else if (roll < 0.5) b[k] = 1;
  });
  if (rng.next() < 0.5) (rng.next() < 0.5 ? a : b).splice(0, 1 + rng.int(rank - 1));
  if (rng.next() < 0.35) {
    const k = rng.int(Math.min(a.length, b.length));
    const i = a.length - 1 - k;
    const j = b.length - 1 - k;
    const size = 2 + rng.int(3);
    a[i] = size;
    b[j] = size === 4 ? 2 : size + 1;
  }
  return { a, b };
}
