/**
 * A small reverse-mode automatic differentiation engine on single numbers.
 *
 * Each operation creates a new Value that remembers its parents (the values it was computed from) and
 * the slope of its output with respect to each of them. backward() walks the graph from the output and
 * ADDS each contribution to the parent's grad, so a value used twice collects both.
 */
import { sigmoid as logistic } from '../core/numeric';
import { assert } from '../core/validation';

export type Op =
  'leaf' | 'add' | 'sub' | 'mul' | 'pow' | 'scale' | 'tanh' | 'sigmoid' | 'relu' | 'exp' | 'log';

export class Value {
  /** Filled in by backward(). */
  grad = 0;
  readonly data: number;
  readonly label: string;
  readonly op: Op;
  readonly parents: readonly Value[];
  /** localGrads[i] is the derivative of this value with respect to parents[i]. */
  readonly localGrads: readonly number[];
  /** The fixed exponent of pow, or factor of scale. */
  readonly constant: number | undefined;

  constructor(
    data: number,
    label: string,
    op: Op = 'leaf',
    parents: readonly Value[] = [],
    localGrads: readonly number[] = [],
    constant?: number,
  ) {
    assert(
      Number.isFinite(data),
      `${label || op} is not a finite number. Use smaller inputs, or stay inside the domain of ${op}.`,
    );
    this.data = data;
    this.label = label;
    this.op = op;
    this.parents = parents;
    this.localGrads = localGrads;
    this.constant = constant;
  }
}

export const value = (data: number, label = '') => new Value(data, label);

export const add = (a: Value, b: Value, label = '') =>
  new Value(a.data + b.data, label, 'add', [a, b], [1, 1]);

export const sub = (a: Value, b: Value, label = '') =>
  new Value(a.data - b.data, label, 'sub', [a, b], [1, -1]);

export const mul = (a: Value, b: Value, label = '') =>
  new Value(a.data * b.data, label, 'mul', [a, b], [b.data, a.data]);

/** a raised to a fixed power. */
export function pow(a: Value, exponent: number, label = ''): Value {
  const local = exponent === 0 ? 0 : exponent * a.data ** (exponent - 1);
  assert(
    Number.isFinite(local),
    `The slope of x^${exponent} at x = ${a.data} is not a finite number.`,
  );
  return new Value(a.data ** exponent, label, 'pow', [a], [local], exponent);
}

/** a times a fixed number, which gets no gradient of its own. */
export const scale = (a: Value, factor: number, label = '') =>
  new Value(a.data * factor, label, 'scale', [a], [factor], factor);

export function tanh(a: Value, label = ''): Value {
  return new Value(Math.tanh(a.data), label, 'tanh', [a], [1 / Math.cosh(a.data) ** 2]);
}

export const sigmoid = (a: Value, label = '') =>
  new Value(logistic(a.data), label, 'sigmoid', [a], [logistic(a.data) * logistic(-a.data)]);

/** The slope at exactly 0 is taken to be 0. */
export const relu = (a: Value, label = '') =>
  new Value(Math.max(0, a.data), label, 'relu', [a], [a.data > 0 ? 1 : 0]);

export function exp(a: Value, label = ''): Value {
  const e = Math.exp(a.data);
  return new Value(e, label, 'exp', [a], [e]);
}

export function log(a: Value, label = ''): Value {
  assert(a.data > 0, `The logarithm needs a positive input (got ${a.data}).`);
  return new Value(Math.log(a.data), label, 'log', [a], [1 / a.data]);
}

/** Every value the root depends on, each listed once, parents before children. */
export function topologicalOrder(root: Value): Value[] {
  const order: Value[] = [];
  const state = new Map<Value, 'open' | 'done'>();
  // An explicit stack, so a long chain cannot overflow the call stack.
  const stack: Value[] = [root];
  while (stack.length > 0) {
    const node = stack[stack.length - 1] as Value;
    const s = state.get(node);
    if (s === undefined) {
      state.set(node, 'open');
      for (let i = node.parents.length - 1; i >= 0; i--) {
        const parent = node.parents[i] as Value;
        assert(
          state.get(parent) !== 'open',
          'The graph has a cycle: a value depends on itself, so there is no order to differentiate in.',
        );
        if (!state.has(parent)) stack.push(parent);
      }
    } else {
      stack.pop();
      if (s === 'open') {
        state.set(node, 'done');
        order.push(node);
      }
    }
  }
  return order;
}

export interface BackwardStep {
  /** The value whose gradient is being passed on. */
  node: Value;
  /** The input of that node receiving it. */
  parent: Value;
  /** Which argument of the node the parent is. */
  input: number;
  /** d output / d node. */
  upstream: number;
  /** d node / d parent. */
  local: number;
  /** upstream times local. */
  contribution: number;
  /** The parent's grad after adding the contribution. */
  accumulated: number;
}

/**
 * Sets grad = d root / d value on every value in the graph and returns the additions in the order they
 * were made. Gradients are zeroed first, so calling it twice gives the same result.
 */
export function backward(root: Value): BackwardStep[] {
  const order = topologicalOrder(root);
  order.forEach((v) => (v.grad = 0));
  root.grad = 1;
  const steps: BackwardStep[] = [];
  for (let k = order.length - 1; k >= 0; k--) {
    const node = order[k] as Value;
    node.parents.forEach((parent, input) => {
      const upstream = node.grad;
      const local = node.localGrads[input] as number;
      const contribution = upstream * local;
      parent.grad += contribution;
      steps.push({
        node,
        parent,
        input,
        upstream,
        local,
        contribution,
        accumulated: parent.grad,
      });
    });
  }
  return steps;
}
