import { linspace, sigmoid, softplus } from '../core/numeric';
import { at, assert } from '../core/validation';
import { valueWindow } from './curve';
import { differentiate, evaluate, parseExpression, toLatex } from './expression';

/** A function of one variable with its derivative written out. */
export interface ScalarFunction {
  id: string;
  label: string;
  /** Right-hand side of f(x) = ... */
  latex: string;
  /** Right-hand side of f'(x) = ... */
  derivativeLatex: string;
  /** NaN where the function is undefined. */
  f(x: number): number;
  /** NaN where there is no derivative. At a corner, the stated convention. */
  derivative(x: number): number;
  /** Plotting window. */
  xDomain: [number, number];
  yDomain: [number, number];
  derivativeYDomain: [number, number];
  /** What to tell a learner about special points. */
  note?: string;
}

const define = (fn: ScalarFunction) => fn;

export const scalarFunctions: ScalarFunction[] = [
  define({
    id: 'square',
    label: 'x squared',
    latex: 'x^2',
    derivativeLatex: '2x',
    f: (x) => x * x,
    derivative: (x) => 2 * x,
    xDomain: [-3, 3],
    yDomain: [-2, 9],
    derivativeYDomain: [-6, 6],
  }),
  define({
    id: 'cube',
    label: 'x cubed',
    latex: 'x^3',
    derivativeLatex: '3x^2',
    f: (x) => x * x * x,
    derivative: (x) => 3 * x * x,
    xDomain: [-2, 2],
    yDomain: [-8, 8],
    derivativeYDomain: [-1, 12],
  }),
  define({
    id: 'sin',
    label: 'sin x',
    latex: '\\sin x',
    derivativeLatex: '\\cos x',
    f: Math.sin,
    derivative: Math.cos,
    xDomain: [-6, 6],
    yDomain: [-2, 2],
    derivativeYDomain: [-2, 2],
  }),
  define({
    id: 'exp',
    label: 'e to the x',
    latex: 'e^{x}',
    derivativeLatex: 'e^{x}',
    f: Math.exp,
    derivative: Math.exp,
    xDomain: [-3, 2.5],
    yDomain: [-2, 12],
    derivativeYDomain: [-2, 12],
  }),
  define({
    id: 'softplus',
    label: 'Softplus, ln(1 + e^x)',
    latex: '\\ln\\left(1 + e^{x}\\right)',
    derivativeLatex: '\\dfrac{1}{1 + e^{-x}}',
    f: softplus,
    derivative: sigmoid,
    xDomain: [-6, 6],
    yDomain: [-1, 6],
    derivativeYDomain: [-0.2, 1.2],
    note: 'A smooth version of ReLU. Its derivative is the logistic sigmoid.',
  }),
  define({
    id: 'sigmoid',
    label: 'Sigmoid',
    latex: '\\sigma(x) = \\dfrac{1}{1 + e^{-x}}',
    derivativeLatex: '\\sigma(x)\\,(1 - \\sigma(x))',
    f: sigmoid,
    derivative: (x) => sigmoid(x) * sigmoid(-x),
    xDomain: [-6, 6],
    yDomain: [-0.2, 1.2],
    derivativeYDomain: [-0.05, 0.35],
    note: 'The slope is never larger than 0.25 and fades to 0 at both ends.',
  }),
  define({
    id: 'tanh',
    label: 'tanh x',
    latex: '\\tanh x',
    derivativeLatex: '1 - \\tanh^2 x',
    f: Math.tanh,
    derivative: (x) => 1 - Math.tanh(x) ** 2,
    xDomain: [-4, 4],
    yDomain: [-1.5, 1.5],
    derivativeYDomain: [-0.2, 1.2],
  }),
  define({
    id: 'linear',
    label: '2x + 1',
    latex: '2x + 1',
    derivativeLatex: '2',
    f: (x) => 2 * x + 1,
    derivative: () => 2,
    xDomain: [-3, 3],
    yDomain: [-6, 8],
    derivativeYDomain: [-1, 3],
  }),
  define({
    id: 'relu',
    label: 'ReLU, max(0, x)',
    latex: '\\max(0, x)',
    derivativeLatex: '\\begin{cases} 1 & x > 0 \\\\ 0 & x \\le 0 \\end{cases}',
    f: (x) => Math.max(0, x),
    derivative: (x) => (x > 0 ? 1 : 0),
    xDomain: [-3, 3],
    yDomain: [-1, 3],
    derivativeYDomain: [-0.5, 1.5],
    note: 'ReLU has a corner at 0 and no derivative there. By convention, software uses 0.',
  }),
  define({
    id: 'abs',
    label: 'Absolute value of x',
    latex: '|x|',
    derivativeLatex: '\\begin{cases} 1 & x > 0 \\\\ 0 & x = 0 \\\\ -1 & x < 0 \\end{cases}',
    f: Math.abs,
    derivative: Math.sign,
    xDomain: [-3, 3],
    yDomain: [-1, 3],
    derivativeYDomain: [-1.5, 1.5],
    note: 'There is no derivative at 0. Any slope from -1 to 1 is a subgradient there; this site uses 0.',
  }),
  define({
    id: 'reciprocal',
    label: '1 / x',
    latex: '\\dfrac{1}{x}',
    derivativeLatex: '-\\dfrac{1}{x^2}',
    f: (x) => (x === 0 ? NaN : 1 / x),
    derivative: (x) => (x === 0 ? NaN : -1 / (x * x)),
    xDomain: [-3, 3],
    yDomain: [-6, 6],
    derivativeYDomain: [-12, 2],
    note: '1 / x is undefined at 0, so it has no value and no derivative there.',
  }),
];

export const scalarFunctionIds = scalarFunctions.map((f) => f.id);

export function getScalarFunction(id: string): ScalarFunction {
  const i = scalarFunctionIds.indexOf(id);
  assert(i >= 0, `There is no function called "${id}".`);
  return at(scalarFunctions, i);
}

const defined = (v: number) => (Number.isFinite(v) ? v : NaN);

/**
 * A typed expression in x as a ScalarFunction, differentiated symbolically. Throws EngineError when
 * the text cannot be parsed.
 */
export function expressionFunction(source: string): ScalarFunction {
  const tree = parseExpression(source);
  const slope = differentiate(tree);
  const f = (x: number) => defined(evaluate(tree, x));
  // The symbolic derivative of ln x is 1/x, which is finite where ln x is not defined.
  const derivative = (x: number) => (Number.isNaN(f(x)) ? NaN : defined(evaluate(slope, x)));
  const xDomain: [number, number] = [-4, 4];
  const xs = linspace(...xDomain, 201);
  return {
    id: 'custom',
    label: 'Your expression',
    latex: toLatex(tree),
    derivativeLatex: toLatex(slope),
    f,
    derivative,
    xDomain,
    yDomain: valueWindow(xs.map(f)),
    derivativeYDomain: valueWindow(xs.map(derivative)),
  };
}
