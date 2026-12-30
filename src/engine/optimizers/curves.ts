/** One-variable objectives for stepping through gradient descent by hand. */
import { at, assert } from '../core/validation';

export interface Curve {
  id: string;
  label: string;
  latex: string;
  f(x: number): number;
  derivative(x: number): number;
  xDomain: [number, number];
  yDomain: [number, number];
  minima: number[];
  start: number;
  lr: number;
}

export const curves: Curve[] = [
  {
    id: 'parabola',
    label: 'Parabola',
    latex: 'x^2',
    f: (x) => x * x,
    derivative: (x) => 2 * x,
    xDomain: [-3, 3],
    yDomain: [-1, 9],
    minima: [0],
    start: 2.5,
    lr: 0.2,
  },
  {
    id: 'two-wells',
    label: 'Two wells (a local minimum)',
    latex: 'x^4 - 3x^2 + x',
    f: (x) => x ** 4 - 3 * x * x + x,
    derivative: (x) => 4 * x ** 3 - 6 * x + 1,
    xDomain: [-2.2, 2.2],
    yDomain: [-4.5, 6],
    minima: [-1.30084, 1.130901],
    start: 2,
    lr: 0.05,
  },
  {
    id: 'ripples',
    label: 'Ripples (many local minima)',
    latex: 'x^2/8 + \\sin 3x',
    f: (x) => (x * x) / 8 + Math.sin(3 * x),
    derivative: (x) => x / 4 + 3 * Math.cos(3 * x),
    xDomain: [-5, 5],
    yDomain: [-1.5, 4.5],
    minima: [-4.581802, -2.54671, -0.509443, 1.52823, 3.564656],
    start: 4.5,
    lr: 0.05,
  },
];

export const curveIds = curves.map((c) => c.id);
export function getCurve(id: string): Curve {
  const i = curveIds.indexOf(id);
  assert(i >= 0, `There is no curve called "${id}".`);
  return at(curves, i);
}
