import { linspace } from '../core/numeric';
import { at, assert } from '../core/validation';

export type Point2 = [number, number];

export interface CriticalPoint {
  point: Point2;
  kind: 'minimum' | 'maximum' | 'saddle';
}

/** A function of two variables with its gradient written out, for contour plots and optimizers. */
export interface Surface {
  id: string;
  label: string;
  /** Right-hand side of f(x, y) = ... */
  latex: string;
  /** Right-hand sides of the two partial derivatives, with respect to x and to y. */
  partialLatex: [string, string];
  f(x: number, y: number): number;
  gradient(x: number, y: number): Point2;
  xDomain: [number, number];
  yDomain: [number, number];
  criticalPoints: CriticalPoint[];
  /** The points of kind "minimum". Empty when the surface has none. */
  minima: Point2[];
  /** A good place to start exploring or optimizing from. */
  start: Point2;
  note: string;
}

const surface = (s: Omit<Surface, 'minima'>): Surface => ({
  ...s,
  minima: s.criticalPoints.filter((c) => c.kind === 'minimum').map((c) => c.point),
});

export const surfaces: Surface[] = [
  surface({
    id: 'bowl',
    label: 'Round bowl',
    latex: 'x^2 + y^2',
    partialLatex: ['2x', '2y'],
    f: (x, y) => x * x + y * y,
    gradient: (x, y) => [2 * x, 2 * y],
    xDomain: [-3, 3],
    yDomain: [-3, 3],
    criticalPoints: [{ point: [0, 0], kind: 'minimum' }],
    start: [2, 1.5],
    note: 'Contours are circles, so the steepest way down points straight at the minimum.',
  }),
  surface({
    id: 'valley',
    label: 'Elongated valley',
    latex: '0.1x^2 + 2.5y^2',
    partialLatex: ['0.2x', '5y'],
    f: (x, y) => 0.1 * x * x + 2.5 * y * y,
    gradient: (x, y) => [0.2 * x, 5 * y],
    xDomain: [-5, 5],
    yDomain: [-3, 3],
    criticalPoints: [{ point: [0, 0], kind: 'minimum' }],
    start: [-4, 2],
    note: 'It curves 25 times more sharply in y than in x, so the steepest way down usually misses the minimum.',
  }),
  surface({
    id: 'saddle',
    label: 'Saddle',
    latex: 'x^2 - y^2',
    partialLatex: ['2x', '-2y'],
    f: (x, y) => x * x - y * y,
    gradient: (x, y) => [2 * x, -2 * y],
    xDomain: [-3, 3],
    yDomain: [-3, 3],
    criticalPoints: [{ point: [0, 0], kind: 'saddle' }],
    start: [2, 0.5],
    note: 'The gradient is zero at the origin, but it is not a minimum: the surface rises along x and falls along y.',
  }),
  surface({
    id: 'himmelblau',
    label: 'Himmelblau (four minima)',
    latex: '(x^2 + y - 11)^2 + (x + y^2 - 7)^2',
    partialLatex: ['4x(x^2 + y - 11) + 2(x + y^2 - 7)', '2(x^2 + y - 11) + 4y(x + y^2 - 7)'],
    f: (x, y) => (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
    gradient: (x, y) => [
      4 * x * (x * x + y - 11) + 2 * (x + y * y - 7),
      2 * (x * x + y - 11) + 4 * y * (x + y * y - 7),
    ],
    xDomain: [-6, 6],
    yDomain: [-6, 6],
    criticalPoints: [
      { point: [3, 2], kind: 'minimum' },
      { point: [-2.805118, 3.131312], kind: 'minimum' },
      { point: [-3.77931, -3.283186], kind: 'minimum' },
      { point: [3.584428, -1.848127], kind: 'minimum' },
      { point: [-0.270845, -0.923039], kind: 'maximum' },
      { point: [0.086678, 2.884255], kind: 'saddle' },
      { point: [3.385154, 0.073852], kind: 'saddle' },
      { point: [-3.073026, -0.081353], kind: 'saddle' },
      { point: [-0.127961, -1.953715], kind: 'saddle' },
    ],
    start: [0.5, 0.5],
    note: 'Four minima with the same value 0. Which one you reach depends on where you start.',
  }),
  surface({
    id: 'rosenbrock',
    label: 'Rosenbrock (curved valley)',
    latex: '(1 - x)^2 + 100\\,(y - x^2)^2',
    partialLatex: ['-2(1 - x) - 400x(y - x^2)', '200(y - x^2)'],
    f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
    gradient: (x, y) => [-2 * (1 - x) - 400 * x * (y - x * x), 200 * (y - x * x)],
    xDomain: [-2, 2],
    yDomain: [-1, 3],
    criticalPoints: [{ point: [1, 1], kind: 'minimum' }],
    start: [-1.2, 1],
    note: 'The floor of the valley is nearly flat and curved, while its walls are very steep.',
  }),
];

export const surfaceIds = surfaces.map((s) => s.id);

export function getSurface(id: string): Surface {
  const i = surfaceIds.indexOf(id);
  assert(i >= 0, `There is no surface called "${id}".`);
  return at(surfaces, i);
}

/** Slope of the surface along the unit vector at `angle` radians: the gradient dotted with it. */
export const directionalDerivative = (gradient: readonly [number, number], angle: number) =>
  gradient[0] * Math.cos(angle) + gradient[1] * Math.sin(angle);

/** The median gradient length over the plotting window: what counts as an ordinary slope here. */
export function typicalSlope({ gradient, xDomain, yDomain }: Surface, n = 21): number {
  const lengths: number[] = [];
  for (const x of linspace(xDomain[0], xDomain[1], n))
    for (const y of linspace(yDomain[0], yDomain[1], n))
      lengths.push(Math.hypot(...gradient(x, y)));
  lengths.sort((a, b) => a - b);
  return lengths[Math.floor(lengths.length / 2)] ?? 1;
}
