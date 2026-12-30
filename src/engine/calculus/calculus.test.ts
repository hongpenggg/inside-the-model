import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { EngineError } from '../core/validation';
import {
  centralDifference,
  chainRule,
  differentiate,
  directionalDerivative,
  evaluate,
  expressionFunction,
  forwardDifference,
  getScalarFunction,
  getSurface,
  gradientError,
  levelPosition,
  marchingSquares,
  numericalGradient,
  numericalJacobian,
  oneSidedSlopes,
  parseExpression,
  quantileLevels,
  sampleCurve,
  sampleGrid,
  typicalSlope,
  valueWindow,
  scalarFunctions,
  surfaces,
  toLatex,
} from '.';

const tex = (s: string) => katex.renderToString(s, { throwOnError: true });
const value = (src: string, x = 0) => evaluate(parseExpression(src), x);

describe('finite differences', () => {
  const cube = (x: number) => x * x * x;
  it('matches hand calculation', () => {
    // (2.5^3 - 2^3) / 0.5 = 15.25, and (2.5^3 - 1.5^3) / 1 = 12.25
    expect(forwardDifference(cube, 2, 0.5)).toBeCloseTo(15.25, 12);
    expect(centralDifference(cube, 2, 0.5)).toBeCloseTo(12.25, 12);
  });
  it('rejects a step that is not positive', () => {
    expect(() => centralDifference(cube, 1, 0)).toThrow(EngineError);
    expect(() => forwardDifference(cube, 1, -1)).toThrow(EngineError);
  });
  it('computes a vector gradient without changing its argument', () => {
    const x = Object.freeze([1, -2, 30]);
    const g = numericalGradient(([a = 0, b = 0, c = 0]) => a * a * b + Math.sin(a) + c * c, x);
    [-4 + Math.cos(1), 1, 60].forEach((v, i) => expect(gradientError(g[i]!, v)).toBeLessThan(1e-8));
  });
  it('fails clearly on a non-finite value', () => {
    expect(() => numericalGradient(([a = 0]) => Math.log(a), [0])).toThrow(/not a finite number/);
  });
  it('computes the Jacobian used in the gradients lesson', () => {
    const j = numericalJacobian(([x = 0, y = 0]) => [x * x * y, 5 * x + Math.sin(y)], [2, 0]);
    [
      [0, 4],
      [5, 1],
    ].forEach((row, i) => row.forEach((v, k) => expect(j[i]![k]).toBeCloseTo(v, 6)));
  });
  it('sees the corner of |x|', () => {
    const s = oneSidedSlopes(Math.abs, 0);
    expect(s.left).toBeCloseTo(-1);
    expect(s.right).toBeCloseTo(1);
  });
});

describe('function registry', () => {
  it.each(scalarFunctions.map((f) => [f.id, f] as const))(
    '%s: derivative matches finite differences',
    (_, fn) => {
      for (const x of [-1.7, -0.6, 0.3, 1.1, 2.4]) {
        const numeric = centralDifference(fn.f, x, 1e-5);
        expect(gradientError(fn.derivative(x), numeric), `at ${x}`).toBeLessThan(1e-8);
      }
      tex(fn.latex);
      tex(fn.derivativeLatex);
    },
  );
  it('states its conventions at special points', () => {
    expect(getScalarFunction('abs').derivative(0)).toBe(0);
    expect(getScalarFunction('relu').derivative(0)).toBe(0);
    expect(getScalarFunction('reciprocal').f(0)).toBeNaN();
    expect(getScalarFunction('reciprocal').derivative(0)).toBeNaN();
    expect(() => getScalarFunction('nope')).toThrow(EngineError);
  });
});

describe('expression parser', () => {
  it('follows the usual precedence', () => {
    expect(value('1 + 2 * 3')).toBe(7);
    expect(value('2^3^2')).toBe(512);
    expect(value('-x^2', 3)).toBe(-9);
    expect(value('(-x)^2', 3)).toBe(9);
    expect(value('2^-x', 1)).toBe(0.5);
    expect(value('8 / 4 / 2')).toBe(1);
    expect(value('5 - 2 - 1')).toBe(2);
    expect(value('2**3')).toBe(8);
    expect(value('.5 + 1e-1')).toBeCloseTo(0.6);
    expect(
      value('sin(pi/2) + ln(e) + sqrt(4) + abs(-1) + tanh(0) + cos(0) + exp(0) + tan(0)'),
    ).toBe(7);
  });
  it.each([
    ['', /Type an expression/],
    ['2x', /Unexpected "x" at position 2.*2\*x/],
    ['x +', /found the end of the expression/],
    ['(x + 1', /close the "\(" at position 1/],
    ['x + 1)', /Unexpected "\)" at position 6/],
    ['foo(x)', /Unknown name "foo" at position 1/],
    ['sin x', /Expected "\(" after sin/],
    ['x $ 2', /Unexpected character "\$" at position 3/],
    ['alert(1)', /Unknown name/],
    ['constructor', /Unknown name/],
    ['x'.repeat(201), /at most 200/],
  ])('explains what is wrong with %j', (src, message) => {
    expect(() => parseExpression(src)).toThrow(EngineError);
    expect(() => parseExpression(src)).toThrow(message);
  });

  const cases = [
    '5',
    'x',
    'x^2',
    'x^3 - 2*x',
    '3*x^4 + x/2 - 7',
    '1/x',
    'x/(1 + x^2)',
    'sin(x) * cos(x)',
    'sin(x^2)',
    'cos(3*x) - tan(x/3)',
    'exp(-x^2)',
    'e^(2*x)',
    '2^x',
    'x^x',
    'ln(x^2 + 1)',
    'sqrt(x^2 + 3)',
    'tanh(2*x - 1)',
    'abs(x^2 - 4)',
    '-(x + 1)^-2',
    'ln(1 + exp(x))',
    'x^pi',
  ];
  it.each(cases)('differentiates %s correctly', (src) => {
    const node = parseExpression(src);
    const d = differentiate(node);
    let checked = 0;
    for (const x of [-1.9, -0.7, 0.45, 1.3, 2.8]) {
      if (!Number.isFinite(evaluate(node, x - 1e-4)) || !Number.isFinite(evaluate(node, x + 1e-4)))
        continue;
      const numeric = centralDifference((t) => evaluate(node, t), x, 1e-6);
      expect(gradientError(evaluate(d, x), numeric), `at ${x}`).toBeLessThan(1e-7);
      checked++;
    }
    expect(checked).toBeGreaterThan(1);
    tex(toLatex(node));
    tex(toLatex(d));
    // A second derivative must also be computable.
    tex(toLatex(differentiate(d)));
  });
  it('writes tidy LaTeX', () => {
    const show = (src: string) => toLatex(differentiate(parseExpression(src)));
    expect(show('x^2')).toBe('2x');
    expect(show('x^3 - 2*x')).toBe('3 {x}^{2} - 2');
    expect(show('sin(x)')).toBe('\\cos\\left(x\\right)');
    expect(show('exp(x)')).toBe('e^{x}');
    expect(toLatex(parseExpression('x - (1 - x)'))).toBe('x - \\left(1 - x\\right)');
    expect(toLatex(parseExpression('2*3'))).toBe('2 \\cdot 3');
  });
});

describe('typed functions', () => {
  it('is undefined outside the domain, even where the derivative formula is finite', () => {
    const ln = expressionFunction('ln(x)');
    expect(ln.f(-1)).toBeNaN();
    expect(ln.derivative(-1)).toBeNaN();
    expect(ln.derivative(2)).toBe(0.5);
    expect(expressionFunction('sqrt(x)').derivative(0)).toBeNaN();
    expect(expressionFunction('abs(x)').derivative(0)).toBe(0);
  });
});

describe('surfaces', () => {
  it.each(surfaces.map((s) => [s.id, s] as const))(
    '%s: gradient matches finite differences',
    (_, s) => {
      for (const [x, y] of [[-1.7, 0.4], [0.3, -0.9], [1.2, 2.1], s.start]) {
        const numeric = numericalGradient(([a = 0, b = 0]) => s.f(a, b), [x!, y!]);
        s.gradient(x!, y!).forEach((g, i) =>
          expect(gradientError(g, numeric[i]!)).toBeLessThan(1e-7),
        );
      }
      tex(s.latex);
      s.partialLatex.forEach(tex);
    },
  );
  it.each(surfaces.map((s) => [s.id, s] as const))(
    '%s: listed critical points are what they say',
    (_, s) => {
      for (const c of s.criticalPoints) {
        const [x, y] = c.point;
        expect(Math.hypot(...s.gradient(x, y))).toBeLessThan(1e-3);
        const here = s.f(x, y);
        const around = Array.from({ length: 16 }, (_, k) => {
          const a = (k / 16) * 2 * Math.PI;
          return s.f(x + 0.01 * Math.cos(a), y + 0.01 * Math.sin(a)) - here;
        });
        const up = around.some((d) => d > 0);
        const down = around.some((d) => d < 0);
        expect([up, down]).toEqual(
          { minimum: [true, false], maximum: [false, true], saddle: [true, true] }[c.kind],
        );
      }
    },
  );
  it('gives the steepest slope along the gradient', () => {
    const g = getSurface('bowl').gradient(3, 4);
    expect(directionalDerivative(g, Math.atan2(4, 3))).toBeCloseTo(10);
    expect(directionalDerivative(g, Math.atan2(4, 3) + Math.PI / 2)).toBeCloseTo(0);
    expect(() => getSurface('nope')).toThrow(EngineError);
  });
});

describe('chain rule', () => {
  it('multiplies local derivatives', () => {
    // y = (2x + 1)^2 at x = 1: u = 3, du/dx = 2, dy/du = 6, dy/dx = 12
    const t = chainRule(getScalarFunction('square'), getScalarFunction('linear'), 1);
    expect([t.u, t.y, t.localInner, t.localOuter, t.product]).toEqual([3, 9, 2, 6, 12]);
    expect(t.numeric).toBeCloseTo(12, 6);
  });
  it('agrees with finite differences for every pair', () => {
    for (const outer of scalarFunctions)
      for (const inner of scalarFunctions) {
        const t = chainRule(outer, inner, 0.37);
        if (Number.isFinite(t.product))
          expect(gradientError(t.product, t.numeric), `${outer.id} of ${inner.id}`).toBeLessThan(
            1e-6,
          );
      }
  });
  it('reports NaN, not Infinity, where undefined', () => {
    const t = chainRule(getScalarFunction('sin'), getScalarFunction('reciprocal'), 0);
    expect([t.u, t.y, t.localInner, t.localOuter, t.product, t.numeric]).toEqual(
      Array(6).fill(NaN),
    );
  });
});

describe('contours', () => {
  const grid = sampleGrid((x, y) => x * x + y * y, [-2, 2], [-2, 2], 81, 81);
  it('traces a circle at the right radius', () => {
    const segments = marchingSquares(grid, 1);
    expect(segments.length).toBeGreaterThan(40);
    for (const [i, j] of segments)
      expect(Math.hypot(-2 + i * 0.05, -2 + j * 0.05)).toBeCloseTo(1, 2);
  });
  it('separates the two branches in a saddle cell', () => {
    const cell = { xs: [0, 1], ys: [0, 1], values: [1, 0, 0, 1] };
    // Corners (bottom left, bottom right, top left, top right) = 1, 0, 0, 1.
    expect(marchingSquares(cell, 0.4)).toHaveLength(2);
  });
  it('picks increasing levels and places values between them', () => {
    const levels = quantileLevels(grid.values, 10);
    expect([...levels].sort((a, b) => a - b)).toEqual(levels);
    expect(levelPosition(0, levels, 0, 8)).toBe(0);
    expect(levelPosition(8, levels, 0, 8)).toBe(1);
    expect(levelPosition(levels[0]!, levels, 0, 8)).toBeCloseTo(1 / 11);
    expect(levelPosition(NaN, levels, 0, 8)).toBe(0);
  });
});

describe('curve sampling', () => {
  const breaks = (points: [number, number][]) => points.filter(([, y]) => Number.isNaN(y)).length;
  it('breaks at a pole but not on a steep continuous curve', () => {
    expect(breaks(sampleCurve((x) => 1 / (x - 0.001), [-3, 3], 12))).toBe(1);
    expect(breaks(sampleCurve((x) => (x === 0 ? NaN : 1 / x), [-3, 3], 12))).toBeGreaterThan(0);
    expect(breaks(sampleCurve(Math.exp, [-3, 8], 12))).toBe(0);
    expect(breaks(sampleCurve((x) => 100 * x, [-3, 3], 12))).toBe(0);
  });
  it('picks a finite window that includes 0', () => {
    const [lo, hi] = valueWindow([1, 2, 3, Infinity, NaN, 1e9]);
    expect(lo).toBeLessThan(0);
    expect(hi).toBeLessThan(60);
    expect(valueWindow([])).toEqual([-0.5, 0.5]);
  });
  it('measures an ordinary slope', () => {
    expect(typicalSlope(getSurface('bowl'))).toBeGreaterThan(1);
  });
});
