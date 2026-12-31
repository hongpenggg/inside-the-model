import { useMemo, useState } from 'react';
import { ParameterSlider, Segmented, Select, TextInput, Toggle } from '@/components/controls';
import { usePublish, type NamedTensor } from '@/components/inspector/store';
import { ChartData, Dot, DragHandle, Legend, Line, Plot } from '@/components/plot/Plot';
import { Tex } from '@/components/ui/Math';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { derivativeEquations } from '@/content/equations/calculus';
import {
  expressionFunction,
  finiteDifference,
  getScalarFunction,
  oneSidedSlopes,
  parseExpression,
  sampleCurve,
  scalarFunctionIds,
  scalarFunctions,
  type DifferenceMethod,
  type ScalarFunction,
} from '@/engine/calculus';
import { clamp, linspace } from '@/engine/core';
import { bool, choice, defineConfig, num, text } from '@/lib/config';
import { fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

const DEFAULT_EXPRESSION = 'x^3 - 2*x';

interface Config {
  fn: string;
  expression: string;
  x: number;
  h: number;
  method: DifferenceMethod;
  secant: boolean;
}
const config = defineConfig<Config>({
  fn: choice([...scalarFunctionIds, 'custom'], 'square'),
  expression: text(DEFAULT_EXPRESSION),
  x: num(1, { min: -6, max: 6 }),
  h: num(0.5, { min: 1e-10, max: 2 }),
  method: choice(['forward', 'central'], 'central'),
  secant: bool(true),
});

function parseError(source: string): string | null {
  try {
    parseExpression(source);
    return null;
  } catch (e) {
    return (e as Error).message;
  }
}

/** Says in words what is true at x, including why a number may be missing. */
function explain(fn: ScalarFunction, x: number, y: number, slope: number): [boolean, string] {
  const at = fmt(x, 2);
  if (Number.isNaN(y))
    return [true, `f is not defined at x = ${at}, so it has no value and no derivative there.`];
  const sides = oneSidedSlopes(fn.f, x);
  const gap = Math.abs(sides.left - sides.right);
  if (gap > 1e-3 * Math.max(1, Math.abs(sides.left), Math.abs(sides.right)))
    return [
      true,
      `f has a corner at x = ${at}: the slope is ${fmt(sides.left, 2)} just to the left and ${fmt(sides.right, 2)} just to the right, so there is no derivative. The value ${fmt(slope, 2)} is a chosen convention (a subgradient).`,
    ];
  if (Number.isNaN(slope))
    return [
      true,
      `f has a value at x = ${at} but no finite derivative: the curve is vertical there, or the formula breaks down.`,
    ];
  if (Math.abs(slope) < 1e-9)
    return [false, `The tangent at x = ${at} is flat, so the derivative is 0.`];
  return [
    false,
    `At x = ${at} a small move to the right makes f ${slope > 0 ? 'rise' : 'fall'} about ${fmt(Math.abs(slope), 2)} times as far as you moved.`,
  ];
}

function DerivativeExplorer({ config: c, set }: LabProps<Config>) {
  const error = useMemo(() => parseError(c.expression), [c.expression]);
  // An expression that does not parse leaves the last one that did on screen.
  const [valid, setValid] = useState(error ? DEFAULT_EXPRESSION : c.expression);
  if (!error && valid !== c.expression) setValid(c.expression);
  const fn = useMemo(
    () => (c.fn === 'custom' ? expressionFunction(valid) : getScalarFunction(c.fn)),
    [c.fn, valid],
  );
  const [x0, x1] = fn.xDomain;
  const [y0, y1] = fn.yDomain;
  const x = clamp(c.x, x0, x1);

  const r = useMemo(() => {
    const y = fn.f(x);
    const slope = fn.derivative(x);
    const ahead = fn.f(x + c.h);
    const start = c.method === 'forward' ? x : x - c.h;
    const startY = fn.f(start);
    // Where f has no value there is no slope to estimate, though the points either side might give one.
    const estimate = Number.isNaN(y) ? NaN : finiteDifference(c.method, fn.f, x, c.h);
    return {
      y,
      slope,
      ahead,
      start,
      startY,
      estimate: Number.isFinite(estimate) ? estimate : NaN,
      error: Number.isFinite(estimate) ? Math.abs(estimate - slope) : NaN,
    };
  }, [fn, x, c.h, c.method]);

  const curves = useMemo(
    () => ({
      f: sampleCurve(fn.f, fn.xDomain, fn.yDomain[1] - fn.yDomain[0]),
      df: sampleCurve(fn.derivative, fn.xDomain, fn.derivativeYDomain[1] - fn.derivativeYDomain[0]),
      table: linspace(...fn.xDomain, 25).map((t) => [t, fn.f(t), fn.derivative(t)]),
    }),
    [fn],
  );

  usePublish(
    useMemo(() => {
      const scalar = (
        id: string,
        value: number,
        role: NamedTensor['role'],
        operationId: string,
      ): NamedTensor => ({ id, name: id, shape: [], axes: [], data: [value], role, operationId });
      return {
        symbols: {
          h: fmt(c.h),
          fx: fmt(r.y, 4),
          fxh: fmt(r.ahead, 4),
          slope: fmt(r.slope, 4),
          central: c.method === 'central' ? fmt(r.estimate, 4) : 'forward difference selected',
        },
        tensors: [
          scalar('x', x, 'input', 'function'),
          scalar('f(x)', r.y, 'output', 'function'),
          scalar("f'(x)", r.slope, 'grad', 'derivative'),
          scalar('estimate', r.estimate, 'grad', 'difference'),
        ],
      };
    }, [c.h, c.method, x, r]),
  );

  const [warning, message] = explain(fn, x, r.y, r.slope);
  const lineAt = (px: number, py: number, m: number): [number, number][] => [
    [x0, py + m * (x0 - px)],
    [x1, py + m * (x1 - px)],
  ];
  const handleY = Number.isNaN(r.y) ? 0 : clamp(r.y, y0, y1);

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Function"
            value={c.fn}
            options={[
              ...scalarFunctions.map((f) => ({ value: f.id, label: f.label })),
              { value: 'custom', label: 'Your expression' },
            ]}
            onChange={(fnId) => set({ fn: fnId })}
          />
          <div>
            <TextInput
              label="Your expression in x"
              value={c.expression}
              onChange={(expression) => set({ expression, fn: 'custom' })}
              hint="Use + - * / ^, sin, cos, tan, exp, ln, sqrt, tanh, abs, pi and e."
            />
            {c.fn === 'custom' && error && (
              <p role="alert" className="mt-1 text-sm text-loss">
                {error} The plot still shows the last expression that worked.
              </p>
            )}
          </div>
          <ParameterSlider
            label="Point x"
            role="input"
            value={x}
            min={x0}
            max={x1}
            step={0.05}
            onChange={(v) => set({ x: Number(v.toFixed(4)) })}
          />
          <ParameterSlider
            label="Step h"
            value={c.h}
            min={1e-10}
            max={2}
            log
            digits={3}
            onChange={(h) => set({ h })}
          />
          <Segmented
            label="Difference"
            value={c.method}
            options={[
              { value: 'forward', label: 'Forward' },
              { value: 'central', label: 'Central' },
            ]}
            onChange={(method) => set({ method })}
          />
          <Toggle
            label="Show the secant line"
            checked={c.secant}
            onChange={(secant) => set({ secant })}
          />
        </>
      }
      footer={
        <>
          <div className="space-y-1 overflow-x-auto">
            <Tex display>{`f(x) = ${fn.latex}`}</Tex>
            <Tex display>{`f'(x) = ${fn.derivativeLatex}`}</Tex>
          </div>
          <Readouts>
            <Readout label="Value f(x)" value={fmt(r.y, 4)} role="output" />
            <Readout label="Derivative, from the formula" value={fmt(r.slope, 6)} role="grad" />
            <Readout
              label={`${c.method === 'central' ? 'Central' : 'Forward'} difference estimate`}
              value={fmt(r.estimate, 6)}
            />
            <Readout label="Error of the estimate" value={fmt(r.error, 6)} />
          </Readouts>
          {warning ? (
            <Callout tone="warning">
              <p aria-live="polite">{message}</p>
            </Callout>
          ) : (
            <p className="max-w-[68ch]" aria-live="polite">
              {message}
            </p>
          )}
          {fn.note && <p className="max-w-[68ch] text-sm text-muted">{fn.note}</p>}
        </>
      }
    >
      <Plot
        title={`f, with its tangent line at x = ${fmt(x, 2)}`}
        x={fn.xDomain}
        y={fn.yDomain}
        height={320}
        origin
      >
        <Line points={curves.f} role="output" width={3} />
        {!Number.isNaN(r.slope) && !Number.isNaN(r.y) && (
          <Line points={lineAt(x, r.y, r.slope)} role="grad" />
        )}
        {c.secant && !Number.isNaN(r.estimate) && (
          <>
            <Line
              points={lineAt(r.start, r.startY, r.estimate)}
              color="var(--text)"
              style="dashed"
              width={1.75}
            />
            <Dot at={[r.start, r.startY]} color="var(--text)" hollow r={4} />
            <Dot at={[x + c.h, r.ahead]} color="var(--text)" hollow r={4} />
          </>
        )}
        <DragHandle
          at={[x, handleY]}
          axis="x"
          step={0.05}
          role="input"
          label="Point on the curve, x"
          onMove={([nx]) => set({ x: nx })}
          bounds={[x0, x1, y0, y1]}
        />
      </Plot>
      <Legend
        items={[
          { label: 'f(x)', role: 'output' },
          { label: 'Tangent', role: 'grad' },
          ...(c.secant
            ? [{ label: 'Secant', color: 'var(--text)', style: 'dashed' as const }]
            : []),
        ]}
      />
      <h4 className="text-base font-semibold">Derivative f′(x)</h4>
      <Plot
        title={`The derivative of f, marked at x = ${fmt(x, 2)}`}
        x={fn.xDomain}
        y={fn.derivativeYDomain}
        height={220}
        origin
      >
        <Line points={curves.df} role="grad" />
        <Line
          points={[
            [x, fn.derivativeYDomain[0]],
            [x, fn.derivativeYDomain[1]],
          ]}
          color="var(--muted)"
          style="dotted"
          width={1.5}
        />
        {!Number.isNaN(r.estimate) && <Dot at={[x, r.estimate]} color="var(--text)" hollow r={9} />}
        {/* Drawn last so it stays visible inside the ring. */}
        <Dot at={[x, r.slope]} role="grad" r={5} />
      </Plot>
      <p className="text-sm text-muted">
        The dot is the derivative from the formula and the ring is the estimate. Drag the point on
        the upper plot, or focus it and use the arrow keys.
      </p>
      <ChartData
        caption="f and its derivative"
        columns={['x', 'f(x)', "f'(x)"]}
        rows={curves.table}
      />
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'derivative-explorer',
  title: 'Derivative explorer',
  summary: 'Slide along a curve and compare the tangent line with finite-difference estimates.',
  config,
  Component: DerivativeExplorer,
  presets: [
    { id: 'parabola', label: 'Parabola', config: {} },
    { id: 'corner', label: 'Corner of |x|', config: { fn: 'abs', x: 0 } },
    { id: 'pole', label: 'Undefined at 0', config: { fn: 'reciprocal', x: 0 } },
    {
      id: 'roundoff',
      label: 'h too small',
      config: { fn: 'sin', x: 1, h: 1e-10, method: 'forward' },
    },
    { id: 'custom', label: 'Type your own', config: { fn: 'custom' } },
  ],
  equations: derivativeEquations,
  code: [
    {
      language: 'steps',
      code: `
Evaluate the function at x  #@function
Apply the derivative rules to get f'(x)  #@derivative
Step h away and evaluate again  #@difference
Divide the change in f by the distance  #@difference
Compare the estimate with the formula  #@error`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def f(x):
    return x**2  #@function

def df(x):
    return 2 * x  #@derivative

x, h = 1.0, 0.5
forward = (f(x + h) - f(x)) / h            #@difference
central = (f(x + h) - f(x - h)) / (2 * h)  #@difference
print(abs(forward - df(x)), abs(central - df(x)))  #@error`,
    },
    {
      language: 'pytorch',
      code: `
import torch

x = torch.tensor(1.0, requires_grad=True)
y = x**2      #@function
y.backward()  #@derivative
print(x.grad)  # tensor(2.)`,
    },
  ],
  simplifications: [
    'Typed expressions are differentiated by applying rules to the expression tree. Libraries such as PyTorch instead differentiate the operations a program actually ran.',
    'At a corner, the value shown for the derivative is a convention, not a derivative.',
  ],
});
