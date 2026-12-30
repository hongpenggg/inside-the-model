import { ArrowDown, ArrowRight } from 'lucide-react';
import { useMemo, type ReactNode } from 'react';
import { ParameterSlider, Select } from '@/components/controls';
import { usePublish, type NamedTensor } from '@/components/inspector/store';
import { ChartData, Dot, DragHandle, Line, Plot } from '@/components/plot/Plot';
import { Tex } from '@/components/ui/Math';
import { Callout } from '@/components/ui/misc';
import { chainRuleEquations } from '@/content/equations/calculus';
import {
  chainRule,
  getScalarFunction,
  sampleCurve,
  valueWindow,
  type ScalarFunction,
} from '@/engine/calculus';
import { clamp, linspace } from '@/engine/core';
import { choice, defineConfig, num } from '@/lib/config';
import { fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

const INNER = ['linear', 'square', 'sin', 'tanh', 'exp', 'reciprocal'] as const;
const OUTER = ['square', 'sin', 'exp', 'sigmoid', 'tanh', 'relu', 'softplus'] as const;
const X: [number, number] = [-2, 2];

interface Config {
  inner: (typeof INNER)[number];
  outer: (typeof OUTER)[number];
  x: number;
}
const config = defineConfig<Config>({
  inner: choice(INNER, 'linear'),
  outer: choice(OUTER, 'square'),
  x: num(1, { min: X[0], max: X[1] }),
});

/** The formula with its argument renamed, for the outer function. */
const inU = (latex: string) => latex.replace(/(?<![a-z\\])x(?![a-z])/g, 'u');

const options = (ids: readonly (typeof INNER | typeof OUTER)[number][]) =>
  ids.map((id) => ({ value: id, label: getScalarFunction(id).label }));

/** A value in the graph: what it is on the way forward, and its derivative on the way back. */
function ValueNode({
  name,
  value,
  role,
  gradName,
  grad,
}: {
  name: string;
  value: number;
  role: 'input' | 'hidden' | 'output';
  gradName: string;
  grad: number;
}) {
  return (
    <div className="flex items-baseline justify-between gap-4 @xl:block @xl:text-center">
      <p className="font-mono text-lg tabular-nums" style={{ color: `var(--${role})` }}>
        {name} = {fmt(value, 3)}
      </p>
      <p className="font-mono text-sm tabular-nums text-grad @xl:mt-3">
        {gradName} = {fmt(grad, 3)}
      </p>
    </div>
  );
}

/** An operation in the graph, with the slope it contributes. */
function Operation({ formula, local }: { formula: string; local: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col items-center gap-1 text-center text-sm @xl:flex-1">
      <Tex>{formula}</Tex>
      <ArrowRight size={20} aria-hidden className="hidden text-muted @xl:block" />
      <ArrowDown size={20} aria-hidden className="text-muted @xl:hidden" />
      <p className="text-grad">{local}</p>
    </div>
  );
}

function TangentPlot({
  title,
  fn,
  at,
  value,
  slope,
  domain,
  name,
  role,
  onMove,
}: {
  title: string;
  fn: ScalarFunction;
  at: number;
  value: number;
  slope: number;
  domain: [number, number];
  name: string;
  role: 'input' | 'hidden';
  onMove?: (v: number) => void;
}) {
  const [lo, hi] = domain;
  const window = useMemo((): [number, number] => {
    const [a, b] = valueWindow(
      linspace(lo, hi, 101).map((t) => fn.f(t)),
      60,
    );
    return Number.isFinite(value) ? [Math.min(a, value - 1), Math.max(b, value + 1)] : [a, b];
  }, [fn, lo, hi, value]);
  const points = sampleCurve(fn.f, domain, window[1] - window[0]);
  return (
    <div className="min-w-0">
      <h4 className="text-sm font-semibold">{title}</h4>
      <Plot
        title={`${title}, with the tangent at ${name} = ${fmt(at, 2)}`}
        x={domain}
        y={window}
        height={220}
        xLabel={name}
        origin
      >
        <Line points={points} color="var(--text)" />
        {Number.isFinite(slope) && (
          <Line
            points={[
              [lo, value + slope * (lo - at)],
              [hi, value + slope * (hi - at)],
            ]}
            role="grad"
          />
        )}
        {onMove ? (
          <DragHandle
            at={[at, Number.isFinite(value) ? value : 0]}
            axis="x"
            step={0.05}
            role={role}
            label="Input x on the inner curve"
            onMove={([v]) => onMove(v)}
            bounds={[lo, hi, ...window]}
          />
        ) : (
          <Dot at={[at, value]} role={role} r={6} />
        )}
      </Plot>
    </div>
  );
}

function ChainRuleLab({ config: c, set }: LabProps<Config>) {
  const inner = getScalarFunction(c.inner);
  const outer = getScalarFunction(c.outer);
  const x = c.x;
  const t = useMemo(() => chainRule(outer, inner, x), [outer, inner, x]);

  usePublish(
    useMemo(() => {
      const scalar = (
        name: string,
        value: number,
        role: NamedTensor['role'],
        operationId: string,
      ): NamedTensor => ({
        id: name,
        name,
        shape: [],
        axes: [],
        data: [value],
        role,
        operationId,
      });
      return {
        symbols: {
          x: fmt(t.x),
          u: fmt(t.u),
          y: fmt(t.y),
          dudx: fmt(t.localInner),
          dydu: fmt(t.localOuter),
          dydx: fmt(t.product),
        },
        tensors: [
          scalar('x', t.x, 'input', 'inner'),
          scalar('u', t.u, 'hidden', 'inner'),
          scalar('y', t.y, 'output', 'outer'),
          scalar('du/dx', t.localInner, 'grad', 'backward'),
          scalar('dy/du', t.localOuter, 'grad', 'backward'),
          scalar('dy/dx', t.product, 'grad', 'backward'),
        ],
      };
    }, [t]),
  );

  const uDomain: [number, number] = Number.isFinite(t.u)
    ? [Math.min(-3, Math.floor(t.u) - 1), Math.max(3, Math.ceil(t.u) + 1)]
    : [-3, 3];
  const corner = c.outer === 'relu' && t.u === 0;

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Inner function g"
            value={c.inner}
            options={options(INNER)}
            onChange={(v) => set({ inner: v as Config['inner'] })}
          />
          <Select
            label="Outer function f"
            value={c.outer}
            options={options(OUTER)}
            onChange={(v) => set({ outer: v as Config['outer'] })}
          />
          <ParameterSlider
            label="Input x"
            role="input"
            value={x}
            min={X[0]}
            max={X[1]}
            step={0.05}
            onChange={(v) => set({ x: Number(v.toFixed(4)) })}
          />
        </>
      }
      footer={
        <div className="grid gap-4 @lg:grid-cols-2">
          <TangentPlot
            title="Inner: u = g(x)"
            fn={inner}
            at={x}
            value={t.u}
            slope={t.localInner}
            domain={X}
            name="x"
            role="input"
            onMove={(v) => set({ x: clamp(v, ...X) })}
          />
          <TangentPlot
            title="Outer: y = f(u)"
            fn={outer}
            at={t.u}
            value={t.y}
            slope={t.localOuter}
            domain={uDomain}
            name="u"
            role="hidden"
          />
        </div>
      }
    >
      <div
        role="group"
        aria-label="Computation graph: values flow forward, derivatives flow backward"
        className="flex flex-col gap-3 @xl:flex-row @xl:items-center"
      >
        <ValueNode name="x" value={t.x} role="input" gradName="dy/dx" grad={t.product} />
        <Operation
          formula={`g(x) = ${inner.latex.replace(/^\\sigma\(x\) = /, '')}`}
          local={<>g′(x) = {fmt(t.localInner, 3)}</>}
        />
        <ValueNode name="u" value={t.u} role="hidden" gradName="dy/du" grad={t.localOuter} />
        <Operation
          formula={`f(u) = ${inU(outer.latex.replace(/^\\sigma\(x\) = /, ''))}`}
          local={<>f′(u) = {fmt(t.localOuter, 3)}</>}
        />
        <ValueNode name="y" value={t.y} role="output" gradName="dy/dy" grad={1} />
      </div>
      <p className="text-sm text-muted">
        Values are computed from x to y. Derivatives, in amber, are computed from y back to x.
      </p>
      <div className="space-y-2 border-t border-line pt-4" aria-live="polite">
        <p>Multiply the local derivatives along the path:</p>
        <p className="font-mono text-lg tabular-nums">
          dy/dx = <span className="text-grad">{fmt(t.localOuter, 3)}</span> ×{' '}
          <span className="text-grad">{fmt(t.localInner, 3)}</span> ={' '}
          <strong className="text-grad">{fmt(t.product, 3)}</strong>
        </p>
        <p className="text-sm text-muted">
          Numerical check, a central difference of f(g(x)): {fmt(t.numeric, 6)}
        </p>
      </div>
      {Number.isNaN(t.product) && (
        <Callout tone="warning">
          {inner.label} is undefined at x = {fmt(x, 2)}, so there is nothing to pass forward and no
          derivative to pass back.
        </Callout>
      )}
      {corner && (
        <Callout tone="warning">
          u is exactly 0, the corner of ReLU. The local derivative 0 is a convention, so the
          numerical check may disagree.
        </Callout>
      )}
      <ChartData
        caption="Forward values and backward derivatives"
        columns={['Quantity', 'Value']}
        rows={[
          ['x', t.x],
          ['u = g(x)', t.u],
          ['y = f(u)', t.y],
          ['du/dx', t.localInner],
          ['dy/du', t.localOuter],
          ['dy/dx', t.product],
        ]}
      />
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'chain-rule',
  title: 'Chain rule',
  summary:
    'Send a number forward through two functions, then multiply their slopes on the way back.',
  config,
  Component: ChainRuleLab,
  presets: [
    { id: 'linear-square', label: '(2x + 1)²', config: {} },
    {
      id: 'neuron',
      label: 'A small neuron',
      config: { inner: 'linear', outer: 'sigmoid', x: 0.5 },
    },
    { id: 'saturated', label: 'Saturated', config: { inner: 'linear', outer: 'sigmoid', x: 2 } },
    { id: 'blocked', label: 'Blocked by ReLU', config: { inner: 'linear', outer: 'relu', x: -1 } },
  ],
  equations: chainRuleEquations,
  code: [
    {
      language: 'steps',
      code: `
Forward: compute u = g(x) and keep it  #@inner
Forward: compute y = f(u)  #@outer
Backward: start with dy/dy = 1  #@backward
Multiply by the outer slope at u to get dy/du  #@backward
Multiply by the inner slope at x to get dy/dx  #@backward
Check with a central difference of f(g(x))  #@check`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

x = 1.0
u = 2 * x + 1  #@inner
y = u**2       #@outer

dy_dy = 1.0              #@backward
dy_du = dy_dy * 2 * u    #@backward
dy_dx = dy_du * 2        #@backward

h = 1e-5
f = lambda x: (2 * x + 1) ** 2
numeric = (f(x + h) - f(x - h)) / (2 * h)  #@check
print(dy_dx, numeric)`,
    },
    {
      language: 'pytorch',
      code: `
import torch

x = torch.tensor(1.0, requires_grad=True)
u = 2 * x + 1  #@inner
y = u**2       #@outer
y.backward()   #@backward
print(x.grad)  # tensor(12.)`,
    },
  ],
  simplifications: [
    'One path with scalar values. In a network, a value can feed several operations, and the derivatives arriving from each path are added.',
  ],
});
