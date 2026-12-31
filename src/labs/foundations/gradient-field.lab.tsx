import { useMemo } from 'react';
import { ParameterSlider, Select, Toggle } from '@/components/controls';
import { usePublish } from '@/components/inspector/store';
import { ContourPlot } from '@/components/plot/ContourPlot';
import {
  Arrow,
  ChartData,
  Dot,
  DragHandle,
  Legend,
  Line,
  Plot,
  PlotLabel,
} from '@/components/plot/Plot';
import { Tex } from '@/components/ui/Math';
import { Readout, Readouts } from '@/components/ui/misc';
import { gradientEquations } from '@/content/equations/calculus';
import {
  directionalDerivative,
  getSurface,
  numericalGradient,
  surfaceIds,
  surfaces,
  typicalSlope,
  type Surface,
} from '@/engine/calculus';
import { clamp, linspace } from '@/engine/core';
import { bool, choice, defineConfig, num } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import { extent } from '@/lib/scale';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

interface Config {
  surface: string;
  x: number;
  y: number;
  angle: number;
  eta: number;
  probe: boolean;
  critical: boolean;
}
const config = defineConfig<Config>({
  surface: choice(surfaceIds, 'bowl'),
  x: num(2, { min: -6, max: 6 }),
  y: num(1.5, { min: -6, max: 6 }),
  angle: num(0, { min: -180, max: 180 }),
  eta: num(0.1, { min: 0.0001, max: 1 }),
  probe: bool(true),
  critical: bool(true),
});

const startAt = (id: string) => {
  const { start } = getSurface(id);
  return { surface: id, x: start[0], y: start[1] };
};

/** A one-variable cut through the surface, with the tangent whose slope is the partial derivative. */
function Slice({
  name,
  other,
  f,
  at,
  domain,
  slope,
}: {
  name: 'x' | 'y';
  other: string;
  f: (t: number) => number;
  at: number;
  domain: [number, number];
  slope: number;
}) {
  const points = linspace(domain[0], domain[1], 121).map((t): [number, number] => [t, f(t)]);
  const value = f(at);
  const window = extent(
    points.map((p) => p[1]),
    0.1,
  );
  return (
    <div className="min-w-0">
      <h4 className="text-sm font-semibold">
        Slice along {name}, holding {other}
      </h4>
      <Plot
        title={`f along ${name} with ${other} held fixed, with the tangent of slope ${fmt(slope, 2)}`}
        x={domain}
        y={window}
        height={190}
        xLabel={name}
      >
        <Line points={points} role="output" />
        <Line
          points={[
            [domain[0], value + slope * (domain[0] - at)],
            [domain[1], value + slope * (domain[1] - at)],
          ]}
          role="grad"
        />
        <Dot at={[at, value]} role="input" />
      </Plot>
      <p className="font-mono text-sm">
        ∂f/∂{name} = <span className="text-grad">{fmt(slope, 3)}</span>
      </p>
    </div>
  );
}

function describe(s: Surface, x: number, y: number, length: number): string {
  const near = s.criticalPoints.find((c) => Math.hypot(c.point[0] - x, c.point[1] - y) < 0.04);
  if (near)
    return near.kind === 'saddle'
      ? 'You are at a saddle point. The gradient is close to zero, yet f rises in some directions and falls in others, so this is not a minimum.'
      : `You are at a ${near.kind}. The gradient is close to zero, so there is no steepest direction.`;
  if (length < 1e-9) return 'The gradient is zero here, so f is flat to first order.';
  return `f rises fastest along the solid amber arrow, by ${fmt(length, 2)} per unit of distance, and falls fastest along the dashed one. Both cross the contour line at right angles.`;
}

function GradientField({ config: c, set }: LabProps<Config>) {
  const s = getSurface(c.surface);
  const [x0, x1] = s.xDomain;
  const [y0, y1] = s.yDomain;
  const x = clamp(c.x, x0, x1);
  const y = clamp(c.y, y0, y1);
  const typical = useMemo(() => typicalSlope(s), [s]);

  const r = useMemo(() => {
    const value = s.f(x, y);
    const gradient = s.gradient(x, y);
    const [gx, gy] = gradient;
    const length = Math.hypot(gx, gy);
    const next: [number, number] = [x - c.eta * gx, y - c.eta * gy];
    const radians = (c.angle * Math.PI) / 180;
    return {
      value,
      gradient,
      length,
      numeric: numericalGradient(([a = 0, b = 0]) => s.f(a, b), [x, y]),
      radians,
      along: directionalDerivative(gradient, radians),
      next,
      predicted: -c.eta * length * length,
      actual: s.f(...next) - value,
    };
  }, [s, x, y, c.eta, c.angle]);

  const [gx, gy] = r.gradient;
  usePublish(
    useMemo(
      () => ({
        symbols: {
          grad: fmtVec(r.gradient, 3),
          dx: fmt(r.gradient[0]),
          dy: fmt(r.gradient[1]),
          slope: fmt(r.along),
          u: fmtVec([Math.cos(r.radians), Math.sin(r.radians)]),
          point: fmtVec([x, y]),
          next: fmtVec(r.next, 3),
          eta: fmt(c.eta, 4),
        },
        tensors: [
          {
            id: 'p',
            name: 'point',
            shape: [2],
            axes: ['input'],
            data: [x, y],
            role: 'input' as const,
            operationId: 'evaluate',
            colLabels: ['x', 'y'],
          },
          {
            id: 'grad',
            name: 'gradient',
            shape: [2],
            axes: ['input'],
            data: r.gradient,
            role: 'grad' as const,
            operationId: 'gradient',
            colLabels: ['x', 'y'],
          },
          {
            id: 'numeric',
            name: 'numerical gradient',
            shape: [2],
            axes: ['input'],
            data: r.numeric,
            role: 'grad' as const,
            operationId: 'check',
            colLabels: ['x', 'y'],
          },
        ],
      }),
      [r, x, y, c.eta],
    ),
  );

  // Arrow length grows with the gradient but levels off, so steep surfaces stay on screen.
  const span = Math.min(x1 - x0, y1 - y0);
  const reach = (0.3 * span * r.length) / (r.length + typical);
  const ux = r.length > 0 ? (gx / r.length) * reach : 0;
  const uy = r.length > 0 ? (gy / r.length) * reach : 0;
  const probeEnd: [number, number] = [
    x + 0.18 * span * Math.cos(r.radians),
    y + 0.18 * span * Math.sin(r.radians),
  ];

  const inView = (py: number) => clamp(py, y0 + 0.07 * (y1 - y0), y1 - 0.09 * (y1 - y0));
  // Put a label just beyond the arrow head, on the inner side when the head is near an edge.
  const beside = (tipX: number, dirX: number, dirY: number) => {
    const nearRight = tipX > x1 - 0.12 * (x1 - x0);
    const nearLeft = tipX < x0 + 0.12 * (x1 - x0);
    const left = nearRight || (dirX < 0 && !nearLeft);
    return { dx: left ? -34 : 8, dy: dirY >= 0 ? -6 : 20 };
  };

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Surface"
            value={c.surface}
            options={surfaces.map((v) => ({ value: v.id, label: v.label }))}
            onChange={(id) => set(startAt(id))}
          />
          <ParameterSlider
            label="x"
            role="input"
            value={x}
            min={x0}
            max={x1}
            step={0.05}
            onChange={(v) => set({ x: Number(v.toFixed(4)) })}
          />
          <ParameterSlider
            label="y"
            role="input"
            value={y}
            min={y0}
            max={y1}
            step={0.05}
            onChange={(v) => set({ y: Number(v.toFixed(4)) })}
          />
          <ParameterSlider
            label="Step size"
            value={c.eta}
            min={0.0001}
            max={1}
            log
            digits={4}
            onChange={(eta) => set({ eta })}
          />
          <ParameterSlider
            label="Your direction, degrees"
            role="input"
            value={c.angle}
            min={-180}
            max={180}
            step={1}
            digits={0}
            disabled={!c.probe}
            onChange={(angle) => set({ angle })}
          />
          <Toggle
            label="Show your direction"
            checked={c.probe}
            onChange={(probe) => set({ probe })}
          />
          <Toggle
            label="Mark critical points"
            checked={c.critical}
            onChange={(critical) => set({ critical })}
          />
        </>
      }
      footer={
        <>
          <div className="overflow-x-auto">
            <Tex display>{`f(x, y) = ${s.latex}`}</Tex>
          </div>
          <Readouts>
            <Readout label="Value f" value={fmt(r.value, 3)} role="output" />
            <Readout label="Gradient length" value={fmt(r.length, 3)} role="grad" />
            {c.probe && <Readout label="Slope in your direction" value={fmt(r.along, 3)} />}
          </Readouts>
          <table className="w-full max-w-md text-sm">
            <caption className="pb-1 text-left text-muted">
              Gradient from the formula and from central differences
            </caption>
            <thead>
              <tr>
                <th scope="col" className="py-1 text-left font-semibold">
                  Component
                </th>
                <th scope="col" className="py-1 text-right font-semibold">
                  Formula
                </th>
                <th scope="col" className="py-1 text-right font-semibold">
                  Numerical
                </th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {(['x', 'y'] as const).map((name, i) => (
                <tr key={name} className="border-t border-line">
                  <th scope="row" className="py-1 text-left font-sans font-normal">
                    ∂f/∂{name}
                  </th>
                  <td className="py-1 text-right text-grad">{fmt(r.gradient[i] ?? 0, 5)}</td>
                  <td className="py-1 text-right">{fmt(r.numeric[i] ?? 0, 5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="max-w-[68ch]" aria-live="polite">
            {describe(s, x, y, r.length)}
          </p>
          <p className="max-w-[68ch]">
            A step of size {fmt(c.eta, 4)} against the gradient lands at {fmtVec(r.next)}. The slope
            predicts that f changes by <span className="font-mono">{fmt(r.predicted, 3)}</span>. It
            actually changes by <span className="font-mono">{fmt(r.actual, 3)}</span>
            {r.actual > 0 ? ', uphill: the step was too long.' : '.'}
          </p>
          <p className="max-w-[68ch] text-sm text-muted">{s.note}</p>
        </>
      }
    >
      <ContourPlot
        title={`Contour plot of ${s.label} with the gradient at ${fmtVec([x, y])}`}
        f={s.f}
        xDomain={s.xDomain}
        yDomain={s.yDomain}
      >
        {c.critical &&
          s.criticalPoints.map(({ point, kind }) =>
            kind === 'minimum' ? (
              <Dot key={point.join()} at={point} color="var(--text)" hollow r={5} />
            ) : (
              <PlotLabel key={point.join()} at={point} dx={-5} dy={5}>
                {kind === 'saddle' ? '×' : '▲'}
              </PlotLabel>
            ),
          )}
        <Line points={[[x, y], r.next]} color="var(--text)" width={1.5} style="dotted" />
        <Dot at={r.next} role="input" hollow r={6} />
        {c.probe && <Arrow from={[x, y]} to={probeEnd} color="var(--text)" width={2} />}
        <Arrow from={[x, y]} to={[x + ux, y + uy]} role="grad" width={3.5} />
        <Arrow from={[x, y]} to={[x - ux, y - uy]} role="grad" style="dashed" width={3} />
        {reach > 0.04 * span && (
          <>
            <PlotLabel at={[x + ux, inView(y + uy)]} role="grad" {...beside(x + ux, ux, uy)}>
              ∇f
            </PlotLabel>
            <PlotLabel at={[x - ux, inView(y - uy)]} role="grad" {...beside(x - ux, -ux, -uy)}>
              −∇f
            </PlotLabel>
          </>
        )}
        <DragHandle
          at={[x, y]}
          step={0.05}
          role="input"
          label="Point on the surface"
          onMove={([nx, ny]) => set({ x: nx, y: ny })}
          bounds={[x0, x1, y0, y1]}
        />
      </ContourPlot>
      <Legend
        items={[
          { label: 'Gradient, steepest ascent', role: 'grad' },
          { label: 'Steepest descent', role: 'grad', style: 'dashed' },
          ...(c.probe ? [{ label: 'Your direction', color: 'var(--text)' }] : []),
          { label: 'Step downhill', color: 'var(--text)', style: 'dotted' },
        ]}
      />
      <p className="text-sm text-muted">
        Pale areas are low and rose areas are high.
        {c.critical && ' Rings mark minima, × marks saddle points and ▲ marks a maximum.'} Arrow
        lengths are compressed.
      </p>
      <div className="grid gap-4 @lg:grid-cols-2">
        <Slice
          name="x"
          other={`y = ${fmt(y, 2)}`}
          f={(t) => s.f(t, y)}
          at={x}
          domain={s.xDomain}
          slope={gx}
        />
        <Slice
          name="y"
          other={`x = ${fmt(x, 2)}`}
          f={(t) => s.f(x, t)}
          at={y}
          domain={s.yDomain}
          slope={gy}
        />
      </div>
      <ChartData
        caption="Values at the points marked on the contour plot"
        columns={['Point', 'x', 'y', 'f']}
        rows={[
          ['Current', x, y, r.value],
          ['After the step', ...r.next, s.f(...r.next)],
          ...s.criticalPoints.map((p) => [p.kind, ...p.point, s.f(...p.point)]),
        ]}
      />
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'gradient-field',
  title: 'Gradient field',
  summary: 'Move a point over a surface and watch its partial derivatives and gradient change.',
  config,
  Component: GradientField,
  presets: [
    { id: 'bowl', label: 'Round bowl', config: startAt('bowl') },
    { id: 'valley', label: 'Elongated valley', config: startAt('valley') },
    { id: 'saddle', label: 'Saddle', config: startAt('saddle') },
    { id: 'himmelblau', label: 'Four minima', config: { ...startAt('himmelblau'), eta: 0.01 } },
    { id: 'rosenbrock', label: 'Rosenbrock', config: { ...startAt('rosenbrock'), eta: 0.001 } },
  ],
  equations: gradientEquations,
  code: [
    {
      language: 'steps',
      code: `
Evaluate f at the point  #@evaluate
Differentiate in x while holding y fixed  #@partial
Differentiate in y while holding x fixed  #@partial
Stack the two results into the gradient  #@gradient
Dot the gradient with a unit direction to get the slope that way  #@direction
Subtract step size times gradient to move downhill  #@step
Check each component with central differences  #@check`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def f(p):
    x, y = p
    return x**2 + y**2  #@evaluate

def grad(p):
    x, y = p
    return np.array([2 * x, 2 * y])  #@partial

p = np.array([2.0, 1.5])
g = grad(p)  #@gradient

u = np.array([1.0, 0.0])  # a unit direction
slope = g @ u  #@direction

eta = 0.1
p_next = p - eta * g  #@step

h = 1e-5
numeric = np.array([(f(p + h * e) - f(p - h * e)) / (2 * h) for e in np.eye(2)])  #@check`,
    },
    {
      language: 'pytorch',
      code: `
import torch

p = torch.tensor([2.0, 1.5], requires_grad=True)
value = (p**2).sum()  #@evaluate
value.backward()      #@gradient
with torch.no_grad():
    p_next = p - 0.1 * p.grad  #@step`,
    },
  ],
  simplifications: [
    'Two inputs, so the surface can be drawn. A network has a partial derivative for every weight.',
    'Arrow lengths are compressed: they grow with the size of the gradient but level off.',
    'Contour levels are spaced by how often values occur, not evenly in f, so ring spacing does not show steepness directly.',
  ],
});
