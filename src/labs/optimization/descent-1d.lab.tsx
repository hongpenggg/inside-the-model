import { useMemo } from 'react';
import { ParameterSlider, PlaybackControls, Segmented, Select } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Arrow, ChartData, Dot, DragHandle, Legend, Line, Plot } from '@/components/plot/Plot';
import { Tex } from '@/components/ui/Math';
import { Readout, Readouts } from '@/components/ui/misc';
import { gradientDescentEquations, momentumEquations } from '@/content/equations/optimization';
import { sampleCurve } from '@/engine/calculus';
import { curveIds, curves, getCurve, runTrajectory } from '@/engine/optimizers';
import { choice, defineConfig, num } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { LearningRateSlider, RunStatusNote } from './parts';

interface Config {
  curve: string;
  x: number;
  optimizer: 'sgd' | 'momentum';
  lr: number;
  beta: number;
  steps: number;
}
const config = defineConfig<Config>({
  curve: choice(curveIds, 'parabola'),
  x: num(2.5, { min: -5, max: 5 }),
  optimizer: choice(['sgd', 'momentum'] as const, 'sgd'),
  lr: num(0.2, { min: 0.0001, max: 2 }),
  beta: num(0.9, { min: 0, max: 0.99 }),
  steps: num(20, { min: 1, max: 200, integer: true }),
});

function nearest(minima: readonly number[], x: number) {
  return minima.find((m) => Math.abs(m - x) < 0.05);
}

function Descent1D({ config: c, set }: LabProps<Config>) {
  const curve = getCurve(c.curve);
  const [x0, x1] = curve.xDomain;
  const [y0, y1] = curve.yDomain;
  const run = useMemo(
    () =>
      runTrajectory({
        objective: {
          f: ([x = 0]) => curve.f(x),
          gradient: ([x = 0]) => [curve.derivative(x)],
        },
        start: [c.x],
        optimizer: { kind: c.optimizer, lr: c.lr, beta: c.beta },
        steps: c.steps,
      }),
    [curve, c.x, c.optimizer, c.lr, c.beta, c.steps],
  );
  const shape = useMemo(
    () => sampleCurve(curve.f, curve.xDomain, curve.yDomain[1] - curve.yDomain[0]),
    [curve],
  );
  const playback = usePlayback(run.points.length, { stepMs: 600 });
  const [activeOp, setActiveOp] = useActiveOp();
  const k = playback.index;
  const x = run.points[k]?.[0] ?? 0;
  const y = run.losses[k] ?? 0;
  const g = run.gradients[k]?.[0] ?? 0;
  const next = run.points[k + 1]?.[0];
  const change = (patch: Partial<Config>) => {
    playback.reset();
    set(patch);
  };

  usePublish(
    useMemo(
      () => ({
        symbols: {
          theta: fmt(x, 4),
          g: fmt(g, 4),
          eta: fmt(c.lr, 4),
          loss: fmt(y, 4),
          vel: fmt(run.steps[k]?.detail.velocity?.[0] ?? 0, 4),
          beta: fmt(c.beta, 2),
        },
        tensors: [
          {
            id: 'theta',
            name: 'parameter',
            shape: [],
            axes: [],
            data: [x],
            role: 'param' as const,
            operationId: 'update',
          },
          {
            id: 'g',
            name: 'gradient',
            shape: [],
            axes: [],
            data: [g],
            role: 'grad' as const,
            operationId: 'gradient',
          },
          {
            id: 'loss',
            name: 'loss',
            shape: [],
            axes: [],
            data: [y],
            role: 'loss' as const,
            operationId: 'loss',
          },
        ],
      }),
      [x, g, y, c.lr, c.beta, run, k],
    ),
  );

  // Half a unit either side is enough to read the slope.
  const half = (x1 - x0) * 0.1;
  const inView = (v: number) => v >= x0 && v <= x1;
  const reached = nearest(curve.minima, x);
  const global = curve.minima.reduce(
    (a, b) => (curve.f(b) < curve.f(a) ? b : a),
    curve.minima[0] ?? 0,
  );
  const where =
    reached === undefined
      ? ''
      : Math.abs(curve.f(reached) - curve.f(global)) < 1e-9
        ? ' This is the lowest point of the curve.'
        : ` This is a local minimum: the curve is lower near x = ${fmt(global, 2)}, but every small move from here goes up.`;

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Curve"
            value={c.curve}
            options={curves.map((v) => ({ value: v.id, label: v.label }))}
            onChange={(id) => {
              const v = getCurve(id);
              change({ curve: id, x: v.start, lr: v.lr });
            }}
          />
          <Segmented
            label="Method"
            value={c.optimizer}
            options={[
              { value: 'sgd', label: 'Plain' },
              { value: 'momentum', label: 'Momentum' },
            ]}
            onChange={(optimizer) => change({ optimizer })}
          />
          <LearningRateSlider value={c.lr} onChange={(lr) => change({ lr })} />
          {c.optimizer === 'momentum' && (
            <ParameterSlider
              label="Momentum beta"
              value={c.beta}
              min={0}
              max={0.99}
              step={0.01}
              onChange={(beta) => change({ beta: Number(beta.toFixed(2)) })}
            />
          )}
          <ParameterSlider
            label="Start"
            value={c.x}
            min={x0}
            max={x1}
            step={0.01}
            onChange={(v) => change({ x: Number(v.toFixed(2)) })}
          />
          <ParameterSlider
            label="Steps in the run"
            value={c.steps}
            min={1}
            max={200}
            step={1}
            digits={0}
            onChange={(steps) => change({ steps: Math.round(steps) })}
          />
        </>
      }
      footer={
        <>
          <div
            className="max-h-80 overflow-auto"
            tabIndex={0}
            role="group"
            aria-label="Step by step values"
          >
            <table className="w-full text-sm">
              <caption className="pb-1 text-left font-semibold">
                Every step. Select a row to go to it.
              </caption>
              <thead className="text-muted">
                <tr>
                  {['Step', 'Parameter x', 'Gradient', 'Learning rate', 'Loss'].map((h) => (
                    <th key={h} scope="col" className="px-2 py-1 text-right font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {run.points.map((p, i) => (
                  <tr
                    key={i}
                    className={cx('border-t border-line', i === k && 'bg-raised font-semibold')}
                  >
                    <td className="px-2 text-right">
                      <button
                        type="button"
                        className="min-h-8 min-w-8 underline decoration-line-strong underline-offset-4"
                        aria-current={i === k ? 'step' : undefined}
                        aria-label={`Go to step ${i}`}
                        onClick={() => playback.seek(i)}
                      >
                        {i}
                      </button>
                    </td>
                    <td className="px-2 text-right text-param">{fmt(p[0] ?? 0, 4)}</td>
                    <td className="px-2 text-right text-grad">
                      {fmt(run.gradients[i]?.[0] ?? 0, 4)}
                    </td>
                    <td className="px-2 text-right">{fmt(c.lr, 4)}</td>
                    <td className="px-2 text-right text-loss">{fmt(run.losses[i] ?? 0, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ChartData
            caption="Minima of this curve"
            columns={['x', 'loss']}
            rows={curve.minima.map((m) => [m, curve.f(m)])}
          />
        </>
      }
    >
      <div className="overflow-x-auto">
        <Tex display>{`L(x) = ${curve.latex}`}</Tex>
      </div>
      <Plot
        title={`${curve.label}: gradient descent from ${fmt(c.x, 2)}`}
        x={curve.xDomain}
        y={curve.yDomain}
        height={380}
        xLabel="x"
        yLabel="loss"
      >
        <Line points={shape} role="loss" />
        {curve.minima.map((m) => (
          <Dot key={m} at={[m, curve.f(m)]} color="var(--text)" hollow r={4} />
        ))}
        {run.points.slice(0, k).map((p, i) => (
          <Dot key={i} at={[p[0] ?? 0, run.losses[i] ?? 0]} role="param" r={3.5} />
        ))}
        <Line
          points={[
            [x - half, y - g * half],
            [x + half, y + g * half],
          ]}
          role="grad"
          width={activeOp === 'gradient' ? 6 : 3}
        />
        {next !== undefined && (
          <>
            <Line
              points={[
                [next, y],
                [next, curve.f(next)],
              ]}
              color="var(--muted)"
              style="dotted"
              width={2}
            />
            <Arrow
              from={[x, y]}
              to={[next, y]}
              role="param"
              width={activeOp === 'update' ? 6 : 3}
            />
            <Dot at={[next, curve.f(next)]} role="param" hollow r={6} />
          </>
        )}
        <Dot at={[x, y]} role="param" r={activeOp === 'loss' ? 9 : 7} />
        <DragHandle
          at={[c.x, curve.f(c.x)]}
          axis="x"
          step={0.01}
          role="param"
          label="Start point on the curve, x"
          onMove={([v]) => change({ x: v })}
          bounds={[x0, x1, y0, y1]}
        />
      </Plot>
      <Legend
        items={[
          { label: 'Loss curve', role: 'loss' },
          { label: 'Tangent, slope = gradient', role: 'grad' },
          { label: 'Next step', role: 'param' },
        ]}
      />
      <p className="text-sm text-muted">
        Drag the large start point along the curve, or focus it and use the arrow keys. Rings mark
        minima.
      </p>
      <PlaybackControls
        playback={playback}
        unit="Point"
        describe={() =>
          `After ${k} steps: x = ${fmt(x, 3)}, slope ${fmt(g, 3)}.${next === undefined ? where : ''}${inView(x) ? '' : ' The point has left the plot.'}`
        }
      />
      <Readouts>
        <Readout label="Parameter x" value={fmt(x, 4)} role="param" />
        <Readout label="Gradient" value={fmt(g, 4)} role="grad" />
        <Readout label="Loss" value={fmt(y, 4)} role="loss" />
      </Readouts>
      {next !== undefined && (
        <button
          type="button"
          onClick={() => setActiveOp(activeOp === 'update' ? null : 'update')}
          aria-pressed={activeOp === 'update'}
          className="block rounded-md px-2 py-1 text-left font-mono text-sm aria-pressed:bg-raised"
        >
          next x = {fmt(x, 4)} − {fmt(c.lr, 4)} ×{' '}
          {c.optimizer === 'sgd' ? fmt(g, 4) : fmt(run.steps[k]?.detail.velocity?.[0] ?? 0, 4)} ={' '}
          {fmt(next, 4)}
        </button>
      )}
      <RunStatusNote
        status={run.status}
        steps={run.steps.length}
        finalGradient={run.gradients.at(-1) ?? []}
      />
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'descent-1d',
  title: 'Descent on a curve',
  summary: 'One parameter, so every number in a gradient descent step can be followed by hand.',
  config,
  Component: Descent1D,
  presets: [
    { id: 'steady', label: 'Steady descent', config: { curve: 'parabola', x: 2.5, lr: 0.2 } },
    { id: 'overshoot', label: 'Overshooting', config: { curve: 'parabola', x: 2.5, lr: 0.9 } },
    {
      id: 'diverge',
      label: 'Diverging',
      config: { curve: 'parabola', x: 2.5, lr: 1.2, steps: 100 },
    },
    {
      id: 'local',
      label: 'Stuck in a local minimum',
      config: { curve: 'two-wells', x: 2, lr: 0.05 },
    },
    {
      id: 'momentum',
      label: 'Momentum rolls through',
      config: { curve: 'two-wells', x: 2, lr: 0.02, optimizer: 'momentum', steps: 150 },
    },
    { id: 'ripples', label: 'Many minima', config: { curve: 'ripples', x: 4.5, lr: 0.05 } },
  ],
  equations: [...gradientDescentEquations, ...momentumEquations],
  code: [
    {
      language: 'steps',
      code: `
Evaluate the loss at x  #@loss
Take the slope of the loss at x  #@gradient
Momentum only: update the velocity  #@velocity
Subtract learning rate times gradient (or velocity)  #@update`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def loss(x):
    return x**2

def gradient(x):
    return 2 * x

x, lr, beta, u = 2.5, 0.2, 0.0, 0.0  # beta = 0.9 for momentum
for step in range(20):
    L = loss(x)  #@loss
    g = gradient(x)  #@gradient
    u = beta * u + g  #@velocity
    x = x - lr * u  #@update
print(x, loss(x))`,
    },
    {
      language: 'pytorch',
      code: `
import torch

x = torch.tensor(2.5, requires_grad=True)
opt = torch.optim.SGD([x], lr=0.2)  # momentum=0.9 for momentum
for step in range(20):
    opt.zero_grad()
    loss = x**2  #@loss
    loss.backward()  #@gradient
    opt.step()  #@update`,
    },
  ],
  simplifications: ['A single parameter. The sign of the gradient is the only direction there is.'],
});
