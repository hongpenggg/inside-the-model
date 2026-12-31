import { lazy, Suspense, useMemo } from 'react';
import { ParameterSlider, PlaybackControls, Select, Toggle } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { ContourPlot } from '@/components/plot/ContourPlot';
import { Arrow, Dot, DragHandle, Legend, Line, PlotLabel } from '@/components/plot/Plot';
import { Readout, Readouts } from '@/components/ui/misc';
import { Tex } from '@/components/ui/Math';
import {
  adamEquations,
  adamwEquations,
  gradientDescentEquations,
  momentumEquations,
  rmspropEquations,
} from '@/content/equations/optimization';
import { getSurface, typicalSlope } from '@/engine/calculus';
import {
  OPTIMIZER_KINDS,
  OPTIMIZER_LABELS,
  runTrajectory,
  surfaceObjective,
  type OptimizerKind,
} from '@/engine/optimizers';
import { bool, choice, defineConfig, num } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import {
  defaultRate,
  defaultStart,
  LearningRateSlider,
  optimizerOptions,
  RunStatusNote,
  StepChart,
  surfaceIds,
  surfaceOptions,
} from './parts';

/** Only downloaded and drawn once the 3-D view is opened. */
const SurfacePlot = lazy(async () => ({
  default: (await import('@/components/plot/SurfacePlot')).SurfacePlot,
}));

interface Config {
  surface: string;
  x: number;
  y: number;
  optimizer: OptimizerKind;
  lr: number;
  beta: number;
  rho: number;
  beta1: number;
  beta2: number;
  weightDecay: number;
  steps: number;
  preview: boolean;
  view3d: boolean;
}
const config = defineConfig<Config>({
  surface: choice(surfaceIds, 'bowl'),
  x: num(2, { min: -6, max: 6 }),
  y: num(1.5, { min: -6, max: 6 }),
  optimizer: choice(OPTIMIZER_KINDS, 'sgd'),
  lr: num(0.1, { min: 0.0001, max: 2 }),
  beta: num(0.9, { min: 0, max: 0.99 }),
  rho: num(0.9, { min: 0, max: 0.999 }),
  beta1: num(0.9, { min: 0, max: 0.99 }),
  beta2: num(0.999, { min: 0, max: 0.9999 }),
  weightDecay: num(0, { min: 0, max: 1 }),
  steps: num(60, { min: 1, max: 500, integer: true }),
  preview: bool(true),
  view3d: bool(false),
});

type Row = { label: string; values: readonly number[]; op: string; role?: string };

function Descent2D({ config: c, set }: LabProps<Config>) {
  const s = getSurface(c.surface);
  const [x0, x1] = s.xDomain;
  const [y0, y1] = s.yDomain;
  const typical = useMemo(() => typicalSlope(s), [s]);
  const run = useMemo(
    () =>
      runTrajectory({
        objective: surfaceObjective(s),
        start: [c.x, c.y],
        optimizer: {
          kind: c.optimizer,
          lr: c.lr,
          beta: c.beta,
          rho: c.rho,
          beta1: c.beta1,
          beta2: c.beta2,
          weightDecay: c.weightDecay,
        },
        steps: c.steps,
      }),
    [s, c.x, c.y, c.optimizer, c.lr, c.beta, c.rho, c.beta1, c.beta2, c.weightDecay, c.steps],
  );
  const playback = usePlayback(run.points.length, { stepMs: 350 });
  const [activeOp] = useActiveOp();
  const k = playback.index;
  const point = useMemo(() => (run.points[k] ?? [0, 0]) as [number, number], [run, k]);
  const gradient = (run.gradients[k] ?? [0, 0]) as [number, number];
  const loss = run.losses[k] ?? 0;
  // The update taken from here, or the last one taken when this is the final point.
  const stepIndex = Math.min(k, run.steps.length - 1);
  const step = run.steps[stepIndex];
  const atLast = k >= run.steps.length;

  /** A change to the run starts playback again from the first point. */
  const change = (patch: Partial<Config>) => {
    playback.reset();
    set(patch);
  };

  usePublish(
    useMemo(() => {
      const pair = (
        id: string,
        name: string,
        data: readonly number[] | undefined,
        role: NamedTensor['role'],
        operationId: string,
      ): NamedTensor[] =>
        data
          ? [
              {
                id,
                name,
                shape: [2],
                axes: ['parameter'],
                data,
                role,
                operationId,
                colLabels: ['x', 'y'],
              },
            ]
          : [];
      const d = step?.detail;
      const vec = (v: readonly number[] | undefined) => (v ? fmtVec(v, 3) : 'not used here');
      return {
        symbols: {
          theta: fmtVec(point, 3),
          g: vec(d?.grad),
          eta: fmt(c.lr, 4),
          loss: fmt(loss, 4),
          vel: vec(d?.velocity),
          v: vec(d?.v),
          m: vec(d?.m),
          mhat: vec(d?.mHat),
          vhat: vec(d?.vHat),
          beta: fmt(c.beta, 3),
          rho: fmt(c.rho, 3),
          b1: fmt(c.beta1, 3),
          b2: fmt(c.beta2, 4),
          wd: fmt(c.weightDecay, 3),
          eps: '1e-8',
        },
        tensors: [
          ...pair('theta', 'parameters', point, 'param', 'update'),
          ...pair('g', 'gradient', d?.grad, 'grad', 'gradient'),
          ...pair('vel', 'velocity', d?.velocity, 'hidden', 'velocity'),
          ...pair('m', 'first moment', d?.m, 'hidden', 'moment'),
          ...pair('v', 'second moment', d?.v, 'hidden', 'second'),
          ...pair('delta', 'step', d?.delta, 'param', 'update'),
        ],
      };
    }, [point, loss, step, c]),
  );

  const span = Math.min(x1 - x0, y1 - y0);
  const length = Math.hypot(...gradient);
  const reach = length > 0 ? (0.25 * span * length) / (length + typical) / length : 0;
  const downhill: [number, number] = [
    point[0] - reach * gradient[0],
    point[1] - reach * gradient[1],
  ];
  const next = run.points[k + 1] as [number, number] | undefined;
  const outside = point[0] < x0 || point[0] > x1 || point[1] < y0 || point[1] > y1;
  const path = run.points.map((p) => [p[0]!, p[1]!] as [number, number]);

  const d = step?.detail;
  const rows: Row[] = d
    ? [
        { label: 'Gradient g', values: d.grad, op: 'gradient', role: 'text-grad' },
        ...(c.weightDecay > 0 && c.optimizer !== 'adamw'
          ? [
              {
                label: 'g plus L2 penalty',
                values: d.effectiveGrad,
                op: 'decay',
                role: 'text-grad',
              },
            ]
          : []),
        ...(d.velocity ? [{ label: 'Velocity', values: d.velocity, op: 'velocity' }] : []),
        ...(d.m ? [{ label: 'First moment m', values: d.m, op: 'moment' }] : []),
        ...(d.v
          ? [
              {
                label: c.optimizer === 'rmsprop' ? 'Mean squared gradient s' : 'Second moment v',
                values: d.v,
                op: 'second',
              },
            ]
          : []),
        ...(d.mHat ? [{ label: 'Corrected m̂', values: d.mHat, op: 'correct' }] : []),
        ...(d.vHat ? [{ label: 'Corrected v̂', values: d.vHat, op: 'correct' }] : []),
        { label: 'Effective rate', values: d.effectiveLr, op: 'update' },
        ...(c.optimizer === 'adamw'
          ? [{ label: 'Weight decay part', values: d.decay, op: 'decay' }]
          : []),
        { label: 'Step taken', values: d.delta, op: 'update', role: 'text-param' },
      ]
    : [];

  const slider = (
    key: 'beta' | 'rho' | 'beta1' | 'beta2' | 'weightDecay',
    label: string,
    max: number,
    stepSize: number,
    digits: number,
  ) => (
    <ParameterSlider
      label={label}
      value={c[key]}
      min={0}
      max={max}
      step={stepSize}
      digits={digits}
      onChange={(v) => change({ [key]: Number(v.toFixed(4)) })}
    />
  );

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Surface"
            value={c.surface}
            options={surfaceOptions}
            onChange={(id) =>
              change({
                surface: id,
                ...defaultStart(getSurface(id)),
                lr: defaultRate(id, c.optimizer),
              })
            }
          />
          <Select
            label="Optimizer"
            value={c.optimizer}
            options={optimizerOptions}
            onChange={(optimizer) =>
              change({
                optimizer,
                lr: defaultRate(c.surface, optimizer),
                weightDecay: optimizer === 'adamw' ? 0.1 : 0,
              })
            }
          />
          <LearningRateSlider value={c.lr} onChange={(lr) => change({ lr })} />
          {c.optimizer === 'momentum' && slider('beta', 'Momentum beta', 0.99, 0.01, 2)}
          {c.optimizer === 'rmsprop' && slider('rho', 'Decay rate rho', 0.999, 0.001, 3)}
          {(c.optimizer === 'adam' || c.optimizer === 'adamw') && (
            <>
              {slider('beta1', 'Beta 1', 0.99, 0.01, 2)}
              {slider('beta2', 'Beta 2', 0.9999, 0.0001, 4)}
            </>
          )}
          {slider(
            'weightDecay',
            c.optimizer === 'adamw' ? 'Weight decay' : 'L2 penalty',
            1,
            0.01,
            2,
          )}
          <ParameterSlider
            label="Steps in the run"
            value={c.steps}
            min={1}
            max={500}
            step={1}
            digits={0}
            onChange={(steps) => change({ steps: Math.round(steps) })}
          />
          <Toggle
            label="Preview the whole run"
            checked={c.preview}
            onChange={(preview) => set({ preview })}
          />
          <Toggle label="3-D view" checked={c.view3d} onChange={(view3d) => set({ view3d })} />
        </>
      }
      footer={
        <>
          <Readouts>
            <Readout label="Steps taken" value={k} />
            <Readout label="x" value={fmt(point[0], 4)} role="param" />
            <Readout label="y" value={fmt(point[1], 4)} role="param" />
            <Readout label="Loss" value={fmt(loss, 4)} role="loss" />
            <Readout label="Gradient length" value={fmt(length, 4)} role="grad" />
          </Readouts>
          <div className="grid items-start gap-x-8 gap-y-5 @3xl:grid-cols-2">
            <StepChart
              title="Loss by step"
              series={[{ label: 'loss', values: run.losses }]}
              current={k}
              emphasise={activeOp === 'loss'}
            />
            {d ? (
              <div
                className="min-w-0 overflow-x-auto"
                tabIndex={0}
                role="group"
                aria-label="Values inside the update"
              >
                <table className="w-full text-sm">
                  <caption className="pb-1 text-left font-semibold">
                    {OPTIMIZER_LABELS[c.optimizer]}, {atLast ? 'last' : 'next'} update (number{' '}
                    {stepIndex + 1})
                  </caption>
                  <thead className="text-muted">
                    <tr>
                      <th scope="col" className="py-1 text-left font-medium">
                        Quantity
                      </th>
                      <th scope="col" className="py-1 pl-2 text-right font-medium">
                        x
                      </th>
                      <th scope="col" className="py-1 pl-2 text-right font-medium">
                        y
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr
                        key={r.label}
                        className={cx('border-t border-line', activeOp === r.op && 'bg-raised')}
                      >
                        <th scope="row" className="py-1 text-left font-normal">
                          {r.label}
                        </th>
                        {[0, 1].map((i) => (
                          <td
                            key={i}
                            className={cx('py-1 pl-2 text-right font-mono tabular-nums', r.role)}
                          >
                            {fmt(r.values[i] ?? 0, 4)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="text-sm">
                No update is taken: the gradient here is already zero. Drag the start somewhere
                else.
              </p>
            )}
          </div>
          <p className="max-w-[68ch] text-sm text-muted">{s.note}</p>
        </>
      }
    >
      <div className="overflow-x-auto">
        <Tex display>{`L(x, y) = ${s.latex}`}</Tex>
      </div>
      <ContourPlot
        title={`Contour plot of ${s.label} with the path from ${fmtVec([c.x, c.y])}`}
        f={s.f}
        xDomain={s.xDomain}
        yDomain={s.yDomain}
      >
        {s.criticalPoints.map(({ point: p, kind }) =>
          kind === 'minimum' ? (
            <Dot key={p.join()} at={p} color="var(--text)" hollow r={5} />
          ) : (
            <PlotLabel key={p.join()} at={p} dx={-5} dy={5}>
              {kind === 'saddle' ? '×' : '▲'}
            </PlotLabel>
          ),
        )}
        {c.preview && <Line points={path} role="param" width={1.5} style="dotted" />}
        <Line points={path.slice(0, k + 1)} role="param" />
        {path.slice(1, k + 1).map((p, i) => (
          <Dot key={i} at={p} role="param" r={3} />
        ))}
        {next && (
          <Arrow
            from={point}
            to={next}
            color="var(--text)"
            width={activeOp === 'update' ? 5 : 2.5}
          />
        )}
        {k > 0 && <Dot at={point} role="param" r={7} />}
        <Arrow
          from={point}
          to={downhill}
          role="grad"
          style="dashed"
          width={activeOp === 'gradient' ? 6 : 3}
        />
        <DragHandle
          at={[c.x, c.y]}
          step={0.05}
          role="param"
          label="Start point"
          onMove={([x, y]) => change({ x, y })}
          bounds={[x0, x1, y0, y1]}
        />
      </ContourPlot>
      <Legend
        items={[
          { label: 'Path so far', role: 'param' },
          ...(c.preview
            ? [{ label: 'Rest of the run', role: 'param' as const, style: 'dotted' as const }]
            : []),
          { label: 'Downhill direction, −∇L', role: 'grad', style: 'dashed' },
          { label: 'Next step', color: 'var(--text)' },
        ]}
      />
      <p className="text-sm text-muted">
        Drag the round start point, or focus it and use the arrow keys. Rings mark minima and ×
        marks saddle points.
      </p>
      <PlaybackControls
        playback={playback}
        unit="Point"
        describe={() =>
          `After ${k} steps: x = ${fmt(point[0], 3)}, y = ${fmt(point[1], 3)}, loss ${fmt(loss, 4)}.${outside ? ' The point has left the plot.' : ''}`
        }
      />
      <RunStatusNote
        status={run.status}
        steps={run.steps.length}
        finalGradient={run.gradients.at(-1) ?? []}
      />
      {c.view3d && (
        <Suspense fallback={<p className="text-sm">Loading the 3-D view</p>}>
          <SurfacePlot
            title={`3-D surface of ${s.label} with the path so far`}
            f={s.f}
            xDomain={s.xDomain}
            yDomain={s.yDomain}
            path={run.points}
            current={k}
            heightScale={s.id === 'himmelblau' || s.id === 'rosenbrock' ? 'log' : 'linear'}
          />
          <p className="text-sm text-muted">
            Drag to rotate, or focus the surface and use the arrow keys.
            {(s.id === 'himmelblau' || s.id === 'rosenbrock') &&
              ' Heights use a logarithmic scale, so the tall walls do not flatten the valleys.'}
          </p>
        </Suspense>
      )}
    </LabLayout>
  );
}

const preset = (surface: string, lr: number, more: Partial<Config> = {}): Partial<Config> => ({
  surface,
  lr,
  ...defaultStart(getSurface(surface)),
  ...more,
});

export const lab = defineLab<Config>({
  id: 'descent-2d',
  title: 'Descent on a surface',
  summary: 'Follow gradient descent and its relatives over a surface, one update at a time.',
  config,
  Component: Descent2D,
  presets: [
    { id: 'small', label: 'Too small', config: preset('bowl', 0.005) },
    { id: 'good', label: 'Reasonable', config: preset('bowl', 0.1) },
    { id: 'large', label: 'Too large (diverges)', config: preset('bowl', 1.3) },
    {
      id: 'valley',
      label: 'Oscillating in a narrow valley',
      config: preset('valley', 0.38, { steps: 100 }),
    },
    { id: 'saddle', label: 'Saddle', config: preset('saddle', 0.1, { steps: 30 }) },
  ],
  equations: [
    ...gradientDescentEquations,
    ...momentumEquations,
    ...rmspropEquations,
    ...adamEquations,
    ...adamwEquations,
  ],
  code: [
    {
      language: 'steps',
      code: `
Measure the loss where you are  #@loss
Compute the gradient there  #@gradient
Momentum: add the gradient to a decaying velocity  #@velocity
Adam: update the running mean of the gradient  #@moment
RMSProp and Adam: update the running mean of the squared gradient  #@second
Adam: correct both means for starting at zero  #@correct
AdamW: shrink the weights directly  #@decay
Move against the gradient, scaled by the learning rate  #@update`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def loss(p):
    return p[0]**2 + p[1]**2

def gradient(p):
    return np.array([2 * p[0], 2 * p[1]])

def run(kind, lr, steps=60, p=(2.0, 1.5), beta=0.9, rho=0.9,
        beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0):
    p = np.array(p)
    u, s, m, v = (np.zeros(2) for _ in range(4))
    for t in range(1, steps + 1):
        L = loss(p)  #@loss
        g = gradient(p)  #@gradient
        if kind != "adamw":
            g = g + wd * p  # an L2 penalty  #@decay
        if kind == "sgd":
            step = -lr * g  #@update
        elif kind == "momentum":
            u = beta * u + g  #@velocity
            step = -lr * u  #@update
        elif kind == "rmsprop":
            s = rho * s + (1 - rho) * g**2  #@second
            step = -lr * g / (np.sqrt(s) + eps)  #@update
        else:
            m = beta1 * m + (1 - beta1) * g  #@moment
            v = beta2 * v + (1 - beta2) * g**2  #@second
            m_hat = m / (1 - beta1**t)  #@correct
            v_hat = v / (1 - beta2**t)  #@correct
            step = -lr * m_hat / (np.sqrt(v_hat) + eps)  #@update
            if kind == "adamw":
                step = step - lr * wd * p  #@decay
        p = p + step  #@update
    return p

print(run("sgd", 0.1))
print(run("adam", 0.2))`,
    },
    {
      language: 'pytorch',
      code: `
import torch

p = torch.tensor([2.0, 1.5], requires_grad=True)
opt = torch.optim.SGD([p], lr=0.1)  # or Adam, AdamW, RMSprop(alpha=0.9)
for step in range(60):
    opt.zero_grad()
    loss = (p**2).sum()  #@loss
    loss.backward()      #@gradient
    opt.step()           #@update`,
    },
  ],
  simplifications: [
    'Two parameters, so the loss can be drawn. A network has millions and its surface cannot be pictured this way.',
    'The loss and its gradient are exact here. Training on data gives noisy gradients; see the batch size lab.',
    'The dashed amber arrow is compressed: it grows with the gradient but levels off.',
    'In the 3-D view the path is drawn on top, even where the surface would hide it.',
  ],
  notes:
    'A run stops as converged when the gradient and the last step are both shorter than 0.001, and as diverged when a parameter passes one million or the loss passes one trillion.',
});
