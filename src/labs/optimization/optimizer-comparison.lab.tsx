import { useMemo } from 'react';
import { ParameterSlider, PlaybackControls, Select, Toggle } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { ContourPlot } from '@/components/plot/ContourPlot';
import { Dot, DragHandle, PlotLabel } from '@/components/plot/Plot';
import {
  adamEquations,
  adamwEquations,
  momentumEquations,
  rmspropEquations,
} from '@/content/equations/optimization';
import { getSurface } from '@/engine/calculus';
import {
  OPTIMIZER_KINDS,
  OPTIMIZER_LABELS,
  runTrajectory,
  stepsToReach,
  surfaceObjective,
  type OptimizerKind,
} from '@/engine/optimizers';
import { bool, choice, defineConfig, num } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import {
  DASHES,
  defaultRate,
  defaultStart,
  LearningRateSlider,
  MARKS,
  SeriesLegend,
  SeriesPath,
  StepChart,
  surfaceIds,
  surfaceOptions,
} from './parts';

interface Config {
  surface: string;
  x: number;
  y: number;
  steps: number;
  target: number;
  weightDecay: number;
  useSgd: boolean;
  useMomentum: boolean;
  useRmsprop: boolean;
  useAdam: boolean;
  useAdamw: boolean;
  lrSgd: number;
  lrMomentum: number;
  lrRmsprop: number;
  lrAdam: number;
  lrAdamw: number;
}

const USE = {
  sgd: 'useSgd',
  momentum: 'useMomentum',
  rmsprop: 'useRmsprop',
  adam: 'useAdam',
  adamw: 'useAdamw',
} as const;
const LR = {
  sgd: 'lrSgd',
  momentum: 'lrMomentum',
  rmsprop: 'lrRmsprop',
  adam: 'lrAdam',
  adamw: 'lrAdamw',
} as const;

const rates = (surface: string) =>
  Object.fromEntries(OPTIMIZER_KINDS.map((k) => [LR[k], defaultRate(surface, k)])) as Pick<
    Config,
    (typeof LR)[OptimizerKind]
  >;

const lr = (def: number) => num(def, { min: 0.0001, max: 2 });
const config = defineConfig<Config>({
  surface: choice(surfaceIds, 'valley'),
  x: num(-4, { min: -6, max: 6 }),
  y: num(2, { min: -6, max: 6 }),
  steps: num(100, { min: 1, max: 500, integer: true }),
  target: num(0.01, { min: 0.000001, max: 100 }),
  weightDecay: num(0.1, { min: 0, max: 1 }),
  useSgd: bool(true),
  useMomentum: bool(true),
  useRmsprop: bool(true),
  useAdam: bool(true),
  useAdamw: bool(false),
  lrSgd: lr(0.2),
  lrMomentum: lr(0.03),
  lrRmsprop: lr(0.1),
  lrAdam: lr(0.2),
  lrAdamw: lr(0.2),
});

/** One line style and marker per optimizer, fixed so that toggling others changes nothing. */
const STYLE: Record<OptimizerKind, { dash?: string; mark: (typeof MARKS)[number]; color: string }> =
  Object.fromEntries(
    OPTIMIZER_KINDS.map((k, i) => [
      k,
      {
        dash: DASHES[i],
        mark: MARKS[i]!,
        color: ['var(--text)', 'var(--param)', 'var(--hidden)', 'var(--input)', 'var(--output)'][
          i
        ]!,
      },
    ]),
  ) as never;

function Comparison({ config: c, set }: LabProps<Config>) {
  const s = getSurface(c.surface);
  const [x0, x1] = s.xDomain;
  const [y0, y1] = s.yDomain;
  const runs = useMemo(
    () =>
      OPTIMIZER_KINDS.filter((k) => c[USE[k]]).map((kind) => {
        const run = runTrajectory({
          objective: surfaceObjective(s),
          start: [c.x, c.y],
          optimizer: {
            kind,
            lr: c[LR[kind]],
            weightDecay: kind === 'adamw' ? c.weightDecay : 0,
          },
          steps: c.steps,
          tolerance: 0,
        });
        return {
          kind,
          run,
          label: OPTIMIZER_LABELS[kind],
          reached: stepsToReach(run.losses, c.target),
        };
      }),
    [s, c],
  );
  const anyDiverged = runs.some((r) => r.run.status.kind === 'diverged');
  const length = Math.max(1, ...runs.map((r) => r.run.points.length));
  const playback = usePlayback(length, { stepMs: 250, initial: length - 1 });
  const [activeOp] = useActiveOp();
  const k = playback.index;
  const change = (patch: Partial<Config>) => {
    playback.seek(Number.MAX_SAFE_INTEGER);
    set(patch);
  };

  usePublish(
    useMemo(
      () => ({
        symbols: { eta: runs.map((r) => `${r.label} ${fmt(c[LR[r.kind]], 4)}`).join(', ') },
        tensors: runs.map((r) => ({
          id: r.kind,
          name: `${r.label} position`,
          shape: [2],
          axes: ['parameter'],
          data: r.run.points[Math.min(k, r.run.points.length - 1)] ?? [],
          role: 'param' as const,
          operationId: 'update',
          colLabels: ['x', 'y'],
        })),
      }),
      [runs, k, c],
    ),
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
              change({ surface: id, ...defaultStart(getSurface(id)), ...rates(id) })
            }
          />
          <fieldset className="space-y-3">
            <legend className="mb-2 text-base font-semibold">Optimizers</legend>
            {OPTIMIZER_KINDS.map((kind) => (
              <div key={kind} className="space-y-1">
                <Toggle
                  label={OPTIMIZER_LABELS[kind]}
                  checked={c[USE[kind]]}
                  onChange={(v) => change({ [USE[kind]]: v })}
                />
                {c[USE[kind]] && (
                  <LearningRateSlider
                    label={`Rate for ${OPTIMIZER_LABELS[kind]}`}
                    value={c[LR[kind]]}
                    onChange={(v) => change({ [LR[kind]]: v })}
                  />
                )}
              </div>
            ))}
          </fieldset>
          {c.useAdamw && (
            <ParameterSlider
              label="AdamW weight decay"
              value={c.weightDecay}
              min={0}
              max={1}
              step={0.01}
              onChange={(v) => change({ weightDecay: Number(v.toFixed(2)) })}
            />
          )}
          <ParameterSlider
            label="Target loss"
            value={c.target}
            min={0.000001}
            max={100}
            log
            digits={6}
            role="loss"
            onChange={(target) => change({ target })}
          />
          <ParameterSlider
            label="Steps in the run"
            value={c.steps}
            min={1}
            max={500}
            step={1}
            digits={0}
            onChange={(v) => change({ steps: Math.round(v) })}
          />
        </>
      }
      footer={
        <>
          <div
            className="overflow-x-auto"
            tabIndex={0}
            role="group"
            aria-label="Results by optimizer"
          >
            <table className="w-full text-sm">
              <caption className="pb-1 text-left font-semibold">
                Steps to reach a loss of {fmt(c.target, 6)}
              </caption>
              <thead className="text-muted">
                <tr>
                  {[
                    'Optimizer',
                    'Rate',
                    'Steps to target',
                    'Final loss',
                    ...(anyDiverged ? ['Diverged'] : []),
                  ].map((h, i) => (
                    <th
                      key={h}
                      scope="col"
                      className={`px-2 py-1 font-medium ${i ? 'text-right' : 'text-left'}`}
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.kind} className="border-t border-line">
                    <th scope="row" className="px-2 py-1 text-left font-medium">
                      {r.label}
                    </th>
                    <td className="px-2 py-1 text-right font-mono">{fmt(c[LR[r.kind]], 4)}</td>
                    <td className="px-2 py-1 text-right font-mono">
                      {r.reached ?? `not in ${r.run.steps.length}`}
                    </td>
                    <td className="px-2 py-1 text-right font-mono text-loss">
                      {fmt(r.run.losses.at(-1) ?? 0, 5)}
                    </td>
                    {anyDiverged && (
                      <td className="px-2 py-1 text-right">
                        {r.run.status.kind === 'diverged' ? `at step ${r.run.status.step}` : 'no'}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="max-w-[68ch] text-sm">
            This table ranks one surface, one start and one set of learning rates. Change any of
            them and the order can change, so it does not say which optimizer is best in general.
          </p>
        </>
      }
    >
      {runs.length === 0 && <p>Turn on at least one optimizer to compare.</p>}
      <ContourPlot
        title={`Paths of ${runs.map((r) => r.label).join(', ')} on ${s.label} from ${fmtVec([c.x, c.y])}`}
        f={s.f}
        xDomain={s.xDomain}
        yDomain={s.yDomain}
        equalAspect={false}
        maxHeight={360}
      >
        {s.minima.map((p) => (
          <Dot key={p.join()} at={p} color="var(--text)" hollow r={6} />
        ))}
        {runs.map((r) => (
          <SeriesPath
            key={r.kind}
            {...STYLE[r.kind]}
            width={activeOp === 'update' ? 4 : 2.5}
            points={r.run.points.slice(0, k + 1).map((p) => [p[0]!, p[1]!])}
          />
        ))}
        {runs.map((r, i) => {
          // Labels sit at different distances along the paths, so they do not pile up at the end.
          const p = r.run.points[Math.min(k, 3 + 4 * i, r.run.points.length - 1)]!;
          return k > 0 ? (
            <PlotLabel key={r.kind} at={[p[0]!, p[1]!]} dy={i % 2 ? 20 : -10}>
              {r.label}
            </PlotLabel>
          ) : null;
        })}
        <DragHandle
          at={[c.x, c.y]}
          step={0.05}
          role="param"
          label="Shared start point"
          onMove={([x, y]) => change({ x, y })}
          bounds={[x0, x1, y0, y1]}
        />
      </ContourPlot>
      <SeriesLegend items={runs.map((r) => ({ label: r.label, ...STYLE[r.kind] }))} />
      <p className="text-sm text-muted">
        All paths start at the draggable point. Rings mark minima. Each optimizer keeps its own line
        style and marker.
      </p>
      <PlaybackControls
        playback={playback}
        unit="Point"
        describe={() =>
          runs
            .map(
              (r) =>
                `${r.label}: ${fmt(r.run.losses[Math.min(k, r.run.losses.length - 1)] ?? 0, 4)}`,
            )
            .join(', ') + ` (loss after ${k} steps).`
        }
      />
      {runs.length > 0 && (
        <StepChart
          title="Loss by step"
          series={runs.map((r) => ({ label: r.label, values: r.run.losses, ...STYLE[r.kind] }))}
          threshold={{ value: c.target, label: 'target' }}
          height={260}
          labels
        />
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'optimizer-comparison',
  title: 'Optimizer comparison',
  summary: 'Run several optimizers from one start on one surface and compare their paths.',
  config,
  Component: Comparison,
  presets: [
    { id: 'valley', label: 'Narrow valley', config: {} },
    {
      id: 'rosenbrock',
      label: 'Curved valley',
      config: {
        surface: 'rosenbrock',
        ...defaultStart(getSurface('rosenbrock')),
        ...rates('rosenbrock'),
        steps: 500,
        target: 0.1,
      },
    },
    {
      id: 'saddle',
      label: 'Leaving a saddle',
      config: {
        surface: 'saddle',
        x: 2.5,
        y: 0.01,
        ...rates('saddle'),
        steps: 60,
        target: 0.000001,
      },
    },
    {
      id: 'decay',
      label: 'Adam and AdamW',
      config: {
        surface: 'bowl',
        x: 2,
        y: 1.5,
        ...rates('bowl'),
        useSgd: false,
        useMomentum: false,
        useRmsprop: false,
        useAdamw: true,
        weightDecay: 0.5,
      },
    },
  ],
  equations: [...momentumEquations, ...rmspropEquations, ...adamEquations, ...adamwEquations],
  code: [
    {
      language: 'steps',
      code: `
Start every optimizer at the same point
Compute the gradient at its own current point  #@gradient
Momentum: velocity  #@velocity
Adam: first moment  #@moment
RMSProp and Adam: second moment  #@second
Adam: bias correction  #@correct
AdamW: weight decay, applied apart from the moments  #@decay
Update, then count steps until the loss reaches the target  #@update`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def loss(p):
    return 0.1 * p[0]**2 + 2.5 * p[1]**2

def gradient(p):
    return np.array([0.2 * p[0], 5 * p[1]])

def steps_to(target, update, p=(-4.0, 2.0), steps=100):
    p, state = np.array(p), {}
    for t in range(1, steps + 1):
        p = update(p, gradient(p), state, t)  #@update
        if loss(p) <= target:
            return t

def sgd(p, g, s, t, lr=0.2):
    return p - lr * g  #@gradient

def momentum(p, g, s, t, lr=0.03):
    s["u"] = 0.9 * s.get("u", 0) + g  #@velocity
    return p - lr * s["u"]

def rmsprop(p, g, s, t, lr=0.1):
    s["s"] = 0.9 * s.get("s", 0) + 0.1 * g**2  #@second
    return p - lr * g / (np.sqrt(s["s"]) + 1e-8)

def adam(p, g, s, t, lr=0.2, wd=0.0):
    s["m"] = 0.9 * s.get("m", 0) + 0.1 * g  #@moment
    s["v"] = 0.999 * s.get("v", 0) + 0.001 * g**2  #@second
    m_hat = s["m"] / (1 - 0.9**t)  #@correct
    v_hat = s["v"] / (1 - 0.999**t)  #@correct
    return p - lr * wd * p - lr * m_hat / (np.sqrt(v_hat) + 1e-8)  #@decay

for f in (sgd, momentum, rmsprop, adam):
    print(f.__name__, steps_to(0.01, f))`,
    },
  ],
  simplifications: [
    'Learning rates are not tuned equally well, so the comparison is between these settings, not between the methods at their best.',
    'RMSProp has no bias correction and uses a decay rate of 0.9.',
    'Exact gradients of a two-parameter function. Noisy, high-dimensional training behaves differently.',
  ],
});
