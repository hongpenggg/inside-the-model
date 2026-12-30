import { useMemo } from 'react';
import {
  ParameterSlider,
  PlaybackControls,
  SeedControl,
  Select,
  Toggle,
} from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { ContourPlot } from '@/components/plot/ContourPlot';
import { Dot, Legend, Line, Plot, PlotLabel, ChartData } from '@/components/plot/Plot';
import { Readout, Readouts } from '@/components/ui/misc';
import { scheduleEquations } from '@/content/equations/optimization';
import { getSurface } from '@/engine/calculus';
import { linspace } from '@/engine/core';
import { learningRate, runTrajectory, surfaceObjective, type Schedule } from '@/engine/optimizers';
import { bool, choice, defineConfig, num, seed } from '@/lib/config';
import { fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { LearningRateSlider, RunStatusNote, StepChart } from './parts';

const KINDS = ['constant', 'step', 'cosine', 'warmup-cosine'] as const;
const LABELS: Record<Schedule['kind'], string> = {
  constant: 'Constant',
  step: 'Step decay',
  cosine: 'Cosine',
  'warmup-cosine': 'Warm-up then cosine',
};

interface Config {
  schedule: Schedule['kind'];
  lr: number;
  steps: number;
  warmup: number;
  every: number;
  factor: number;
  noise: number;
  seed: number;
  spikes: boolean;
  clip: boolean;
  threshold: number;
}
const config = defineConfig<Config>({
  schedule: choice(KINDS, 'warmup-cosine'),
  lr: num(0.3, { min: 0.0001, max: 2 }),
  steps: num(100, { min: 10, max: 400, integer: true }),
  warmup: num(10, { min: 0, max: 100, integer: true }),
  every: num(30, { min: 1, max: 200, integer: true }),
  factor: num(0.5, { min: 0.05, max: 1 }),
  noise: num(1, { min: 0, max: 5 }),
  seed: seed(3),
  spikes: bool(false),
  clip: bool(false),
  threshold: num(5, { min: 0.1, max: 100 }),
});

const SPIKE = { every: 17, factor: 25 };
const surface = getSurface('valley');

function scheduleFor(kind: Schedule['kind'], c: Config): Schedule {
  if (kind === 'step') return { kind, every: c.every, factor: c.factor };
  if (kind === 'cosine') return { kind, total: c.steps };
  if (kind === 'warmup-cosine')
    return { kind, total: c.steps, warmup: Math.min(c.warmup, c.steps - 1) };
  return { kind };
}

function Schedules({ config: c, set }: LabProps<Config>) {
  const runs = useMemo(() => {
    const go = (kind: Schedule['kind'], clip: boolean) =>
      runTrajectory({
        objective: surfaceObjective(surface),
        start: [-4, 2],
        optimizer: { kind: 'sgd', lr: c.lr },
        steps: c.steps,
        schedule: scheduleFor(kind, c),
        noise: c.noise,
        seed: c.seed,
        spike: c.spikes ? SPIKE : undefined,
        clip: clip ? c.threshold : undefined,
        tolerance: 0,
      });
    return {
      chosen: go(c.schedule, c.clip),
      constant: go('constant', c.clip),
      other: go(c.schedule, !c.clip),
    };
  }, [c]);
  const curves = useMemo(
    () =>
      KINDS.map((kind) => ({
        kind,
        points: linspace(0, c.steps - 1, Math.min(c.steps, 200)).map((t): [number, number] => {
          const s = Math.round(t);
          return [s, learningRate(scheduleFor(kind, c), s, c.lr)];
        }),
      })),
    [c],
  );
  const run = runs.chosen;
  const playback = usePlayback(run.points.length, { stepMs: 250, initial: run.points.length - 1 });
  const [activeOp] = useActiveOp();
  const k = playback.index;
  const step = run.steps[Math.min(k, run.steps.length - 1)];
  const point = run.points[k] ?? [-4, 2];
  const change = (patch: Partial<Config>) => {
    playback.seek(Number.MAX_SAFE_INTEGER);
    set(patch);
  };
  const lrNow = step?.lr ?? c.lr;

  usePublish(
    useMemo(
      () => ({
        symbols: {
          lr: fmt(lrNow, 5),
          W: String(c.warmup),
          T: String(c.steps),
          c: c.clip ? fmt(c.threshold, 2) : 'clipping is off',
          g: step ? `length ${fmt(step.gradNorm, 3)}` : 'no step',
          used: step ? `length ${fmt(Math.hypot(...step.usedGrad), 3)}` : 'no step',
        },
        tensors: step
          ? [
              {
                id: 'g',
                name: 'gradient',
                shape: [2],
                axes: ['parameter'],
                data: step.rawGrad,
                role: 'grad' as const,
                operationId: 'gradient',
                colLabels: ['x', 'y'],
              },
              {
                id: 'used',
                name: 'gradient after clipping',
                shape: [2],
                axes: ['parameter'],
                data: step.usedGrad,
                role: 'grad' as const,
                operationId: 'clip',
                colLabels: ['x', 'y'],
              },
            ]
          : [],
      }),
      [step, lrNow, c],
    ),
  );

  const clipped = run.steps.filter((s) => s.clipped).length;
  const worst = run.losses.reduce((a, b) => Math.max(a, b), 0);
  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Schedule"
            value={c.schedule}
            options={KINDS.map((k2) => ({ value: k2, label: LABELS[k2] }))}
            onChange={(schedule) => change({ schedule })}
          />
          <LearningRateSlider value={c.lr} onChange={(lr) => change({ lr })} />
          {c.schedule === 'warmup-cosine' && (
            <ParameterSlider
              label="Warm-up steps"
              value={c.warmup}
              min={0}
              max={100}
              step={1}
              digits={0}
              onChange={(v) => change({ warmup: Math.round(v) })}
            />
          )}
          {c.schedule === 'step' && (
            <>
              <ParameterSlider
                label="Decay every"
                value={c.every}
                min={1}
                max={200}
                step={1}
                digits={0}
                onChange={(v) => change({ every: Math.round(v) })}
              />
              <ParameterSlider
                label="Multiply by"
                value={c.factor}
                min={0.05}
                max={1}
                step={0.05}
                onChange={(v) => change({ factor: Number(v.toFixed(2)) })}
              />
            </>
          )}
          <ParameterSlider
            label="Steps in the run"
            value={c.steps}
            min={10}
            max={400}
            step={1}
            digits={0}
            onChange={(v) => change({ steps: Math.round(v) })}
          />
          <ParameterSlider
            label="Gradient noise"
            role="grad"
            value={c.noise}
            min={0}
            max={5}
            step={0.1}
            digits={1}
            onChange={(v) => change({ noise: Number(v.toFixed(1)) })}
          />
          <SeedControl value={c.seed} onChange={(s) => change({ seed: s })} />
          <Toggle
            label="Occasional large gradient"
            hint="Every 17th gradient is 25 times bigger."
            checked={c.spikes}
            onChange={(spikes) => change({ spikes })}
          />
          <Toggle label="Clip gradients" checked={c.clip} onChange={(clip) => change({ clip })} />
          {c.clip && (
            <ParameterSlider
              label="Clipping threshold"
              role="grad"
              value={c.threshold}
              min={0.1}
              max={100}
              log
              onChange={(threshold) => change({ threshold })}
            />
          )}
        </>
      }
      footer={
        <>
          <div className="grid items-start gap-x-8 gap-y-5 @3xl:grid-cols-2">
            <StepChart
              title="Loss by step"
              series={[
                { label: `${LABELS[c.schedule]}${c.clip ? ', clipped' : ''}`, values: run.losses },
                ...(c.schedule === 'constant'
                  ? []
                  : [
                      {
                        label: `Constant${c.clip ? ', clipped' : ''}`,
                        values: runs.constant.losses,
                        color: 'var(--text)',
                        dash: '9 5',
                      },
                    ]),
                {
                  label: `${LABELS[c.schedule]}, ${c.clip ? 'not clipped' : 'clipped'}`,
                  values: runs.other.losses,
                  color: 'var(--muted)',
                  dash: '2 5',
                },
              ]}
              current={k}
              height={240}
            />
            <StepChart
              title="Gradient length by step"
              quantity="gradient length"
              series={[
                {
                  label: 'before clipping',
                  values: run.steps.map((s) => s.gradNorm),
                  color: 'var(--grad)',
                },
              ]}
              threshold={c.clip ? { value: c.threshold, label: 'threshold' } : undefined}
              height={240}
              emphasise={activeOp === 'clip'}
              current={Math.min(k, run.steps.length - 1)}
            />
          </div>
          <Legend
            items={[
              { label: 'Chosen run', role: 'loss' },
              ...(c.schedule === 'constant'
                ? []
                : [{ label: 'Constant rate', style: 'dashed' as const, color: 'var(--text)' }]),
              { label: c.clip ? 'Without clipping' : 'With clipping', style: 'dotted' },
            ]}
          />
        </>
      }
    >
      <div>
        <h4 className="text-sm font-semibold">Learning rate at each step</h4>
        <Plot
          title={`Learning rate schedules with ${LABELS[c.schedule]} selected`}
          x={[0, c.steps]}
          y={[0, c.lr * 1.15]}
          height={200}
          xLabel="step"
        >
          {curves.map((curve) => (
            <Line
              key={curve.kind}
              points={curve.points}
              role={curve.kind === c.schedule ? 'param' : undefined}
              width={curve.kind === c.schedule ? (activeOp === 'schedule' ? 6 : 3.5) : 1.25}
              style={
                { constant: 'dashed', step: 'dotted', cosine: 'solid', 'warmup-cosine': 'solid' }[
                  curve.kind
                ] as 'solid'
              }
              opacity={curve.kind === c.schedule ? 1 : 0.7}
            />
          ))}
          {curves.map((curve, i) => {
            const p = curve.points[Math.floor(curve.points.length * [0.72, 0.56, 0.4, 0.2][i]!)]!;
            return (
              <PlotLabel
                key={curve.kind}
                at={p}
                role={curve.kind === c.schedule ? 'param' : undefined}
                dy={-6}
              >
                {curve.kind === 'warmup-cosine' ? 'warm-up' : curve.kind}
              </PlotLabel>
            );
          })}
          <Dot at={[Math.min(k, c.steps - 1), lrNow]} role="param" r={6} />
        </Plot>
        <ChartData
          caption="Learning rate by step"
          columns={['Step', ...KINDS.map((s) => LABELS[s])]}
          rows={curves[0]!.points.map((p, i) => [
            String(p[0]),
            ...curves.map((cv) => fmt(cv.points[i]![1], 4)),
          ])}
          maxRows={20}
        />
      </div>
      <ContourPlot
        title="Path of the chosen run on the elongated valley"
        f={surface.f}
        xDomain={surface.xDomain}
        yDomain={surface.yDomain}
        maxHeight={360}
      >
        <Line
          points={run.points.slice(0, k + 1).map((p) => [p[0]!, p[1]!])}
          role="param"
          width={2}
        />
        <Dot at={[0, 0]} color="var(--text)" hollow r={6} />
        <Dot at={[-4, 2]} role="param" hollow />
        <Dot at={[point[0]!, point[1]!]} role="param" r={7} />
      </ContourPlot>
      <p className="text-sm text-muted">
        Plain gradient descent on the elongated valley from the hollow violet ring. The black ring
        is the minimum.
      </p>
      <PlaybackControls
        playback={playback}
        unit="Point"
        describe={() =>
          `After ${k} steps: loss ${fmt(run.losses[k] ?? 0, 4)}. Next learning rate ${fmt(lrNow, 4)}.${step?.spiked ? ' This gradient is one of the large ones.' : ''}${step?.clipped ? ' It was clipped.' : ''}`
        }
      />
      <Readouts>
        <Readout label="Final loss" value={fmt(run.losses.at(-1) ?? 0, 4)} role="loss" />
        <Readout label="Highest loss" value={fmt(worst, 2)} role="loss" />
        <Readout
          label="Steps clipped"
          value={c.clip ? `${clipped} of ${run.steps.length}` : 'off'}
          role="grad"
        />
      </Readouts>
      {run.status.kind === 'diverged' && (
        <RunStatusNote
          status={run.status}
          steps={run.steps.length}
          finalGradient={run.gradients.at(-1) ?? []}
        />
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'schedules',
  title: 'Schedules and clipping',
  summary: 'Change the learning rate over a run, and cap the size of unusually large gradients.',
  config,
  Component: Schedules,
  presets: [
    { id: 'constant', label: 'Constant, noisy', config: { schedule: 'constant' } },
    { id: 'warm', label: 'Warm-up then cosine', config: {} },
    {
      id: 'spikes',
      label: 'Large gradients',
      config: { schedule: 'constant', spikes: true, noise: 1 },
    },
    {
      id: 'clipped',
      label: 'Large gradients, clipped',
      config: { schedule: 'constant', spikes: true, noise: 1, clip: true },
    },
  ],
  equations: scheduleEquations,
  code: [
    {
      language: 'steps',
      code: `
Work out the learning rate for this step  #@schedule
Compute the gradient  #@gradient
If the gradient is longer than the threshold, shrink it to that length  #@clip
Take the step  #@update`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def rate(t, base=0.3, warmup=10, total=100):
    if t < warmup:
        return base * (t + 1) / warmup  #@schedule
    progress = (t - warmup) / (total - warmup)
    return 0.5 * base * (1 + np.cos(np.pi * progress))  #@schedule

rng = np.random.default_rng(3)
p, threshold = np.array([-4.0, 2.0]), 5.0
for t in range(100):
    g = np.array([0.2, 5.0]) * p + rng.normal(0, 1, 2)  #@gradient
    norm = np.linalg.norm(g)
    if norm > threshold:
        g = g * (threshold / norm)  #@clip
    p = p - rate(t) * g  #@update
print(p)`,
      note: 'NumPy draws different noise from the lab.',
    },
    {
      language: 'pytorch',
      code: `
import math
import torch

p = torch.tensor([-4.0, 2.0], requires_grad=True)
opt = torch.optim.SGD([p], lr=0.3)

def factor(t, warmup=10, total=100):
    if t < warmup:
        return (t + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (t - warmup) / (total - warmup)))

sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)  #@schedule
for t in range(100):
    opt.zero_grad()
    (0.1 * p[0]**2 + 2.5 * p[1]**2).backward()  #@gradient
    torch.nn.utils.clip_grad_norm_([p], 5.0)  #@clip
    opt.step()  #@update
    sched.step()`,
    },
  ],
  simplifications: [
    'Gradient noise is added independently to each component, standing in for mini-batch noise.',
    'The large gradients arrive at fixed steps so that runs can be compared. Real spikes are not scheduled.',
    'Plain gradient descent on a two-parameter valley. A schedule that helps here need not help a given network.',
  ],
});
