import { useMemo } from 'react';
import { ParameterSlider, PlaybackControls, Segmented, SeedControl } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { ContourPlot } from '@/components/plot/ContourPlot';
import { Arrow, ChartData, Dot, DragHandle, Legend, Line, Plot } from '@/components/plot/Plot';
import { Readout, Readouts } from '@/components/ui/misc';
import { miniBatchEquations } from '@/content/equations/optimization';
import {
  batchGradientSpread,
  makeRegressionData,
  regressionLoss,
  regressionOptimum,
  runRegression,
  sampleBatchGradients,
} from '@/engine/optimizers';
import { defineConfig, num, seed } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { LearningRateSlider, SeriesLegend, StepChart } from './parts';

const N = 64;
const W: [number, number] = [-2, 5];
const B: [number, number] = [-3.5, 2.5];

interface Config {
  batch: number;
  lr: number;
  steps: number;
  noise: number;
  seed: number;
  w: number;
  b: number;
}
const config = defineConfig<Config>({
  batch: num(8, { min: 1, max: N, integer: true }),
  lr: num(0.2, { min: 0.0001, max: 2 }),
  steps: num(60, { min: 1, max: 300, integer: true }),
  noise: num(0.5, { min: 0, max: 2 }),
  seed: seed(1),
  w: num(-1, { min: W[0], max: W[1] }),
  b: num(1.5, { min: B[0], max: B[1] }),
});

const modeOf = (batch: number) => (batch === N ? 'full' : batch === 1 ? 'single' : 'mini');

function BatchSize({ config: c, set }: LabProps<Config>) {
  const miniSize = c.batch > 1 && c.batch < N ? c.batch : 8;
  const data = useMemo(() => makeRegressionData({ n: N, seed: 1, noise: c.noise }), [c.noise]);
  const loss = useMemo(
    () => (w: number, b: number) => regressionLoss(data.examples, [w, b]),
    [data],
  );
  const optimum = useMemo(() => regressionOptimum(data.examples), [data]);
  const runs = useMemo(() => {
    const go = (batchSize: number) =>
      runRegression(data, {
        batchSize,
        lr: c.lr,
        steps: c.steps,
        start: [c.w, c.b],
        seed: c.seed,
      });
    return {
      chosen: go(c.batch),
      full: go(N),
      mini: go(miniSize),
      single: go(1),
    };
  }, [data, c.batch, miniSize, c.lr, c.steps, c.w, c.b, c.seed]);
  const run = runs.chosen;
  const playback = usePlayback(run.points.length, { stepMs: 350 });
  const [activeOp] = useActiveOp();
  const k = playback.index;
  const point = useMemo<[number, number]>(() => run.points[k] ?? [c.w, c.b], [run, k, c.w, c.b]);
  const step = run.steps[Math.min(k, run.steps.length - 1)];
  const cloud = useMemo(
    () => sampleBatchGradients(data.examples, point, c.batch, 40, c.seed + k),
    [data, point, c.batch, c.seed, k],
  );
  const spread = batchGradientSpread(data.examples, point, c.batch);
  const batch = new Set(step?.batch ?? []);
  const change = (patch: Partial<Config>) => {
    playback.reset();
    set(patch);
  };
  const to = (g: readonly [number, number]): [number, number] => [
    point[0] - c.lr * g[0],
    point[1] - c.lr * g[1],
  ];

  usePublish(
    useMemo(
      () => ({
        symbols: {
          B: String(c.batch),
          gb: step ? fmtVec(step.batchGrad, 3) : 'no step',
          gi: `${batch.size} of them are averaged`,
        },
        tensors: step
          ? [
              {
                id: 'batch',
                name: 'example indices',
                shape: [step.batch.length],
                axes: ['batch'],
                data: step.batch,
                role: 'input' as const,
                operationId: 'sample',
              },
              {
                id: 'gb',
                name: 'batch gradient',
                shape: [2],
                axes: ['parameter'],
                data: step.batchGrad,
                role: 'grad' as const,
                operationId: 'gradient',
                colLabels: ['w', 'b'],
              },
              {
                id: 'g',
                name: 'full gradient',
                shape: [2],
                axes: ['parameter'],
                data: step.fullGrad,
                role: 'grad' as const,
                colLabels: ['w', 'b'],
              },
            ]
          : [],
      }),
      // batch is derived from step.
      // eslint-disable-next-line react-hooks/exhaustive-deps
      [c.batch, step],
    ),
  );

  const finalLoss = run.losses.at(-1) ?? 0;
  const best = loss(...optimum);
  const excess = (losses: number[]) => losses.map((l) => l - best);
  const curves = [
    {
      label: 'All 64',
      values: excess(runs.full.losses),
      color: 'var(--text)',
      mark: 'circle' as const,
    },
    {
      label: `Mini-batch of ${miniSize}`,
      values: excess(runs.mini.losses),
      color: 'var(--loss)',
      dash: '9 5',
      mark: 'square' as const,
    },
    {
      label: 'One example',
      values: excess(runs.single.losses),
      color: 'var(--param)',
      dash: '2 5',
      mark: 'triangle' as const,
    },
  ];
  return (
    <LabLayout
      controls={
        <>
          <Segmented
            label="Gradient from"
            value={modeOf(c.batch)}
            options={[
              { value: 'full', label: 'All 64' },
              { value: 'mini', label: 'Mini-batch' },
              { value: 'single', label: 'One' },
            ]}
            onChange={(m) => change({ batch: m === 'full' ? N : m === 'single' ? 1 : 8 })}
          />
          <ParameterSlider
            label="Batch size"
            role="input"
            value={c.batch}
            min={1}
            max={N}
            step={1}
            digits={0}
            onChange={(v) => change({ batch: Math.round(v) })}
          />
          <LearningRateSlider value={c.lr} onChange={(lr) => change({ lr })} />
          <ParameterSlider
            label="Noise in the data"
            role="input"
            value={c.noise}
            min={0}
            max={2}
            step={0.05}
            onChange={(v) => change({ noise: Number(v.toFixed(2)) })}
          />
          <ParameterSlider
            label="Steps in the run"
            value={c.steps}
            min={1}
            max={300}
            step={1}
            digits={0}
            onChange={(v) => change({ steps: Math.round(v) })}
          />
          <SeedControl value={c.seed} onChange={(s) => change({ seed: s })} />
          <p className="text-sm text-muted">The seed decides which examples land in each batch.</p>
        </>
      }
      footer={
        <>
          <div className="grid items-start gap-x-8 gap-y-5 @3xl:grid-cols-2">
            <div className="min-w-0">
              <h4 className="text-sm font-semibold">
                The data, with the examples in this batch filled
              </h4>
              <Plot
                title="Data points and the current fitted line"
                x={[-1.1, 1.1]}
                y={[-5, 3]}
                height={260}
                xLabel="x"
              >
                <Line
                  points={[
                    [-1.1, -1.1 * data.slope + data.intercept],
                    [1.1, 1.1 * data.slope + data.intercept],
                  ]}
                  color="var(--muted)"
                  style="dotted"
                />
                {data.examples.map((e, i) => (
                  <Dot
                    key={i}
                    at={[e.x, e.y]}
                    role="input"
                    r={batch.has(i) ? 5 : 3}
                    hollow={!batch.has(i)}
                  />
                ))}
                <Line
                  points={[
                    [-1.1, -1.1 * point[0] + point[1]],
                    [1.1, 1.1 * point[0] + point[1]],
                  ]}
                  role="param"
                />
              </Plot>
              <Legend
                items={[
                  { label: 'Current fit, y = wx + b', role: 'param' },
                  { label: 'Line that made the data', style: 'dotted' },
                ]}
              />
              <ChartData
                caption="The examples in the current batch"
                columns={['Example', 'x', 'y']}
                rows={(step?.batch ?? []).map((i) => [
                  String(i),
                  data.examples[i]!.x,
                  data.examples[i]!.y,
                ])}
              />
            </div>
            <div className="min-w-0 space-y-2">
              <StepChart
                title="Loss above the lowest possible, all data"
                quantity="excess loss"
                series={curves}
                height={260}
                log
              />
              <SeriesLegend items={curves} />
              <p className="text-sm text-muted">
                Each step down the axis is ten times closer to the best fit.
              </p>
            </div>
          </div>
          <table className="w-full max-w-md text-sm">
            <caption className="pb-1 text-left font-semibold">
              How far a batch gradient typically is from the full one, at this point
            </caption>
            <thead className="text-muted">
              <tr>
                <th scope="col" className="py-1 text-left font-medium">
                  Batch size
                </th>
                <th scope="col" className="py-1 text-right font-medium">
                  Root-mean-square distance
                </th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {[1, 4, 16, 64].map((n) => (
                <tr key={n} className="border-t border-line">
                  <th scope="row" className="py-1 text-left font-normal">
                    {n}
                  </th>
                  <td className="py-1 text-right text-grad">
                    {fmt(batchGradientSpread(data.examples, point, n), 4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      }
    >
      <ContourPlot
        title={`Loss over the slope w and intercept b, with the path for batch size ${c.batch}`}
        f={loss}
        xDomain={W}
        yDomain={B}
        xLabel="w"
        yLabel="b"
      >
        <Line points={runs.full.points} color="var(--text)" width={1.5} style="dashed" />
        <Line points={run.points.slice(0, k + 1)} role="param" />
        {cloud.map((g, i) => (
          <Dot key={i} at={to(g)} role="grad" r={2.5} />
        ))}
        {step && (
          <>
            <Arrow from={point} to={to(step.fullGrad)} color="var(--text)" width={2} />
            <Arrow
              from={point}
              to={to(step.batchGrad)}
              role="grad"
              width={activeOp === 'gradient' ? 6 : 3.5}
            />
          </>
        )}
        <Dot at={optimum} color="var(--text)" hollow r={6} />
        <Dot at={point} role="param" r={6} />
        <DragHandle
          at={[c.w, c.b]}
          step={0.05}
          role="param"
          label="Start point, w and b"
          onMove={([w, b]) => change({ w, b })}
          bounds={[...W, ...B]}
        />
      </ContourPlot>
      <Legend
        items={[
          { label: 'Your path', role: 'param' },
          { label: 'Path with all 64 examples', style: 'dashed', color: 'var(--text)' },
          { label: 'Step this batch gives', role: 'grad' },
          { label: 'Step all the data would give', color: 'var(--text)' },
        ]}
      />
      <p className="text-sm text-muted">
        Each small amber dot is where one of 40 other random batches would have stepped. The ring
        marks the least-squares solution.
      </p>
      <PlaybackControls
        playback={playback}
        unit="Point"
        describe={() =>
          `After ${k} steps: w = ${fmt(point[0], 3)}, b = ${fmt(point[1], 3)}, loss on all data ${fmt(run.losses[k] ?? 0, 4)}.${step ? ` Epoch ${step.epoch}.` : ''}`
        }
      />
      {run.steps.length < c.steps && (
        <p className="text-sm" role="status">
          This run diverged at step {run.steps.length + 1}: the loss grew beyond one trillion. Lower
          the learning rate.
        </p>
      )}
      <Readouts>
        <Readout label="Final loss" value={fmt(finalLoss, 4)} role="loss" />
        <Readout label="Lowest possible loss" value={fmt(best, 4)} role="loss" />
        <Readout label="Batch gradient spread here" value={fmt(spread, 4)} role="grad" />
        <Readout label="Updates per epoch" value={Math.ceil(N / c.batch)} />
      </Readouts>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'batch-size',
  title: 'Batch size and noise',
  summary:
    'Fit a line by gradient descent using all the data, a mini-batch or one example per step.',
  config,
  Component: BatchSize,
  presets: [
    { id: 'full', label: 'Full batch', config: { batch: N } },
    { id: 'mini', label: 'Mini-batch of 8', config: { batch: 8 } },
    { id: 'single', label: 'One example', config: { batch: 1 } },
    { id: 'clean', label: 'Noise-free data', config: { batch: 1, noise: 0 } },
  ],
  equations: miniBatchEquations,
  code: [
    {
      language: 'steps',
      code: `
Shuffle the examples at the start of each epoch
Take the next batch  #@sample
Average the gradient over that batch only  #@gradient
Step against it  #@update
Measure the loss on all the data to see real progress  #@loss`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(1)
x = rng.uniform(-1, 1, 64)
y = 2 * x - 1 + rng.normal(0, 0.5, 64)

w, b, lr, B = -1.0, 1.5, 0.2, 8
for epoch in range(8):
    order = rng.permutation(len(x))
    for i in range(0, len(x), B):
        batch = order[i:i + B]  #@sample
        r = w * x[batch] + b - y[batch]
        dw, db = 2 * np.mean(r * x[batch]), 2 * np.mean(r)  #@gradient
        w, b = w - lr * dw, b - lr * db  #@update
    print(epoch, np.mean((w * x + b - y)**2))  #@loss`,
      note: 'NumPy draws different random numbers from the lab, so its values differ slightly.',
    },
    {
      language: 'pytorch',
      code: `
import torch
from torch.utils.data import DataLoader, TensorDataset

x = torch.rand(64, 1) * 2 - 1
y = 2 * x - 1 + 0.5 * torch.randn(64, 1)
model = torch.nn.Linear(1, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.2)
for epoch in range(8):
    for xb, yb in DataLoader(TensorDataset(x, y), batch_size=8, shuffle=True):  #@sample
        opt.zero_grad()
        torch.nn.functional.mse_loss(model(xb), yb).backward()  #@gradient
        opt.step()  #@update`,
    },
  ],
  simplifications: [
    'A model with two parameters and 64 examples. The loss surface is a simple bowl, unlike a network’s.',
    'Batches are drawn by shuffling and taking consecutive chunks, so each example is used once per epoch.',
    'The comparison counts updates, not time: a larger batch costs more work per update.',
  ],
});
