import { useMemo } from 'react';
import { ParameterSlider, Segmented } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Legend, Line, Plot, PlotLabel, DragHandle, usePlot } from '@/components/plot/Plot';
import { Readout } from '@/components/ui/misc';
import { hingeEquations } from '@/content/equations/losses';
import { softplus } from '@/engine/core';
import { hinge } from '@/engine/losses';
import { choice, defineConfig, num } from '@/lib/config';
import { fmt } from '@/lib/format';
import { defineLab, type LabProps } from '../types';
import { ElementTable, LossCurve, LossLayout, tensor } from './common';

interface Config {
  score: number;
  label: '-1' | '1';
}
const config = defineConfig<Config>({
  score: num(0.4, { min: -4, max: 4 }),
  label: choice(['-1', '1'], '1'),
});

/** Shades the scores that cost nothing. */
function FlatRegion({ from, to }: { from: number; to: number }) {
  const { x, height } = usePlot();
  const [a, b] = [x(from), x(to)];
  return (
    <rect
      x={Math.min(a, b)}
      y={14}
      width={Math.abs(b - a)}
      height={height - 56}
      fill="var(--line)"
      opacity={0.45}
    />
  );
}

function Hinge({ config: { score, label }, set }: LabProps<Config>) {
  const y = Number(label);
  const r = useMemo(() => hinge([score], [y]), [score, y]);
  const margin = r.margins[0] ?? 0;
  const grad = r.gradScores[0] ?? 0;
  const [activeOp] = useActiveOp();
  const loss = (s: number) => hinge([s], [y]).value;
  const xs = [-4, y, 4];
  const current: [number, number] = [score, r.value];

  usePublish(
    useMemo(
      () => ({
        symbols: { loss: fmt(r.value, 3), y: fmt(y, 0), s: fmt(score, 2) },
        tensors: [
          tensor('score', 'Score', [score], 'output', 'margin'),
          tensor('loss', 'Loss', [r.value], 'loss', 'hinge'),
          tensor('grad', 'Gradient for the score', [grad], 'grad'),
        ],
      }),
      [r, y, score, grad],
    ),
  );

  return (
    <LossLayout
      loss={r.value}
      lossHint={`True label ${y > 0 ? '+1' : '−1'}`}
      readouts={
        <>
          <Readout label="Margin y × s" value={fmt(margin, 2)} />
          <Readout label="Gradient dL/ds" value={fmt(grad, 0)} role="grad" />
        </>
      }
      controls={
        <>
          <ParameterSlider
            label="Score"
            value={score}
            min={-4}
            max={4}
            step={0.1}
            role="output"
            onChange={(v) => set({ score: v })}
          />
          <Segmented
            label="True label"
            value={label}
            options={[
              { value: '1', label: '+1' },
              { value: '-1', label: '−1' },
            ]}
            onChange={(v) => set({ label: v })}
          />
        </>
      }
      picture={
        <div className="space-y-2">
          <Plot
            title={`Hinge loss against the score for label ${label}`}
            x={[-4, 4]}
            y={[0, 5]}
            height={300}
            xLabel="score s"
          >
            <FlatRegion from={y} to={4 * y} />
            <Line
              points={xs.map((s): [number, number] => [s, loss(s)])}
              role="loss"
              width={activeOp === 'hinge' ? 5 : 3}
            />
            <Line
              points={Array.from({ length: 81 }, (_, i): [number, number] => {
                const s = -4 + i / 10;
                return [s, softplus(-y * s)];
              })}
              style="dashed"
            />
            <Line
              points={[
                [0, 0],
                [0, 5],
              ]}
              style="dotted"
              width={1.5}
            />
            <Line
              points={[
                [y, 0],
                [y, 5],
              ]}
              width={1.5}
            />
            <PlotLabel at={[y, 4.4]} dx={y > 0 ? 8 : -92}>
              margin 1
            </PlotLabel>
            <PlotLabel at={[2.5 * y, 1.2]} dx={-40}>
              flat
            </PlotLabel>
            <DragHandle
              at={current}
              axis="x"
              role="loss"
              label="Drag the score along the curve"
              bounds={[-4, 4, 0, 5]}
              onMove={([v]) => set({ score: v })}
            />
          </Plot>
          <Legend
            items={[
              { label: 'Hinge', role: 'loss' },
              { label: 'Logistic, ln(1 + e^−ys), for comparison', style: 'dashed' },
            ]}
          />
          <p className="max-w-[68ch] text-sm" aria-live="polite">
            {margin > 1
              ? 'Beyond the margin: the loss is 0 and so is the gradient. Moving the score further changes nothing.'
              : margin === 1
                ? 'Exactly at the kink. The slope is −y on one side and 0 on the other; the lab uses 0.'
                : margin > 0
                  ? 'Right side of zero but inside the margin: still a small cost.'
                  : 'Wrong side: the loss grows in a straight line, and the push on the score does not get stronger.'}
          </p>
        </div>
      }
      table={
        <ElementTable
          caption="This example"
          columns={[
            { header: 'Score', role: 'output', operationId: 'margin' },
            { header: 'Label', role: 'input', operationId: 'margin' },
            { header: 'Margin', operationId: 'margin' },
            { header: 'Loss term', role: 'loss', operationId: 'hinge' },
            { header: 'Gradient', role: 'grad' },
          ]}
          rows={[
            {
              label: 'Example',
              cells: [fmt(score, 2), fmt(y, 0), fmt(margin, 2), fmt(r.value, 3), fmt(grad, 0)],
            },
          ]}
        />
      }
      curve={
        <LossCurve
          heading="Gradient against the score"
          xLabel="score s"
          x={[-4, 4]}
          yDomain={[-1.5, 1.5]}
          current={score}
          series={[{ label: 'dL/ds', f: (s) => hinge([s], [y]).gradScores[0] ?? 0, role: 'grad' }]}
        />
      }
    />
  );
}

export const lab = defineLab<Config>({
  id: 'loss-hinge',
  title: 'Hinge loss',
  summary: 'A score, a margin and the flat region where nothing is learned.',
  config,
  Component: Hinge,
  presets: [
    { id: 'inside', label: 'Inside the margin', config: {} },
    { id: 'safe', label: 'Beyond the margin', config: { score: 2.5 } },
    { id: 'kink', label: 'At the kink', config: { score: 1 } },
    { id: 'wrong', label: 'Wrong side', config: { score: -2 } },
  ],
  equations: hingeEquations,
  code: [
    {
      language: 'steps',
      code: `
Multiply the score by the label to get the margin  #@margin
The loss is 1 minus the margin, or 0 if that is negative  #@hinge`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

s = np.array([0.4])
y = np.array([1.0])  # labels are -1 or +1

margin = y * s  #@margin
loss = np.maximum(0, 1 - margin).mean()  # 0.6  #@hinge
grad = np.where(margin < 1, -y, 0.0) / s.size  # 0 at the kink`,
    },
    {
      language: 'pytorch',
      code: `
import torch

s = torch.tensor([0.4], requires_grad=True)
y = torch.tensor([1.0])

loss = torch.clamp(1 - y * s, min=0).mean()  #@hinge
loss.backward()`,
    },
  ],
  simplifications: [
    'One binary example. Multiclass hinge losses compare the true class score with the others.',
    'torch.clamp passes a gradient at its boundary, so at the exact kink PyTorch gives a different subgradient from the 0 used here.',
  ],
});
