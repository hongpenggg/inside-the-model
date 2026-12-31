/** The shared body of the mean squared error and mean absolute error labs: same data, two losses. */
import { useMemo, useState } from 'react';
import { ControlGroup, NumberInput } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Arrow, Dot, DragHandle, Legend, Line, Plot, usePlot } from '@/components/plot/Plot';
import { Readout } from '@/components/ui/misc';
import { at, range } from '@/engine/core';
import { mae, mse, outlierComparison } from '@/engine/losses';
import { defineConfig, vec } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import type { LabProps } from '../types';
import { ElementTable, LossCurve, LossLayout, tensor } from './common';

const LIMIT = 6;
export interface RegressionConfig {
  targets: number[];
  predictions: number[];
}
const bounds = { min: -LIMIT, max: LIMIT };
export const regressionConfig = defineConfig<RegressionConfig>({
  targets: vec([1, -2, 3, 0, 2], bounds),
  predictions: vec([2, -1, 1.5, 0.5, 2.5], bounds),
});

export const regressionPresets = [
  { id: 'near', label: 'Small errors', config: {} },
  { id: 'outlier', label: 'One outlier', config: { predictions: [1.5, -1.5, 3.5, 0.5, -4] } },
  { id: 'perfect', label: 'Perfect', config: { predictions: [1, -2, 3, 0, 2] } },
  { id: 'biased', label: 'All too high', config: { predictions: [2.5, -0.5, 4.5, 1.5, 3.5] } },
];

/** A square whose side is the residual, measured on the vertical axis, so its area is the square. */
function Square({
  x: index,
  from,
  to,
  strong,
}: {
  x: number;
  from: number;
  to: number;
  strong: boolean;
}) {
  const { x, y } = usePlot();
  const side = Math.abs(y(to) - y(from));
  return (
    <rect
      // Drawn to the left when it would run off the right edge.
      x={x(index) + side > x(x.domain[1]) ? x(index) - side : x(index)}
      y={Math.min(y(from), y(to))}
      width={side}
      height={side}
      fill="var(--loss)"
      fillOpacity={strong ? 0.34 : 0.14}
      stroke="var(--loss)"
      strokeWidth={strong ? 2 : 1}
    />
  );
}

export function RegressionLab({
  kind,
  config: { targets, predictions },
  set,
}: LabProps<RegressionConfig> & { kind: 'mse' | 'mae' }) {
  const loss = kind === 'mse' ? mse : mae;
  const r = useMemo(() => loss(predictions, targets), [loss, predictions, targets]);
  const compare = useMemo(() => outlierComparison(predictions, targets), [predictions, targets]);
  const [selected, setSelected] = useState(0);
  const [activeOp] = useActiveOp();
  const n = predictions.length;
  const names = range(n).map((i) => `${i + 1}`);

  usePublish(
    useMemo(
      () => ({
        symbols: {
          loss: fmt(r.value, 4),
          n: String(r.residuals.length),
          prediction: fmtVec(predictions),
          target: fmtVec(targets),
          grad: fmtVec(r.gradPredictions, 3),
        },
        tensors: [
          tensor('predictions', 'Predictions', predictions, 'output', 'residual'),
          tensor('targets', 'Targets', targets, 'input', 'residual'),
          tensor('residuals', 'Residuals', r.residuals, 'loss', kind === 'mse' ? 'square' : 'abs'),
          tensor('contributions', 'Contributions', r.contributions, 'loss', 'mean'),
          tensor('gradient', 'Gradient for predictions', r.gradPredictions, 'grad', 'grad'),
        ],
      }),
      [r, predictions, targets, kind],
    ),
  );

  const replace = (xs: number[], i: number, v: number) => xs.map((x, j) => (j === i ? v : x));
  const varied = (f: typeof mse) => (v: number) =>
    f(replace(predictions, selected, v), targets).value;
  const other = kind === 'mse' ? mae : mse;
  const names2 = { mse: 'Mean squared error', mae: 'Mean absolute error' };

  return (
    <LossLayout
      loss={r.value}
      lossHint={names2[kind]}
      readouts={
        <>
          <Readout
            label={kind === 'mse' ? 'MAE, same data' : 'MSE, same data'}
            value={fmt(other(predictions, targets).value, 4)}
          />
        </>
      }
      controls={
        <ControlGroup title={`Example ${selected + 1}`}>
          <p className="text-sm text-muted">
            Choose a row below, or drag a point, to select an example.
          </p>
          <NumberInput
            label="Prediction"
            value={at(predictions, selected)}
            {...bounds}
            onChange={(v) => set({ predictions: replace(predictions, selected, v) })}
          />
          <NumberInput
            label="Target"
            value={at(targets, selected)}
            {...bounds}
            onChange={(v) => set({ targets: replace(targets, selected, v) })}
          />
        </ControlGroup>
      }
      picture={
        <div className="space-y-2">
          <Plot
            title={`${names2[kind]}: predictions, targets and ${kind === 'mse' ? 'squared errors' : 'absolute errors'} of ${n} examples`}
            x={[0, n + 1]}
            y={[-LIMIT, LIMIT]}
            height={360}
            xLabel="example"
            origin
          >
            {predictions.map((p, i) => {
              const t = at(targets, i);
              const x = i + 1;
              return (
                <g key={i}>
                  {kind === 'mse' && (
                    <Square
                      x={x}
                      from={t}
                      to={p}
                      strong={activeOp === 'square' || i === selected}
                    />
                  )}
                  <Line
                    points={[
                      [x, t],
                      [x, p],
                    ]}
                    role="loss"
                    width={
                      activeOp === 'residual' || activeOp === 'abs' ? 7 : kind === 'mae' ? 4 : 2.5
                    }
                  />
                </g>
              );
            })}
            {targets.map((t, i) => (
              <g key={i}>
                <Dot at={[i + 1, t]} role="input" r={9} hollow />
                <DragHandle
                  at={[i + 1, t]}
                  axis="y"
                  role="input"
                  label={`Target ${i + 1}`}
                  bounds={[0, n + 1, -LIMIT, LIMIT]}
                  onMove={([, v]) => {
                    setSelected(i);
                    set({ targets: replace(targets, i, v) });
                  }}
                />
              </g>
            ))}
            {predictions.map((p, i) => (
              <g key={i}>
                {activeOp === 'grad' && (
                  <Arrow
                    from={[i + 1.12, p]}
                    to={[i + 1.12, p - at(r.gradPredictions, i) * 4]}
                    role="grad"
                  />
                )}
                <DragHandle
                  at={[i + 1, p]}
                  axis="y"
                  role="output"
                  label={`Prediction ${i + 1}`}
                  bounds={[0, n + 1, -LIMIT, LIMIT]}
                  onMove={([, v]) => {
                    setSelected(i);
                    set({ predictions: replace(predictions, i, v) });
                  }}
                />
              </g>
            ))}
          </Plot>
          <Legend
            items={[
              { label: 'Prediction (filled)', role: 'output' },
              { label: 'Target (ring in the picture)', role: 'input' },
              { label: kind === 'mse' ? 'Residual and its square' : 'Residual', role: 'loss' },
            ]}
          />
          <p className="text-sm text-muted">
            Drag any point up or down, or focus it and use the arrow keys.
            {kind === 'mse' &&
              ' Each square’s side is the residual, so its area is the squared error.'}
          </p>
        </div>
      }
      table={
        <ElementTable
          caption="Per example"
          selected={selected}
          onSelect={setSelected}
          columns={[
            { header: 'Residual', operationId: 'residual' },
            {
              header: kind === 'mse' ? 'Squared' : 'Absolute',
              operationId: kind === 'mse' ? 'square' : 'abs',
            },
            { header: 'Contribution', role: 'loss', operationId: 'mean' },
            { header: 'Gradient ŷ', role: 'grad', operationId: 'grad' },
            { header: 'Gradient y', role: 'grad', operationId: 'grad' },
          ]}
          rows={r.residuals.map((res, i) => ({
            label: `Example ${names[i]}`,
            cells: [
              fmt(res, 2),
              fmt(kind === 'mse' ? res * res : Math.abs(res), 3),
              fmt(at(r.contributions, i), 3),
              fmt(at(r.gradPredictions, i), 3),
              fmt(at(r.gradTargets, i), 3),
            ],
          }))}
        />
      }
      curve={
        <LossCurve
          heading={`Loss as prediction ${selected + 1} varies`}
          xLabel={`prediction ${selected + 1}`}
          x={[-LIMIT, LIMIT]}
          current={at(predictions, selected)}
          onMove={(v) => set({ predictions: replace(predictions, selected, v) })}
          moveLabel="Selected prediction on the loss curve"
          tangent={at(r.gradPredictions, selected)}
          series={[
            { label: names2[kind], f: varied(loss), role: 'loss' },
            { label: names2[kind === 'mse' ? 'mae' : 'mse'], f: varied(other), style: 'dashed' },
          ]}
        />
      }
    >
      {kind === 'mae' && (
        <>
          <ElementTable
            caption={`The largest error, example ${compare.index + 1}, under both losses`}
            columns={[
              { header: 'With it', role: 'loss' },
              { header: 'Without it' },
              { header: 'Its share' },
            ]}
            rows={(['mse', 'mae'] as const).map((k) => ({
              label: k.toUpperCase(),
              cells: [
                fmt(compare[k].with, 3),
                fmt(compare[k].without, 3),
                `${fmt(compare[k].share * 100, 0)}%`,
              ],
            }))}
          />
          <p className="max-w-[68ch] text-sm">
            MSE squares each miss, so one large miss takes a bigger share of it than of MAE. MAE
            also pushes that point no harder than any other: every gradient has size 1/n. A
            prediction that is exactly right sits on the corner of the absolute value, where the lab
            uses the subgradient 0.
          </p>
        </>
      )}
      {kind === 'mse' && (
        <p className="max-w-[68ch] text-sm">
          The gradient for a prediction is 2 × residual / n, so a point three times as far off is
          pushed three times as hard. The gradient for a target is the negative of that.
        </p>
      )}
    </LossLayout>
  );
}

export const regressionCode = (kind: 'mse' | 'mae') => {
  const sq = kind === 'mse';
  return [
    {
      language: 'steps' as const,
      code: `
Subtract each target from its prediction  #@residual
${sq ? 'Square each residual  #@square' : 'Take the absolute value of each residual  #@abs'}
Average them to get the loss  #@mean
${sq ? 'Gradient: 2 times the residual, divided by n  #@grad' : 'Gradient: the sign of the residual divided by n, with sign(0) = 0  #@grad'}`,
    },
    {
      language: 'numpy' as const,
      code: `
import numpy as np

y_hat = np.array([2.0, -1.0, 1.5, 0.5, 2.5])
y = np.array([1.0, -2.0, 3.0, 0.0, 2.0])

r = y_hat - y  #@residual
${sq ? 'loss = np.mean(r**2)  # 0.95  #@mean' : 'loss = np.mean(np.abs(r))  # 0.9  #@mean'}
${sq ? 'grad = 2 * r / r.size  #@grad' : 'grad = np.sign(r) / r.size  # np.sign(0) is 0  #@grad'}`,
    },
    {
      language: 'pytorch' as const,
      code: `
import torch
import torch.nn.functional as F

y_hat = torch.tensor([2.0, -1.0, 1.5, 0.5, 2.5], requires_grad=True)
y = torch.tensor([1.0, -2.0, 3.0, 0.0, 2.0])

loss = F.${sq ? 'mse_loss' : 'l1_loss'}(y_hat, y)  # mean by default  #@mean
loss.backward()  # fills y_hat.grad  #@grad`,
    },
  ];
};
