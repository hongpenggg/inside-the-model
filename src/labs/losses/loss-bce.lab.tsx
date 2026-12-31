import { useMemo } from 'react';
import { ControlGroup, NumberInput, ParameterSlider, Segmented } from '@/components/controls';
import { usePublish } from '@/components/inspector/store';
import { Readout } from '@/components/ui/misc';
import { bceEquations } from '@/content/equations/losses';
import { sigmoid, softplus } from '@/engine/core';
import { bce, bceWithLogits, logitOf, naiveBceFromLogit } from '@/engine/losses';
import { choice, defineConfig, num } from '@/lib/config';
import { fmt } from '@/lib/format';
import { defineLab, type LabProps } from '../types';
import { ElementTable, LossCurve, LossLayout, tensor } from './common';

interface Config {
  logit: number;
  label: '0' | '1';
}
const config = defineConfig<Config>({
  logit: num(0.8, { min: -1000, max: 1000 }),
  label: choice(['0', '1'], '1'),
});

/** -ln p or -ln(1 - p), for the curve over probabilities. */
const curveFor = (y: number) => (p: number) => bce([p], [y]).value;
const plain = (x: number) => (Number.isNaN(x) ? 'NaN' : x === Infinity ? 'Infinity' : fmt(x, 4));

function describe(p: number, y: number, loss: number): string {
  const right = y === 1 ? p : 1 - p;
  if (right > 0.9)
    return 'Confident and right: the loss is near 0 and there is little left to learn.';
  if (right < 0.1)
    return `Confident and wrong: only ${fmt(right * 100, 2)}% went to the true label, so the loss is ${fmt(loss, 2)}. It has no upper limit, while the gradient for the logit stays close to 1 in size.`;
  if (Math.abs(right - 0.5) < 0.05)
    return 'Undecided: at p = 0.5 the loss is ln 2, about 0.693, whichever label is true.';
  return right > 0.5
    ? 'Leaning the right way. More confidence would lower the loss.'
    : 'Leaning the wrong way. The gradient pushes the logit toward the true label.';
}

function Bce({ config: { logit, label }, set }: LabProps<Config>) {
  const y = Number(label);
  const r = useMemo(() => bceWithLogits([logit], [y]), [logit, y]);
  const naive = useMemo(() => naiveBceFromLogit(logit, y), [logit, y]);
  const p = sigmoid(logit);
  const dz = r.gradLogits[0] ?? 0;
  // dL/dp is unbounded; the chain rule with dp/dz = p(1-p) gives back p - y.
  const dp = y === 1 ? -1 / p : 1 / (1 - p);

  usePublish(
    useMemo(
      () => ({
        symbols: {
          p: fmt(p, 6),
          y: String(y),
          z: fmt(logit, 4),
          loss: fmt(r.value, 4),
          grad: fmt(dz, 4),
        },
        tensors: [
          tensor('logit', 'Logit', [logit], 'hidden', 'sigmoid'),
          tensor('p', 'Predicted probability', [p], 'output', 'sigmoid'),
          tensor('loss', 'Loss', [r.value], 'loss', 'loss'),
          tensor('grad', 'Gradient for the logit', [dz], 'grad', 'grad'),
        ],
      }),
      [logit, y, p, r, dz],
    ),
  );

  const setProbability = (v: number) =>
    set({ logit: logitOf(Math.min(0.999, Math.max(0.001, v))) });

  return (
    <LossLayout
      loss={r.value}
      lossHint={`True label ${label}`}
      readouts={
        <>
          <Readout label="Probability p" value={fmt(p, 4)} role="output" />
          <Readout label="Gradient dL/dz" value={fmt(dz, 4)} role="grad" hint="p − y" />
        </>
      }
      controls={
        <>
          <ControlGroup title="Prediction">
            <ParameterSlider
              label="Predicted probability"
              value={p}
              min={0.001}
              max={0.999}
              step={0.001}
              digits={3}
              role="output"
              onChange={setProbability}
            />
            <ParameterSlider
              label="Logit"
              value={logit}
              min={-10}
              max={10}
              step={0.1}
              digits={2}
              role="hidden"
              onChange={(v) => set({ logit: v })}
              hint="Both sliders set the same prediction: p = sigmoid(z)."
            />
            <NumberInput
              label="Exact logit, up to 1000 either way"
              value={logit}
              min={-1000}
              max={1000}
              onChange={(v) => set({ logit: v })}
            />
          </ControlGroup>
          <Segmented
            label="True label"
            value={label}
            options={[
              { value: '1', label: 'Label 1' },
              { value: '0', label: 'Label 0' },
            ]}
            onChange={(v) => set({ label: v })}
          />
        </>
      }
      picture={
        <LossCurve
          heading="Loss against p, for both labels"
          xLabel="probability p"
          x={[0, 1]}
          yDomain={[0, 7]}
          current={p}
          onMove={setProbability}
          moveLabel="Drag along the curve to set the probability"
          step={0.001}
          series={[
            { label: `Label ${label} (current)`, f: curveFor(y), role: 'loss' },
            { label: `Label ${1 - y}`, f: curveFor(1 - y), style: 'dashed' },
          ]}
        />
      }
      curve={
        <LossCurve
          heading="Loss against the logit"
          xLabel="logit z"
          x={[-10, 10]}
          yDomain={[0, 10]}
          current={logit}
          onMove={(v) => set({ logit: v })}
          moveLabel="Drag along the curve to set the logit"
          tangent={dz}
          series={[{ label: `Label ${label}`, f: (z) => softplus(y === 1 ? -z : z), role: 'loss' }]}
        />
      }
    >
      <p className="max-w-[68ch]" aria-live="polite">
        {describe(p, y, r.value)}
      </p>
      <p className="max-w-[68ch] text-sm">
        In the probability, the slope is dL/dp = {fmt(dp, 3)}, which grows without limit near the
        wrong end. Multiplying by dp/dz = p(1 − p) cancels that, leaving dL/dz = p − y ={' '}
        {fmt(dz, 4)}.
      </p>
      <section className="space-y-2">
        <ElementTable
          caption="The same loss computed two ways"
          columns={[
            { header: 'Probability', role: 'output' },
            { header: 'Loss', role: 'loss' },
          ]}
          rows={[
            {
              label: 'Naive: sigmoid, then log',
              cells: [plain(naive.probability), plain(naive.value)],
            },
            { label: 'Stable: softplus of the logit', cells: [plain(p), plain(r.value)] },
          ]}
        />
        <p className="max-w-[68ch] text-sm" aria-live="polite">
          {Number.isFinite(naive.value)
            ? 'Both agree here. Try the preset with a logit of 1000 to separate them.'
            : 'The naive form has failed: p rounded to exactly 0 or 1, so it took the log of 0. softplus(x) = max(x, 0) + ln(1 + e^−|x|) never exponentiates a large positive number.'}
        </p>
      </section>
    </LossLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'loss-bce',
  title: 'Binary cross entropy',
  summary: 'One yes or no prediction: probability, logit, loss and gradient kept in step.',
  config,
  Component: Bce,
  presets: [
    { id: 'fair', label: 'Fairly sure', config: {} },
    { id: 'undecided', label: 'Undecided', config: { logit: 0 } },
    { id: 'wrong', label: 'Confident and wrong', config: { logit: -6 } },
    { id: 'extreme', label: 'Logit of 1000, label 0', config: { logit: 1000, label: '0' } },
  ],
  equations: bceEquations,
  code: [
    {
      language: 'steps',
      code: `
Turn the logit into a probability with the sigmoid  #@sigmoid
Take minus the log of the probability of the true label  #@loss
Gradient for the logit: probability minus label  #@grad`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

z = 0.8
y = 1.0

p = 1 / (1 + np.exp(-z))  # 0.690  #@sigmoid
# Stable: logaddexp(0, x) is softplus(x), finite for any logit
loss = y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z)  # 0.371  #@loss
grad = p - y  # -0.310  #@grad`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

z = torch.tensor([0.8], requires_grad=True)
y = torch.tensor([1.0])

loss = F.binary_cross_entropy_with_logits(z, y)  # stable  #@loss
loss.backward()  # z.grad is sigmoid(z) - y  #@grad`,
    },
  ],
  simplifications: [
    'One example. A batch loss is the mean of these terms.',
    'Probabilities set with the slider are limited to 0.001 to 0.999. Type a logit for more extreme values.',
  ],
});
