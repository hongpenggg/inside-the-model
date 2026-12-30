import { useMemo } from 'react';
import { Segmented } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Readout } from '@/components/ui/misc';
import { nllEquations } from '@/content/equations/losses';
import { at, logSoftmax } from '@/engine/core';
import { crossEntropy, nll } from '@/engine/losses';
import { defineConfig, num, vec } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import { defineLab, type LabProps } from '../types';
import { DragBars, ElementTable, LossCurve, LossLayout, tensor } from './common';

const NAMES = ['cat', 'dog', 'fox', 'owl'];
const VIEW = 6;
const FLOOR = -8;

interface Config {
  logits: number[];
  target: number;
}
const config = defineConfig<Config>({
  logits: vec([1.5, 0.5, -0.5, 0], { min: -1000, max: 1000 }),
  target: num(1, { min: 0, max: NAMES.length - 1, integer: true }),
});

function Nll({ config: { logits, target }, set }: LabProps<Config>) {
  const r = useMemo(() => {
    const logProbs = logSoftmax(logits);
    return { logProbs, ...nll(logProbs, target), ce: crossEntropy(logits, target) };
  }, [logits, target]);
  const [activeOp] = useActiveOp();
  const difference = Math.abs(r.value - r.ce.value);
  const setLogit = (i: number, v: number) =>
    set({ logits: logits.map((z, j) => (j === i ? v : z)) });

  usePublish(
    useMemo(() => {
      const v = (
        id: string,
        name: string,
        data: number[],
        role: 'hidden' | 'output' | 'grad',
        op: string,
      ) => tensor(id, name, data, role, op, NAMES, 'class');
      return {
        symbols: {
          z: fmtVec(logits),
          logp: fmtVec(r.logProbs, 3),
          t: `${target} (${NAMES[target]})`,
          loss: fmt(r.value, 4),
        },
        tensors: [
          v('logits', 'Logits', logits, 'hidden', 'logsoftmax'),
          v('logprobs', 'Log-probabilities', r.logProbs, 'output', 'logsoftmax'),
          v('grad', 'Gradient for log-probabilities', r.gradLogProbabilities, 'grad', 'pick'),
        ],
      };
    }, [logits, target, r]),
  );

  return (
    <LossLayout
      loss={r.value}
      lossHint="NLL of the log-softmax"
      readouts={
        <>
          <Readout label="Cross entropy of the logits" value={fmt(r.ce.value, 4)} role="loss" />
          <Readout
            label="Difference"
            value={difference === 0 ? '0' : difference.toExponential(1)}
            hint="Equal to machine precision"
          />
        </>
      }
      controls={
        <Segmented
          label="Target class"
          value={String(target)}
          options={NAMES.map((n, i) => ({ value: String(i), label: n }))}
          onChange={(v) => set({ target: Number(v) })}
        />
      }
      picture={
        <div className="space-y-3">
          <DragBars
            title="1. Logits"
            items={NAMES.map((n, i) => ({ label: n, value: at(logits, i), name: `Logit of ${n}` }))}
            min={-VIEW}
            max={VIEW}
            role="hidden"
            digits={1}
            height={130}
            onChange={setLogit}
            marked={target}
          />
          <DragBars
            title="2. Log-probabilities after log-softmax"
            items={NAMES.map((n, i) => ({ label: n, value: at(r.logProbs, i) }))}
            min={FLOOR}
            max={0}
            role="output"
            digits={3}
            height={130}
            marked={target}
            markLabel="picked"
            selected={target}
          />
          <p
            className={`rounded-md px-3 py-2 font-mono text-sm ${activeOp === 'pick' ? 'bg-raised' : ''}`}
          >
            3. NLL = −({fmt(at(r.logProbs, target), 4)}) = {fmt(r.value, 4)}
          </p>
          <p className="text-sm text-muted">
            Log-probabilities are 0 or below, so a longer gap under the top means a less likely
            class. Drag a logit bar, or focus it and use the arrow keys.
          </p>
        </div>
      }
      table={
        <ElementTable
          caption="Per class"
          columns={[
            { header: 'Log p', role: 'output', operationId: 'logsoftmax' },
            { header: 'Contribution', role: 'loss', operationId: 'pick' },
            { header: 'Grad. for log p', role: 'grad' },
            { header: 'Grad. for logit', role: 'grad' },
          ]}
          rows={NAMES.map((n, i) => ({
            label: n,
            cells: [
              fmt(at(r.logProbs, i), 4),
              i === target ? fmt(r.value, 4) : '0',
              fmt(at(r.gradLogProbabilities, i), 0),
              fmt(at(r.ce.gradLogits, i), 4),
            ],
          }))}
        />
      }
      curve={
        <LossCurve
          heading="Loss against the probability of the target"
          xLabel="target probability"
          x={[0, 1]}
          yDomain={[0, 7]}
          current={Math.exp(at(r.logProbs, target))}
          series={[{ label: '−ln p', f: (p) => -Math.log(p), role: 'loss' }]}
        />
      }
    >
      <p className="max-w-[68ch] text-sm">
        NLL only reads one entry: its gradient for the log-probabilities is −1 there and 0
        elsewhere. The competition between classes comes from log-softmax, which is why the gradient
        for the logits is again p − y. Pass NLL log-probabilities, not logits or probabilities.
      </p>
    </LossLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'loss-nll',
  title: 'Negative log-likelihood',
  summary: 'Log-softmax, then pick the target entry: cross entropy in two steps.',
  config,
  Component: Nll,
  presets: [
    { id: 'usual', label: 'Leaning right', config: {} },
    { id: 'surprised', label: 'Unlikely target', config: { logits: [4, -2, 1, 0] } },
    { id: 'sure', label: 'Near certain', config: { logits: [-3, 6, -3, -3] } },
    { id: 'huge', label: 'Huge logits', config: { logits: [1000, 0, -1000, 0] } },
  ],
  equations: nllEquations,
  code: [
    {
      language: 'steps',
      code: `
Apply log-softmax to the logits  #@logsoftmax
Read the entry at the target class and change its sign  #@pick`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

z = np.array([1.5, 0.5, -0.5, 0.0])
t = 1

shifted = z - z.max()  #@logsoftmax
log_p = shifted - np.log(np.exp(shifted).sum())  #@logsoftmax
loss = -log_p[t]  # 1.5460  #@pick`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

z = torch.tensor([[1.5, 0.5, -0.5, 0.0]])
t = torch.tensor([1])

log_p = F.log_softmax(z, dim=-1)  #@logsoftmax
loss = F.nll_loss(log_p, t)  # same as F.cross_entropy(z, t)  #@pick`,
    },
  ],
  simplifications: [
    'One example with four classes. The logits are set by hand.',
    'The bars stop at −8; smaller log-probabilities are printed above them.',
  ],
});
