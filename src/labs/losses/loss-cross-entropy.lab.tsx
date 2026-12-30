import { Minus, Plus } from 'lucide-react';
import { useMemo, useState } from 'react';
import { ControlGroup, NumberInput, Segmented } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Button } from '@/components/ui/Button';
import { Readout } from '@/components/ui/misc';
import { crossEntropyEquations } from '@/content/equations/losses';
import { at } from '@/engine/core';
import { crossEntropy } from '@/engine/losses';
import { defineConfig, num, vec } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { defineLab, type LabProps } from '../types';
import { DragBars, ElementTable, LossCurve, LossLayout, tensor } from './common';

const NAMES = ['cat', 'dog', 'fox', 'owl', 'hare'];
const LIMIT = 1000;
const VIEW = 6;

interface Config {
  logits: number[];
  target: number;
}
const config = defineConfig<Config>({
  logits: vec([2, 1, 0], { min: -LIMIT, max: LIMIT, minLength: 3, maxLength: NAMES.length }),
  target: num(0, { min: 0, max: NAMES.length - 1, integer: true }),
});

function CrossEntropyLab({ config: c, set }: LabProps<Config>) {
  const { logits } = c;
  const target = Math.min(c.target, logits.length - 1);
  const names = NAMES.slice(0, logits.length);
  const r = useMemo(() => crossEntropy(logits, target), [logits, target]);
  const [picked, setSelected] = useState<number | null>(null);
  const selected = Math.min(picked ?? target, logits.length - 1);
  const [activeOp] = useActiveOp();
  const setLogit = (i: number, v: number) =>
    set({ logits: logits.map((z, j) => (j === i ? v : z)) });

  usePublish(
    useMemo(() => {
      const labels = NAMES.slice(0, logits.length);
      const v = (
        id: string,
        name: string,
        data: number[],
        role: 'hidden' | 'output' | 'grad' | 'loss',
        op: string,
      ) => tensor(id, name, data, role, op, labels, 'class');
      return {
        symbols: {
          loss: fmt(r.value, 4),
          p: fmtVec(r.probabilities, 4),
          t: `${target} (${labels[target]})`,
          z: fmtVec(logits),
          y: fmtVec(
            logits.map((_, i) => (i === target ? 1 : 0)),
            0,
          ),
          grad: fmtVec(r.gradLogits, 4),
        },
        tensors: [
          v('logits', 'Logits', logits, 'hidden', 'softmax'),
          v('probs', 'Probabilities', r.probabilities, 'output', 'softmax'),
          v('contrib', 'Contributions', r.contributions, 'loss', 'pick'),
          v('grad', 'Gradient for logits', r.gradLogits, 'grad', 'grad'),
        ],
      };
    }, [logits, target, r]),
  );

  const best = r.probabilities.indexOf(Math.max(...r.probabilities));

  return (
    <LossLayout
      loss={r.value}
      lossHint={`Target: ${at(names, target)}`}
      readouts={
        <>
          <Readout
            label="Probability of target"
            value={fmt(at(r.probabilities, target), 4)}
            role="output"
          />
          <Readout label="Most likely class" value={at(names, best)} role="output" />
        </>
      }
      controls={
        <>
          <Segmented
            label="Target class"
            value={String(target)}
            options={names.map((n, i) => ({ value: String(i), label: n }))}
            onChange={(v) => set({ target: Number(v) })}
          />
          <ControlGroup title="Classes">
            <NumberInput
              label={`Logit of ${at(names, selected)}, up to 1000 either way`}
              value={at(logits, selected)}
              min={-LIMIT}
              max={LIMIT}
              onChange={(v) => setLogit(selected, v)}
            />
            <div className="flex flex-wrap gap-2">
              <Button
                onClick={() => set({ logits: [...logits, 0] })}
                disabled={logits.length >= NAMES.length}
              >
                <Plus size={16} aria-hidden /> Add class
              </Button>
              <Button
                onClick={() =>
                  set({ logits: logits.slice(0, -1), target: Math.min(target, logits.length - 2) })
                }
                disabled={logits.length <= 3}
              >
                <Minus size={16} aria-hidden /> Remove last
              </Button>
            </div>
          </ControlGroup>
        </>
      }
      picture={
        <div className="space-y-2">
          <div
            className={cx(
              'grid gap-4 @md:grid-cols-2',
              activeOp === 'softmax' && 'rounded-md bg-raised/40',
            )}
          >
            <DragBars
              title="Logits"
              items={names.map((n, i) => ({
                label: n,
                value: at(logits, i),
                name: `Logit of ${n}`,
              }))}
              min={-VIEW}
              max={VIEW}
              role="hidden"
              digits={1}
              onChange={setLogit}
              selected={selected}
              onSelect={setSelected}
              marked={target}
            />
            <DragBars
              title="Softmax probabilities"
              items={names.map((n, i) => ({ label: n, value: at(r.probabilities, i) }))}
              min={0}
              max={1}
              role="output"
              digits={3}
              marked={target}
              selected={activeOp === 'pick' ? target : undefined}
            />
          </div>
          <p className="text-sm text-muted">
            Drag a logit bar, or focus it and use the arrow keys. The probabilities follow.
          </p>
        </div>
      }
      table={
        <ElementTable
          caption="Per class"
          selected={selected}
          onSelect={setSelected}
          columns={[
            { header: 'Logit', operationId: 'softmax' },
            { header: 'p', role: 'output', operationId: 'softmax' },
            { header: 'Target y', role: 'input' },
            { header: 'Contribution', role: 'loss', operationId: 'pick' },
            { header: 'Gradient p − y', role: 'grad', operationId: 'grad' },
          ]}
          rows={names.map((n, i) => ({
            label: n,
            cells: [
              fmt(at(logits, i), 2),
              fmt(at(r.probabilities, i), 4),
              i === target ? '1' : '0',
              fmt(at(r.contributions, i), 4),
              fmt(at(r.gradLogits, i), 4),
            ],
          }))}
        />
      }
      curve={
        <LossCurve
          heading={`Loss as the logit of ${at(names, selected)} varies`}
          xLabel={`logit of ${at(names, selected)}`}
          x={[-VIEW, VIEW]}
          current={at(logits, selected)}
          onMove={(v) => setLogit(selected, v)}
          moveLabel="Selected logit on the loss curve"
          tangent={at(r.gradLogits, selected)}
          series={[
            {
              label: 'Cross entropy',
              f: (v) =>
                crossEntropy(
                  logits.map((z, j) => (j === selected ? v : z)),
                  target,
                ).value,
              role: 'loss',
            },
          ]}
        />
      }
    >
      <p className="max-w-[68ch] text-sm">
        The gradient is the probability minus the target: it is negative only for the target class,
        so a gradient step raises that logit and lowers the others. The gradients add to 0. Only the
        target class contributes to the loss, but every logit matters through the softmax.
      </p>
    </LossLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'loss-cross-entropy',
  title: 'Categorical cross entropy',
  summary: 'Drag the logits of a small classifier and watch the loss and its gradient.',
  config,
  Component: CrossEntropyLab,
  presets: [
    { id: 'leaning', label: 'Leaning right', config: {} },
    { id: 'uniform', label: 'No idea', config: { logits: [0, 0, 0] } },
    { id: 'wrong', label: 'Confident and wrong', config: { logits: [-2, 5, 0] } },
    { id: 'five', label: 'Five classes', config: { logits: [1, 2, 0, -1, 0.5], target: 1 } },
    { id: 'huge', label: 'Huge logits', config: { logits: [1000, -1000, 0], target: 1 } },
  ],
  equations: crossEntropyEquations,
  code: [
    {
      language: 'steps',
      code: `
Turn logits into probabilities with softmax  #@softmax
Take minus the log of the probability of the target class  #@pick
Gradient for the logits: probabilities minus the one-hot target  #@grad`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

z = np.array([2.0, 1.0, 0.0])
t = 0

shifted = z - z.max()  #@softmax
log_p = shifted - np.log(np.exp(shifted).sum())  #@softmax
loss = -log_p[t]  # 0.4076  #@pick
grad = np.exp(log_p)  #@grad
grad[t] -= 1  # p - one_hot  #@grad`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

z = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
t = torch.tensor([0])

loss = F.cross_entropy(z, t)  # takes logits, not probabilities  #@pick
loss.backward()  # z.grad is softmax(z) - one_hot(t)  #@grad`,
    },
  ],
  simplifications: [
    'One example with three to five classes. A batch loss is the mean over examples.',
    'The logits are set by hand. In a model they are the outputs of the last layer.',
  ],
});
