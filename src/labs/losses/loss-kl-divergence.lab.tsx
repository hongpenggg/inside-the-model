import { useMemo, useState } from 'react';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Callout, Readout, roleColor } from '@/components/ui/misc';
import { klEquations } from '@/content/equations/losses';
import { at, sum } from '@/engine/core';
import { klDivergence, setProbability } from '@/engine/losses';
import { custom, defineConfig } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { defineLab, type LabProps } from '../types';
import { DragBars, ElementTable, LossCurve, LossLayout, tensor } from './common';

const NAMES = ['cat', 'dog', 'fox', 'owl'];

interface Config {
  p: number[];
  q: number[];
}
const distribution = (def: number[]) =>
  custom(def, (v) =>
    Array.isArray(v) &&
    v.length === NAMES.length &&
    v.every((x) => typeof x === 'number' && x >= 0 && x <= 1) &&
    Math.abs(sum(v as number[]) - 1) < 1e-6
      ? (v as number[])
      : undefined,
  );
const config = defineConfig<Config>({
  p: distribution([0.6, 0.25, 0.1, 0.05]),
  q: distribution([0.25, 0.25, 0.25, 0.25]),
});

const finite = (x: number, d = 4) => fmt(x, d);

/** Signed bars around a zero line, one per term of the sum. */
function Terms({ values, active }: { values: number[]; active: boolean }) {
  const peak = Math.max(0.5, ...values.filter(Number.isFinite).map(Math.abs));
  return (
    <div
      role="group"
      aria-label="Contribution of each outcome"
      className={cx(active && 'bg-raised')}
    >
      <p className="mb-1 text-sm font-semibold text-loss">Terms p ln(p / q)</p>
      <div className="flex gap-1.5">
        {values.map((v, i) => {
          const half = Number.isFinite(v) ? (Math.abs(v) / peak) * 50 : 50;
          return (
            <div key={i} className="flex-1 text-center text-sm">
              <div className="font-mono tabular-nums">{finite(v, 3)}</div>
              <div aria-hidden className="relative mx-auto h-24 max-w-16 rounded-md bg-raised">
                <span
                  className="absolute inset-x-1.5"
                  style={{
                    bottom: v >= 0 ? '50%' : `${50 - half}%`,
                    height: `${half}%`,
                    background: roleColor('loss'),
                    opacity: v >= 0 ? 0.8 : 0.4,
                  }}
                />
                <span className="absolute inset-x-0 top-1/2 h-px bg-line-strong" />
              </div>
              <div className="font-semibold">{NAMES[i]}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Kl({ config: { p, q }, set }: LabProps<Config>) {
  const r = useMemo(() => klDivergence(p, q), [p, q]);
  const reverse = useMemo(() => klDivergence(q, p), [p, q]);
  const [selected, setSelected] = useState(0);
  const [activeOp] = useActiveOp();

  usePublish(
    useMemo(() => {
      const v = (
        id: string,
        name: string,
        data: number[],
        role: 'input' | 'output' | 'loss' | 'grad',
        op: string,
      ) => tensor(id, name, data, role, op, NAMES, 'outcome');
      return {
        symbols: {
          p: fmtVec(p, 3),
          q: fmtVec(q, 3),
          loss: fmt(r.value, 4),
          entropy: fmt(r.entropy, 4),
          ce: fmt(r.crossEntropy, 4),
        },
        tensors: [
          v('p', 'P', p, 'input', 'ratio'),
          v('q', 'Q', q, 'output', 'ratio'),
          v('terms', 'Terms', r.contributions, 'loss', 'sum'),
          v('gradq', 'Gradient for Q', r.gradQ, 'grad', 'grad'),
        ],
      };
    }, [p, q, r]),
  );

  const bars = (key: 'p' | 'q', title: string) => (
    <DragBars
      title={title}
      items={NAMES.map((n, i) => ({
        label: n,
        value: at(key === 'p' ? p : q, i),
        name: `${key.toUpperCase()} of ${n}`,
      }))}
      min={0}
      max={1}
      step={0.01}
      height={140}
      role={key === 'p' ? 'input' : 'output'}
      onChange={(i, v) => set({ [key]: setProbability(key === 'p' ? p : q, i, v) })}
      selected={selected}
      onSelect={setSelected}
    />
  );
  const curve = (f: (other: number[]) => number) => (v: number) =>
    f(setProbability(q, selected, v));

  return (
    <LossLayout
      loss={r.value}
      lossHint="D(P‖Q), in nats"
      readouts={
        <>
          <Readout label="Swapped: D(Q‖P)" value={fmt(reverse.value, 4)} role="loss" />
          <Readout label="Entropy H(P)" value={fmt(r.entropy, 4)} />
          <Readout label="Cross entropy H(P,Q)" value={fmt(r.crossEntropy, 4)} />
        </>
      }
      controls={
        <div className="space-y-3 text-sm">
          <p>
            Each distribution always adds to 1. When you set one bar, the other three are rescaled
            in proportion to fill the rest.
          </p>
          <p className="font-mono">
            sum of P = {fmt(sum(p), 3)}
            <br />
            sum of Q = {fmt(sum(q), 3)}
          </p>
        </div>
      }
      picture={
        <div className="space-y-4">
          <div className="grid gap-4 @md:grid-cols-2">
            {bars('p', 'P, the reference')}
            {bars('q', 'Q, the approximation')}
          </div>
          <Terms values={r.contributions} active={activeOp === 'sum' || activeOp === 'ratio'} />
          <p className="text-sm text-muted">
            Faded bars below the line are negative terms, where Q gives more than P.
          </p>
        </div>
      }
      table={
        <ElementTable
          caption="Per outcome"
          selected={selected}
          onSelect={setSelected}
          columns={[
            { header: 'p', role: 'input', operationId: 'ratio' },
            { header: 'q', role: 'output', operationId: 'ratio' },
            { header: 'Term', role: 'loss', operationId: 'sum' },
            { header: 'Grad. q', role: 'grad', operationId: 'grad' },
            { header: 'Grad. logit of q', role: 'grad' },
          ]}
          rows={NAMES.map((n, i) => ({
            label: n,
            cells: [
              fmt(at(p, i), 3),
              fmt(at(q, i), 3),
              finite(at(r.contributions, i)),
              finite(at(r.gradQ, i), 3),
              fmt(at(r.gradQLogits, i), 3),
            ],
          }))}
        />
      }
      curve={
        <LossCurve
          heading={`Divergence as Q of ${at(NAMES, selected)} varies`}
          xLabel={`q of ${at(NAMES, selected)}`}
          x={[0, 1]}
          yDomain={[0, 3]}
          current={at(q, selected)}
          onMove={(v) => set({ q: setProbability(q, selected, v) })}
          moveLabel="Selected Q probability on the curve"
          step={0.01}
          series={[
            { label: 'D(P‖Q)', f: curve((x) => klDivergence(p, x).value), role: 'loss' },
            { label: 'D(Q‖P)', f: curve((x) => klDivergence(x, p).value), style: 'dashed' },
          ]}
        />
      }
    >
      {r.explanation && (
        <Callout tone="warning" title="D(P‖Q) is infinite">
          {r.explanation} Here that is {r.impossible.map((i) => NAMES[i]).join(' and ')}.
        </Callout>
      )}
      {reverse.explanation && (
        <Callout tone="warning" title="D(Q‖P) is infinite">
          Q gives probability to {reverse.impossible.map((i) => NAMES[i]).join(' and ')}, which P
          says is impossible.
        </Callout>
      )}
      <p className="max-w-[68ch] text-sm">
        A term with p = 0 counts as 0, because p ln p goes to 0 as p does. The two directions
        average over different distributions, so they generally differ. H(P,Q) = H(P) + D(P‖Q).
      </p>
    </LossLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'loss-kl-divergence',
  title: 'KL divergence',
  summary: 'Edit two distributions and compare D(P‖Q) with D(Q‖P), term by term.',
  config,
  Component: Kl,
  presets: [
    { id: 'uniform', label: 'Q is uniform', config: {} },
    { id: 'same', label: 'Identical', config: { q: [0.6, 0.25, 0.1, 0.05] } },
    {
      id: 'narrow',
      label: 'Q too narrow',
      config: { p: [0.4, 0.4, 0.1, 0.1], q: [0.85, 0.05, 0.05, 0.05] },
    },
    { id: 'impossible', label: 'Q says impossible', config: { q: [0.7, 0.3, 0, 0] } },
    { id: 'onehot', label: 'One-hot P', config: { p: [1, 0, 0, 0], q: [0.7, 0.1, 0.1, 0.1] } },
  ],
  equations: klEquations,
  code: [
    {
      language: 'steps',
      code: `
For each outcome with p above 0, take ln(p / q)  #@ratio
Multiply by p and add the terms  #@sum
Gradient for q: minus p over q  #@grad`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

p = np.array([0.6, 0.25, 0.1, 0.05])
q = np.array([0.25, 0.25, 0.25, 0.25])

m = p > 0  # 0 log 0 = 0
terms = np.zeros_like(p)
terms[m] = p[m] * np.log(p[m] / q[m])  #@ratio
kl = terms.sum()  # 0.3532  #@sum
grad_q = -p / q  #@grad`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

p = torch.tensor([0.6, 0.25, 0.1, 0.05])
q = torch.tensor([0.25, 0.25, 0.25, 0.25])

# The first argument is log Q, the second is P: this computes D(P || Q).
kl = F.kl_div(q.log(), p, reduction="sum")  #@sum`,
    },
  ],
  simplifications: [
    'Four outcomes, edited by hand. The values are in nats; divide by ln 2 for bits.',
    'The gradient for q treats each entry as free. A model changes q through logits, where the gradient is q − p.',
  ],
});
