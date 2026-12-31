import { useMemo, useState } from 'react';
import { ParameterSlider, PlaybackControls, Segmented, Select } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Button } from '@/components/ui/Button';
import { Readout, Readouts } from '@/components/ui/misc';
import { backpropEquations } from '@/content/equations/neural-networks';
import { getActivation } from '@/engine/activations';
import {
  backward,
  gradientStep,
  graphActivations,
  graphKinds,
  lossGraph,
  topologicalOrder,
  type BackwardStep,
  type GraphActivation,
  type GraphKind,
  type Value,
} from '@/engine/autodiff';
import { numericalGradient } from '@/engine/calculus';
import { choice, defineConfig, num } from '@/lib/config';
import { fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { defineLab, type LabProps } from '../types';
import { ComputationGraph, type GraphNodeView } from './ComputationGraph';
import { bracket } from './shared';

const WEIGHT = 50;
interface Config {
  graph: GraphKind;
  activation: GraphActivation;
  w: number;
  x: number;
  b: number;
  y: number;
  eta: number;
}
const config = defineConfig<Config>({
  graph: choice(graphKinds, 'neuron'),
  activation: choice(graphActivations, 'tanh'),
  w: num(0.5, { min: -WEIGHT, max: WEIGHT }),
  x: num(2, { min: -3, max: 3 }),
  b: num(-0.5, { min: -WEIGHT, max: WEIGHT }),
  y: num(1, { min: -3, max: 3 }),
  eta: num(0.5, { min: 0.001, max: 5 }),
});

const CAPTION: Record<string, string> = {
  w: 'w',
  x: 'x',
  b: 'b',
  y: 'target y',
  u: 'w × x',
  h: 'h = w × x',
  z: 'z = sum',
  e: 'a − y',
  s: 'square',
  L: 'loss L',
};

type Step =
  | { phase: 'start' }
  | { phase: 'forward'; id: string }
  | { phase: 'seed' }
  | { phase: 'backward'; step: BackwardStep };

function Backpropagation({ config: c, set }: LabProps<Config>) {
  const { graph, activation, w, x, b, y, eta } = c;
  const r = useMemo(() => {
    const params = { w, x, b, y, activation };
    const { loss, nodes } = lossGraph(graph, params);
    const steps = backward(loss);
    const ids = new Map<Value, string>(Object.entries(nodes).map(([id, v]) => [v, id]));
    const computed = topologicalOrder(loss).filter((v) => v.parents.length > 0);
    const numeric = numericalGradient(
      ([nw = 0, nb = 0]) => lossGraph(graph, { ...params, w: nw, b: nb }).loss.data,
      [w, b],
    );
    const trace: Step[] = [
      { phase: 'start' },
      ...computed.map((v): Step => ({ phase: 'forward', id: ids.get(v)! })),
      { phase: 'seed' },
      ...steps.map((step): Step => ({ phase: 'backward', step })),
    ];
    return { loss, nodes, ids, trace, numeric, update: gradientStep(graph, params, eta) };
  }, [graph, activation, w, x, b, y, eta]);

  const playback = usePlayback(r.trace.length, { stepMs: 1500 });
  const current = r.trace[playback.index] ?? r.trace[0]!;
  const [applied, setApplied] = useState<{ before: number; after: number } | null>(null);
  const [activeOp] = useActiveOp();
  const phiName = getActivation(activation).label;
  const name = (v: Value) => {
    const id = r.ids.get(v)!;
    return id === 'a' ? 'a' : id === 'e' ? 'a − y' : id === 's' ? '(a − y)²' : v.label;
  };

  // What is visible so far.
  const done = r.trace.slice(0, playback.index + 1);
  const computed = new Set(done.flatMap((s) => (s.phase === 'forward' ? [s.id] : [])));
  const grads = new Map<string, number>();
  for (const s of done) {
    if (s.phase === 'seed') grads.set('L', 1);
    if (s.phase === 'backward') grads.set(r.ids.get(s.step.parent)!, s.step.accumulated);
  }
  const activeIds =
    current.phase === 'forward'
      ? [current.id]
      : current.phase === 'seed'
        ? ['L']
        : current.phase === 'backward'
          ? [r.ids.get(current.step.parent)!]
          : [];
  const views: GraphNodeView[] = Object.entries(r.nodes).map(([id, v]) => ({
    id,
    caption:
      id === 'a'
        ? `${phiName.toLowerCase()}(z)`
        : id === 'u' && graph === 'shared'
          ? 'w × h'
          : CAPTION[id]!,
    value: v.parents.length === 0 || computed.has(id) ? v.data : null,
    grad: grads.get(id) ?? null,
    role:
      id === 'w' || id === 'b'
        ? 'param'
        : id === 'x' || id === 'y'
          ? 'input'
          : id === 'L'
            ? 'loss'
            : 'hidden',
    parents: v.parents.map((p) => r.ids.get(p)!),
    active: activeIds.includes(id) || (activeOp === 'loss' && id === 'L'),
  }));
  const activeEdge: [string, string] | null =
    current.phase === 'backward'
      ? [r.ids.get(current.step.parent)!, r.ids.get(current.step.node)!]
      : null;

  const gradW = r.nodes.w!.grad;
  const gradB = r.nodes.b!.grad;
  const usesOfW = r.trace.filter((s) => s.phase === 'backward' && s.step.parent === r.nodes.w);
  const seenOfW = done.filter((s) => s.phase === 'backward' && s.step.parent === r.nodes.w);

  usePublish(
    useMemo(
      () => ({
        symbols: {
          x: fmt(x),
          old: fmt(w),
          new: fmt(r.update.w, 4),
          eta: fmt(eta),
          g: fmt(r.nodes.w!.grad, 4),
          dw: fmt(r.nodes.w!.grad, 4),
          db: fmt(r.nodes.b!.grad, 4),
          dLa: fmt(r.nodes.e!.data, 4),
          local: fmt(getActivation(activation).derivative(r.nodes.z!.data), 4),
          total: fmt(r.nodes.w!.grad, 4),
        },
        tensors: Object.entries(r.nodes).flatMap(([id, v]) => [
          {
            id,
            name: CAPTION[id] ?? id,
            shape: [],
            axes: [],
            data: [v.data],
            role: id === 'w' || id === 'b' ? ('param' as const) : ('hidden' as const),
            operationId: id === 'L' ? 'loss' : 'forward',
          },
          {
            id: `grad-${id}`,
            name: `gradient of ${CAPTION[id] ?? id}`,
            shape: [],
            axes: [],
            data: [v.grad],
            role: 'grad' as const,
            operationId: 'backward',
          },
        ]),
      }),
      [r, x, w, eta, activation],
    ),
  );

  const apply = () => {
    const { w: nw, b: nb, lossBefore, lossAfter } = r.update;
    setApplied({ before: lossBefore, after: lossAfter });
    playback.reset();
    set({ w: nw, b: nb });
  };
  const fits = Math.abs(r.update.w) <= WEIGHT && Math.abs(r.update.b) <= WEIGHT;

  const explain = () => {
    if (current.phase === 'start')
      return 'Only the inputs, the parameters and the target are known. Step forward to compute the rest.';
    if (current.phase === 'forward') {
      const v = r.nodes[current.id]!;
      return `Forward: ${name(v)} = ${fmt(v.data, 4)}, computed from ${v.parents.map((p) => `${name(p)} = ${fmt(p.data, 3)}`).join(' and ')}.`;
    }
    if (current.phase === 'seed')
      return 'Backward starts at the loss: ∂L/∂L = 1, because L changes exactly as much as itself.';
    const s = current.step;
    return `Backward: pass the gradient of ${name(s.node)} on to ${name(s.parent)}.`;
  };

  return (
    <div className="space-y-6">
      <ComputationGraph
        kind={graph}
        nodes={views}
        activeEdge={activeEdge}
        title={`Computation graph of ${graph === 'neuron' ? 'one neuron' : 'a neuron that uses w twice'} and its loss`}
      />
      <div className="space-y-3">
        <PlaybackControls playback={playback} describe={explain} />
        <div className="flex flex-wrap items-center gap-2">
          <Button onClick={() => playback.seek(r.trace.findIndex((s) => s.phase === 'seed'))}>
            Jump to backward
          </Button>
          <Button onClick={() => playback.seek(r.trace.length - 1)}>Show everything</Button>
        </div>
        {current.phase === 'backward' && (
          <dl className="flex flex-wrap items-baseline gap-x-6 gap-y-2 rounded-md bg-raised px-3 py-2 font-mono text-sm">
            {[
              ['upstream', current.step.upstream],
              ['× local', current.step.local],
              ['= contribution', current.step.contribution],
              [`∂L/∂(${name(current.step.parent)}) so far`, current.step.accumulated],
            ].map(([label, v]) => (
              <div key={label as string}>
                <dt className="font-sans text-muted">{label}</dt>
                <dd className="text-grad">{fmt(v as number, 4)}</dd>
              </div>
            ))}
          </dl>
        )}
        {graph === 'shared' && seenOfW.length === usesOfW.length && (
          <p className="text-sm">
            w is used twice, so its gradient is the sum of two contributions:{' '}
            <span className="font-mono">
              {usesOfW
                .map((s) => bracket(s.phase === 'backward' ? s.step.contribution : 0))
                .join(' + ')}{' '}
              = {fmt(gradW, 4)}
            </span>
            .
          </p>
        )}
      </div>

      <div className="grid gap-x-8 gap-y-6 border-t border-line pt-5 @2xl:grid-cols-[minmax(0,1fr)_15rem]">
        <div className="min-w-0 space-y-4">
          <Readouts>
            <Readout label="Loss L" value={fmt(r.loss.data, 4)} role="loss" />
            <Readout label="Output a" value={fmt(r.nodes.a!.data, 4)} role="hidden" />
          </Readouts>
          <table className="w-full max-w-md text-sm">
            <caption className="pb-1 text-left text-muted">
              Backpropagation checked against central differences
            </caption>
            <thead>
              <tr>
                <th scope="col" className="py-1 text-left font-semibold">
                  Gradient
                </th>
                <th scope="col" className="py-1 text-right font-semibold">
                  Backprop
                </th>
                <th scope="col" className="py-1 text-right font-semibold">
                  Numerical
                </th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {(
                [
                  ['∂L/∂w', gradW, r.numeric[0]],
                  ['∂L/∂b', gradB, r.numeric[1]],
                ] as const
              ).map(([label, exact, numeric]) => (
                <tr key={label} className="border-t border-line">
                  <th scope="row" className="py-1 text-left font-sans font-normal">
                    {label}
                  </th>
                  <td className="py-1 text-right text-grad">{fmt(exact, 6)}</td>
                  <td className="py-1 text-right">{fmt(numeric ?? NaN, 6)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <section aria-label="Gradient step" className="space-y-2">
            <p className="text-sm">
              A step of size {fmt(eta, 3)} would set w to {fmt(r.update.w, 3)} and b to{' '}
              {fmt(r.update.b, 3)}. The loss would go from{' '}
              <span className="font-mono text-loss">{fmt(r.update.lossBefore, 4)}</span> to{' '}
              <span className="font-mono text-loss">{fmt(r.update.lossAfter, 4)}</span>
              {r.update.lossAfter > r.update.lossBefore
                ? ', higher than before: the step is too long.'
                : '.'}
            </p>
            <Button variant="primary" onClick={apply} disabled={!fits}>
              Apply one gradient step
            </Button>
            {!fits && (
              <p className="text-sm">
                The step would move a weight past ±{WEIGHT}. Use a smaller learning rate.
              </p>
            )}
            <p className="text-sm" aria-live="polite">
              {applied &&
                `Last step applied: loss ${fmt(applied.before, 4)} before, ${fmt(applied.after, 4)} after.`}
            </p>
            {gradW === 0 && gradB === 0 && (
              <p className="text-sm">
                {activation === 'relu' && r.nodes.z!.data <= 0
                  ? 'Both gradients are 0 because z is not above 0, where ReLU has slope 0. No step will move this neuron.'
                  : 'Both gradients are 0, so a step changes nothing.'}
              </p>
            )}
          </section>
        </div>
        <div className="min-w-0 space-y-4">
          <Segmented
            label="Graph"
            value={graph}
            options={[
              { value: 'neuron' as const, label: 'One neuron' },
              { value: 'shared' as const, label: 'w used twice' },
            ]}
            onChange={(v) => set({ graph: v })}
          />
          <Select
            label="Activation"
            value={activation}
            options={graphActivations.map((v) => ({ value: v, label: getActivation(v).label }))}
            onChange={(v) => set({ activation: v })}
          />
          {(
            [
              ['w', w, 'param', 'Weight w'],
              ['b', b, 'param', 'Bias b'],
              ['x', x, 'input', 'Input x'],
              ['y', y, 'input', 'Target y'],
            ] as const
          ).map(([key, v, role, label]) => (
            <ParameterSlider
              key={key}
              label={label}
              role={role}
              value={v}
              min={-3}
              max={3}
              step={0.05}
              onChange={(n) => {
                setApplied(null);
                set({ [key]: Number(n.toFixed(4)) });
              }}
            />
          ))}
          <ParameterSlider
            label="Learning rate"
            value={eta}
            min={0.001}
            max={5}
            log
            digits={3}
            onChange={(v) => set({ eta: v })}
          />
        </div>
      </div>
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'backpropagation',
  title: 'Backpropagation',
  summary: 'Walk a computation graph forward to a loss and backward to the gradients.',
  config,
  Component: Backpropagation,
  presets: [
    { id: 'neuron', label: 'One neuron', config: config.defaults },
    { id: 'shared', label: 'Weight used twice', config: { graph: 'shared' } },
    { id: 'saturated', label: 'Saturated sigmoid', config: { activation: 'sigmoid', w: 3, y: 0 } },
    { id: 'dead', label: 'Dead ReLU', config: { activation: 'relu', w: -1, x: 2 } },
    { id: 'overshoot', label: 'Step too long', config: { activation: 'relu', w: 1, eta: 2 } },
  ],
  equations: backpropEquations,
  code: [
    {
      language: 'steps',
      code: `
Compute every value from the inputs towards the loss, remembering each one  #@forward
The last value is the loss  #@loss
Set the gradient of the loss to 1
Visit operations in reverse order  #@backward
Add upstream gradient times local derivative to each input of the operation  #@backward
Subtract learning rate times gradient from each parameter  #@update`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

w, x, b, y, eta = 0.5, 2.0, -0.5, 1.0, 0.5

z = w * x + b  #@forward
a = np.tanh(z)  #@forward
L = 0.5 * (a - y) ** 2  #@loss

dL_da = a - y  #@backward
dL_dz = dL_da * (1 - a**2)  #@backward
dL_dw = dL_dz * x  #@backward
dL_db = dL_dz * 1.0  #@backward

w, b = w - eta * dL_dw, b - eta * dL_db  #@update`,
    },
    {
      language: 'pytorch',
      code: `
import torch

w = torch.tensor(0.5, requires_grad=True)
b = torch.tensor(-0.5, requires_grad=True)
x, y = torch.tensor(2.0), torch.tensor(1.0)

a = torch.tanh(w * x + b)  #@forward
L = 0.5 * (a - y) ** 2  #@loss
L.backward()  # fills w.grad and b.grad  #@backward
with torch.no_grad():
    w -= 0.5 * w.grad  #@update
    b -= 0.5 * b.grad  #@update`,
    },
  ],
  simplifications: [
    'Every value is a single number. Real frameworks run the same rules on whole tensors.',
    'One example and one neuron. A training step usually averages the gradient over a batch.',
    'Frameworks do not record separate steps for squaring and halving in this way; they combine many operations.',
  ],
});
