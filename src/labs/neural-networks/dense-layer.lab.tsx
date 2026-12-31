import { useMemo, useState } from 'react';
import { PlaybackControls, Select } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { NetworkDiagram } from '@/components/plot/NetworkDiagram';
import { Readout, Readouts } from '@/components/ui/misc';
import { denseLayerEquations } from '@/content/equations/neural-networks';
import { activationIds, getActivation, type ActivationId } from '@/engine/activations';
import { resizeMatrix } from '@/engine/linear-algebra';
import { denseForward } from '@/engine/neural-network';
import { choice, defineConfig, mat, vec } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { defineLab, type LabProps } from '../types';
import { activationOptions, bracket, names } from './shared';

const LIMIT = 5;
interface Config {
  x: number[];
  weights: number[][];
  bias: number[];
  activation: ActivationId;
}
const DEFAULT: Config = {
  x: [1, 2, -1],
  weights: [
    [0.5, 1, 0.8],
    [1, -1, 0.3],
  ],
  bias: [0.5, -1],
  activation: 'relu',
};
const range = { min: -LIMIT, max: LIMIT };
const config = defineConfig<Config>({
  x: vec(DEFAULT.x, { ...range, minLength: 2, maxLength: 4 }),
  weights: mat(DEFAULT.weights, { ...range, maxRows: 4, maxCols: 4 }),
  bias: vec(DEFAULT.bias, { ...range, minLength: 1, maxLength: 4 }),
  activation: choice(activationIds, DEFAULT.activation),
});

const sizes = (from: number) =>
  Array.from({ length: 5 - from }, (_, i) => ({
    value: String(from + i),
    label: String(from + i),
  }));

function Matrix({
  title,
  role,
  children,
}: {
  title: string;
  role: string;
  children: React.ReactNode;
}) {
  return (
    <div className="max-w-full min-w-0">
      <p className={cx('mb-1 text-sm font-semibold', role)}>{title}</p>
      {children}
    </div>
  );
}

function DenseLayer({ config: c, set }: LabProps<Config>) {
  const { x, weights, bias, activation } = c;
  const r = useMemo(
    () => denseForward({ weights, bias }, x, { activation }),
    [x, weights, bias, activation],
  );
  const phi = getActivation(activation);
  const n = x.length;
  const m = weights.length;
  const [picked, setPicked] = useState(0);
  const j = Math.min(picked, m - 1);
  const neuron = r.neurons[j] ?? r.neurons[0]!;
  // One step per product, one to add the bias, one to activate.
  const playback = usePlayback(n + 2);
  const step = playback.index;
  const [activeOp] = useActiveOp();
  const op = activeOp ?? (step < n ? 'product' : step === n ? 'bias' : 'activate');
  const select = (i: number) => {
    setPicked(i);
    playback.reset();
  };

  usePublish(
    useMemo(() => {
      const column = (
        id: string,
        data: readonly number[],
        role: NamedTensor['role'],
        operationId: string,
      ): NamedTensor => ({
        id,
        name: id,
        shape: [data.length],
        axes: [id === 'x' ? 'input' : 'neuron'],
        data,
        role,
        operationId,
      });
      return {
        symbols: {
          x: fmtVec(x),
          w: `${weights.length}×${x.length}`,
          b: fmtVec(bias),
          z: fmtVec(r.z),
          a: fmtVec(r.a),
          phi: getActivation(activation).label,
        },
        tensors: [
          column('x', x, 'input', 'product'),
          {
            id: 'W',
            name: 'W',
            shape: [weights.length, x.length],
            axes: ['neuron', 'input'],
            data: weights.flat(),
            role: 'param',
            operationId: 'product',
          },
          column('b', bias, 'param', 'bias'),
          column('z', r.z, 'hidden', 'sum'),
          column('a', r.a, 'output', 'activate'),
        ],
      };
    }, [x, weights, bias, activation, r]),
  );

  const resize = (inputs: number, neurons: number) =>
    set({
      x: Array.from({ length: inputs }, (_, i) => x[i] ?? 1),
      weights: resizeMatrix(weights, neurons, inputs),
      bias: Array.from({ length: neurons }, (_, i) => bias[i] ?? 0),
    });

  const columns = [
    {
      title: 'inputs',
      nodes: x.map((v, i) => ({ name: `x${i + 1}`, value: v, role: 'input' as const })),
    },
    {
      title: 'neurons',
      nodes: r.a.map((v, i) => ({ name: `a${i + 1}`, value: v, role: 'output' as const })),
    },
  ];
  const running = neuron.terms[Math.min(step, n - 1)]?.runningSum ?? 0;
  const stepText =
    step < n
      ? `Multiply weight ${step + 1} of neuron ${j + 1} by input ${step + 1}. The running sum is ${fmt(running, 2)}.`
      : step === n
        ? `Add the bias ${fmt(neuron.bias, 2)} to the weighted sum ${fmt(neuron.weightedSum, 2)}, giving z = ${fmt(neuron.z, 2)}.`
        : `Apply ${phi.label} to z = ${fmt(neuron.z, 2)}, giving a = ${fmt(neuron.a, 2)}.`;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 @xl:grid-cols-4">
        <Select
          label="Inputs"
          value={String(n)}
          options={sizes(2)}
          onChange={(v) => resize(Number(v), m)}
        />
        <Select
          label="Neurons"
          value={String(m)}
          options={sizes(1)}
          onChange={(v) => resize(n, Number(v))}
        />
        <Select
          label="Activation"
          value={activation}
          options={activationOptions}
          onChange={(v) => set({ activation: v })}
        />
        <Select
          label="Neuron to inspect"
          value={String(j)}
          options={names('Neuron ', m).map((label, i) => ({ value: String(i), label }))}
          onChange={(v) => select(Number(v))}
        />
      </div>

      <div className="grid gap-x-8 gap-y-6 @3xl:grid-cols-[14rem_minmax(0,1fr)]">
        <NetworkDiagram
          title={`Layer of ${m} neurons with ${n} inputs`}
          columns={columns}
          weights={[weights]}
          selected={{ column: 1, node: j }}
          onSelect={(ref) => select(ref.node)}
          highlightEdge={(_, to, from) =>
            to === j && (op !== 'product' || activeOp !== null || from === step)
          }
          highlightNode={(column, i) => column === 1 && i === j && op === 'activate'}
        />
        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap items-start gap-x-4 gap-y-4">
            <Matrix title={`W, ${m}×${n}`} role="text-param">
              <MatrixGrid
                label="Weights W"
                data={weights}
                role="param"
                highlight={(row, col) =>
                  row === j &&
                  op !== 'activate' &&
                  (op !== 'product' || activeOp !== null || col === step)
                }
                onEdit={(row, col, v) =>
                  set({
                    weights: weights.map((w, a) =>
                      w.map((k, b) => (a === row && b === col ? v : k)),
                    ),
                  })
                }
                {...range}
              />
            </Matrix>
            <Matrix title="Input x" role="text-input">
              <MatrixGrid
                label="Input vector x"
                data={x.map((v) => [v])}
                role="input"
                highlight={(row) => op === 'product' && (activeOp !== null || row === step)}
                onEdit={(row, _, v) => set({ x: x.map((k, i) => (i === row ? v : k)) })}
                {...range}
              />
            </Matrix>
            <Matrix title="Bias b" role="text-param">
              <MatrixGrid
                label="Bias vector b"
                data={bias.map((v) => [v])}
                role="param"
                highlight={(row) => op === 'bias' && row === j}
                onEdit={(row, _, v) => set({ bias: bias.map((k, i) => (i === row ? v : k)) })}
                {...range}
              />
            </Matrix>
            <Matrix title="z = Wx + b" role="text-hidden">
              <MatrixGrid
                label="Pre-activation z"
                data={r.z.map((v) => [v])}
                role="hidden"
                highlight={(row) => row === j && (op === 'sum' || op === 'bias')}
              />
            </Matrix>
            <Matrix title="a = φ(z)" role="text-output">
              <MatrixGrid
                label="Activation a"
                data={r.a.map((v) => [v])}
                role="output"
                highlight={(row) => row === j && op === 'activate'}
              />
            </Matrix>
          </div>
          <p className="text-sm text-muted">
            Every entry of W, x and b can be edited. Values run from −{LIMIT} to {LIMIT}.
          </p>
        </div>
      </div>

      <section
        aria-label={`Neuron ${j + 1} term by term`}
        className="space-y-3 border-t border-line pt-5"
      >
        <h4 className="text-base font-semibold">Neuron {j + 1}, term by term</h4>
        <PlaybackControls playback={playback} describe={() => stepText} />
        <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Scalar products">
          <table className="w-full max-w-md font-mono text-sm tabular-nums">
            <caption className="sr-only">
              Weight times input for each input, with the running sum
            </caption>
            <thead className="font-sans text-muted">
              <tr>
                {['Input', 'weight', 'value', 'product', 'sum so far'].map((h) => (
                  <th key={h} scope="col" className="px-2 py-1 text-right font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {neuron.terms.map((t, i) => (
                <tr
                  key={i}
                  aria-current={i === step ? 'step' : undefined}
                  className={cx('border-t border-line text-right', i === step && 'bg-raised')}
                >
                  <th scope="row" className="px-2 py-1 font-normal">
                    x{i + 1}
                  </th>
                  <td className="px-2 py-1 text-param">{fmt(t.weight, 2)}</td>
                  <td className="px-2 py-1 text-input">{fmt(t.input, 2)}</td>
                  <td className="px-2 py-1">{i <= step ? fmt(t.product, 2) : '?'}</td>
                  <td className="px-2 py-1">{i <= step ? fmt(t.runningSum, 2) : '?'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="font-mono text-sm break-words">
          z = {neuron.terms.map((t) => `${bracket(t.weight)}×${bracket(t.input)}`).join(' + ')} +{' '}
          {bracket(neuron.bias)} = <span className="text-hidden">{fmt(neuron.z, 2)}</span>
        </p>
        <Readouts>
          <Readout label="Weighted sum" value={fmt(neuron.weightedSum, 2)} />
          <Readout label="Pre-activation z" value={fmt(neuron.z, 2)} role="hidden" />
          <Readout label="Activation a" value={fmt(neuron.a, 2)} role="output" />
        </Readouts>
        <p className="max-w-[68ch] text-sm" aria-live="polite">
          {activation === 'relu' && neuron.z <= 0
            ? `Neuron ${j + 1} is silent: z is not above 0, so ReLU outputs 0 and its slope is 0. A small change to a weight would not change the output.`
            : `Neuron ${j + 1} outputs ${fmt(neuron.a, 2)}. ${phi.note}`}
        </p>
      </section>
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'dense-layer',
  title: 'Dense layer',
  summary: 'Edit the weights, biases and inputs of one layer and follow a neuron term by term.',
  config,
  Component: DenseLayer,
  presets: [
    { id: 'layer', label: 'Two neurons', config: DEFAULT },
    {
      id: 'perceptron',
      label: 'Perceptron: AND',
      config: { x: [1, 1], weights: [[1, 1]], bias: [-1.5], activation: 'identity' },
    },
    {
      id: 'silent',
      label: 'Silent ReLU',
      config: { x: [1, 2], weights: [[-1, -0.5]], bias: [-0.5], activation: 'relu' },
    },
    {
      id: 'wide',
      label: 'Four by four',
      config: {
        x: [1, -1, 0.5, 2],
        weights: [
          [1, 0, 0, 0],
          [0, 1, 0, 0],
          [1, 1, -1, -1],
          [0.5, -0.5, 0.5, -0.5],
        ],
        bias: [0, 0, 1, 0],
        activation: 'tanh',
      },
    },
  ],
  equations: denseLayerEquations,
  code: [
    {
      language: 'steps',
      code: `
For each neuron, multiply every input by that neuron's weight  #@product
Add the products  #@sum
Add the bias  #@bias
Apply the activation function  #@activate`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

x = np.array([1.0, 2.0, -1.0])
W = np.array([[0.5, 1.0, 0.8], [1.0, -1.0, 0.3]])  # [neurons, inputs]
b = np.array([0.5, -1.0])

products = W * x              # one row of scalar products per neuron  #@product
weighted = products.sum(axis=1)  #@sum
z = weighted + b  #@bias
a = np.maximum(0, z)  #@activate

assert np.allclose(z, W @ x + b)`,
    },
    {
      language: 'pytorch',
      code: `
import torch

layer = torch.nn.Linear(3, 2)  # holds W with shape [2, 3] and b
x = torch.tensor([1.0, 2.0, -1.0])
z = layer(x)  #@sum
a = torch.relu(z)  #@activate`,
    },
  ],
  simplifications: [
    'At most 4 inputs and 4 neurons. Real layers often have thousands of each.',
    'The weights are whatever you type. Nothing here has been trained.',
  ],
});
