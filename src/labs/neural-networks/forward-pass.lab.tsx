import { useMemo, useState } from 'react';
import {
  ParameterSlider,
  PlaybackControls,
  Segmented,
  Select,
  SeedControl,
} from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { NetworkDiagram, type NodeRef } from '@/components/plot/NetworkDiagram';
import { Readout, Readouts } from '@/components/ui/misc';
import { forwardPassEquations } from '@/content/equations/neural-networks';
import { getActivation } from '@/engine/activations';
import { countParameters, denseForward, forward, initMlp } from '@/engine/neural-network';
import { choice, defineConfig, seed, vec } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { bracket } from './shared';

const DEPTHS = ['1', '2', '3'] as const;
const WIDTHS = ['2', '3', '4', '5'] as const;
const HIDDEN = ['tanh', 'relu', 'leaky-relu', 'sigmoid', 'gelu', 'silu'] as const;
const OUTPUT = ['identity', 'sigmoid'] as const;
const OUTPUTS = ['1', '2'] as const;

interface Config {
  depth: (typeof DEPTHS)[number];
  width: (typeof WIDTHS)[number];
  activation: (typeof HIDDEN)[number];
  output: (typeof OUTPUT)[number];
  outputs: (typeof OUTPUTS)[number];
  seed: number;
  x: number[];
}
const config = defineConfig<Config>({
  depth: choice(DEPTHS, '2'),
  width: choice(WIDTHS, '3'),
  activation: choice(HIDDEN, 'tanh'),
  output: choice(OUTPUT, 'identity'),
  outputs: choice(OUTPUTS, '1'),
  seed: seed(7),
  x: vec([1, -0.5], { min: -3, max: 3 }),
});

const options = <T extends string>(xs: readonly T[]) =>
  xs.map((v) => ({
    value: v,
    label: getActivation(v as Parameters<typeof getActivation>[0]).label,
  }));
const plain = <T extends string>(xs: readonly T[]) => xs.map((v) => ({ value: v, label: v }));

type Phase = 'input' | 'z' | 'a';

function Column({
  title,
  role,
  data,
  label,
  highlight,
}: {
  title: string;
  role: 'input' | 'param' | 'hidden' | 'output';
  data: number[][];
  label: string;
  highlight?: (row: number, col: number) => boolean;
}) {
  const tone = {
    input: 'text-input',
    param: 'text-param',
    hidden: 'text-hidden',
    output: 'text-output',
  };
  return (
    <div className="max-w-full min-w-0">
      <p className={cx('mb-1 text-sm font-semibold', tone[role])}>{title}</p>
      <MatrixGrid label={label} data={data} role={role} highlight={highlight} />
    </div>
  );
}

function ForwardPass({ config: c, set }: LabProps<Config>) {
  const sizes = useMemo(
    () => [2, ...Array<number>(Number(c.depth)).fill(Number(c.width)), Number(c.outputs)],
    [c.depth, c.width, c.outputs],
  );
  const mlp = useMemo(
    () =>
      initMlp({
        sizes,
        activation: c.activation,
        outputActivation: c.output,
        seed: c.seed,
        biasStd: 0.5,
      }),
    [sizes, c.activation, c.output, c.seed],
  );
  const trace = useMemo(() => forward(mlp, [c.x]), [mlp, c.x]);
  const L = mlp.layers.length;
  const playback = usePlayback(1 + 2 * L, { stepMs: 1200 });
  const i = playback.index;
  const phase: Phase = i === 0 ? 'input' : i % 2 === 1 ? 'z' : 'a';
  // Layer 1..L being computed, or 0 before anything has happened.
  const current = Math.ceil(i / 2);
  const [picked, setPicked] = useState<NodeRef | null>(null);
  const [activeOp] = useActiveOp();

  // A picked neuron that no longer exists falls back to following the playback.
  const valid =
    picked && picked.column <= L && picked.node < (sizes[picked.column] ?? 0) ? picked : null;
  const focus: NodeRef = valid ?? { column: Math.max(1, current), node: 0 };
  const layerIndex = focus.column - 1;
  const layer = mlp.layers[layerIndex]!;
  const layerTrace = trace.layers[layerIndex]!;
  const activation = layerTrace.activation;
  const neuron = denseForward(layer, layerTrace.input[0]!, { activation }).neurons[focus.node]!;
  const zReady = i >= 2 * focus.column - 1;
  const aReady = i >= 2 * focus.column;

  const layerName = (l: number) => (l === 0 ? 'input' : l === L ? 'output' : `hidden ${l}`);
  const unit = (l: number, k: number) => `${l === 0 ? 'x' : l === L ? 'y' : `h${l}.`}${k + 1}`;

  const columns = sizes.map((n, l) => ({
    title: layerName(l),
    nodes: Array.from({ length: n }, (_, k) => {
      const role =
        l === 0 ? ('input' as const) : l === L ? ('output' as const) : ('hidden' as const);
      const t = trace.layers[l - 1];
      const value =
        l === 0 ? c.x[k] : i >= 2 * l ? t?.a[0]?.[k] : i === 2 * l - 1 ? t?.z[0]?.[k] : undefined;
      return { name: unit(l, k), value, role };
    }),
  }));

  usePublish(
    useMemo(() => {
      const tensors: NamedTensor[] = [
        { id: 'x', name: 'x', shape: [c.x.length], axes: ['input'], data: c.x, role: 'input' },
      ];
      mlp.layers.forEach((l, k) => {
        const t = trace.layers[k]!;
        tensors.push(
          {
            id: `W${k + 1}`,
            name: `W${k + 1}`,
            shape: [l.weights.length, l.weights[0]!.length],
            axes: ['neuron', 'input'],
            data: l.weights.flat(),
            role: 'param',
            operationId: 'affine',
          },
          {
            id: `b${k + 1}`,
            name: `b${k + 1}`,
            shape: [l.bias.length],
            axes: ['neuron'],
            data: l.bias,
            role: 'param',
            operationId: 'affine',
          },
          {
            id: `z${k + 1}`,
            name: `z${k + 1}`,
            shape: [t.z[0]!.length],
            axes: ['neuron'],
            data: t.z[0]!,
            role: 'hidden',
            operationId: 'affine',
          },
          {
            id: `a${k + 1}`,
            name: `a${k + 1}`,
            shape: [t.a[0]!.length],
            axes: ['neuron'],
            data: t.a[0]!,
            role: k === mlp.layers.length - 1 ? 'output' : 'hidden',
            operationId: 'activate',
          },
        );
      });
      return {
        symbols: {
          prev: fmtVec(trace.layers[layerIndex]!.input[0]!),
          z: fmtVec(trace.layers[layerIndex]!.z[0]!),
          a: fmtVec(trace.layers[layerIndex]!.a[0]!),
          w: `${mlp.layers[layerIndex]!.weights.length}×${mlp.layers[layerIndex]!.weights[0]!.length}`,
          b: fmtVec(mlp.layers[layerIndex]!.bias),
          phi: getActivation(trace.layers[layerIndex]!.activation).label,
        },
        tensors,
      };
    }, [c.x, mlp, trace, layerIndex]),
  );

  const phi = getActivation(activation);
  const describe = () => {
    if (i === 0)
      return `The input ${fmtVec(c.x)} enters the network. Nothing else is computed yet.`;
    const name = layerName(current);
    return phase === 'z'
      ? `Layer ${current} (${name}): multiply by W, add b. This gives z.`
      : `Layer ${current} (${name}): ${trace.layers[current - 1]!.activation === 'identity' ? 'no activation, so a equals z' : `apply ${getActivation(trace.layers[current - 1]!.activation).label} to z. This gives a`}${current === L ? ', the output of the network' : ''}.`;
  };
  const op = activeOp ?? (phase === 'a' ? 'activate' : 'affine');

  return (
    <LabLayout
      controls={
        <>
          {[0, 1].map((k) => (
            <ParameterSlider
              key={k}
              label={`Input x${k + 1}`}
              role="input"
              value={c.x[k] ?? 0}
              min={-3}
              max={3}
              step={0.1}
              onChange={(v) =>
                set({ x: c.x.map((old, j) => (j === k ? Number(v.toFixed(4)) : old)) })
              }
            />
          ))}
          <Segmented
            label="Hidden layers"
            value={c.depth}
            options={plain(DEPTHS)}
            onChange={(depth) => set({ depth })}
          />
          <Segmented
            label="Neurons per hidden layer"
            value={c.width}
            options={plain(WIDTHS)}
            onChange={(width) => set({ width })}
          />
          <Segmented
            label="Outputs"
            value={c.outputs}
            options={plain(OUTPUTS)}
            onChange={(outputs) => set({ outputs })}
          />
          <Select
            label="Hidden activation"
            value={c.activation}
            options={options(HIDDEN)}
            onChange={(activation) => set({ activation })}
          />
          <Select
            label="Output activation"
            value={c.output}
            options={options(OUTPUT)}
            onChange={(output) => set({ output })}
          />
          <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
        </>
      }
      footer={
        <>
          <h4 className="text-base font-semibold">
            Neuron {unit(focus.column, focus.node)} in layer {focus.column}
          </h4>
          <p className="font-mono text-sm break-words">
            z = {neuron.terms.map((t) => `${bracket(t.weight)}×${bracket(t.input)}`).join(' + ')} +{' '}
            {bracket(neuron.bias)} ={' '}
            <span className="text-hidden">{zReady ? fmt(neuron.z, 3) : '?'}</span>
          </p>
          <p className="font-mono text-sm break-words">
            {activation === 'identity' ? 'a = z' : `a = ${phi.label}(z)`} ={' '}
            <span className="text-output">{aReady ? fmt(neuron.a, 3) : '?'}</span>
          </p>
          {!zReady && <p className="text-sm text-muted">Step forward to compute this neuron.</p>}
          <p className="text-sm font-semibold">
            Layer {focus.column} as arrays: z = W a + b, then a = φ(z)
          </p>
          <div className="flex flex-wrap items-start gap-x-4 gap-y-4">
            <Column
              title={focus.column === 1 ? 'input x' : `a from layer ${focus.column - 1}`}
              label="Layer input"
              role="input"
              data={layerTrace.input[0]!.map((v) => [v])}
              highlight={() => op === 'affine'}
            />
            <Column
              title={`W, ${layer.weights.length}×${layer.weights[0]!.length}`}
              label="Layer weights"
              role="param"
              data={layer.weights}
              highlight={(row) => op === 'affine' && row === focus.node}
            />
            <Column
              title="b"
              label="Layer bias"
              role="param"
              data={layer.bias.map((v) => [v])}
              highlight={(row) => op === 'affine' && row === focus.node}
            />
            {zReady && (
              <Column
                title="z"
                label="Layer pre-activation"
                role="hidden"
                data={layerTrace.z[0]!.map((v) => [v])}
                highlight={(row) => row === focus.node}
              />
            )}
            {aReady && (
              <Column
                title="a"
                label="Layer activation"
                role="output"
                data={layerTrace.a[0]!.map((v) => [v])}
                highlight={(row) => op === 'activate' && row === focus.node}
              />
            )}
          </div>
          <Readouts>
            <Readout
              label="Network output"
              value={i === 2 * L ? fmtVec(trace.output[0]!, 3) : '?'}
              role="output"
            />
            <Readout label="Parameters" value={String(countParameters(mlp))} role="param" />
          </Readouts>
        </>
      }
    >
      <NetworkDiagram
        title={`Network with layer sizes ${sizes.join(', ')}`}
        columns={columns}
        weights={mlp.layers.map((l) => l.weights)}
        selected={focus}
        onSelect={setPicked}
        highlightEdge={(column) => op === 'affine' && i > 0 && column === current - 1}
        highlightNode={(column) => op === 'activate' && i > 0 && column === current}
      />
      <PlaybackControls playback={playback} describe={describe} />
      <p className="text-sm text-muted">
        Select any neuron to see its calculation.{' '}
        {valid && (
          <button
            type="button"
            className="underline underline-offset-4"
            onClick={() => setPicked(null)}
          >
            Follow the current layer again
          </button>
        )}
      </p>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'forward-pass',
  title: 'Forward pass',
  summary: 'Step an input through a small network, one layer at a time.',
  config,
  Component: ForwardPass,
  presets: [
    { id: 'default', label: 'Two hidden layers', config: config.defaults },
    { id: 'relu', label: 'ReLU network', config: { activation: 'relu', width: '4', seed: 3 } },
    {
      id: 'classifier',
      label: 'Probability output',
      config: { depth: '1', width: '3', output: 'sigmoid' },
    },
    { id: 'deep', label: 'Deeper and wider', config: { depth: '3', width: '5', outputs: '2' } },
  ],
  equations: forwardPassEquations,
  code: [
    {
      language: 'steps',
      code: `
Set the activation of layer 0 to the input
For each layer, multiply by its weights and add its bias  #@affine
Apply that layer's activation function  #@activate
The last activation is the output`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
sizes = [2, 3, 3, 1]
W = [rng.normal(0, np.sqrt(2 / (i + o)), (o, i)) for i, o in zip(sizes, sizes[1:])]
b = [np.zeros(o) for o in sizes[1:]]

a = np.array([1.0, -0.5])
for layer, (Wl, bl) in enumerate(zip(W, b)):
    z = Wl @ a + bl  #@affine
    a = z if layer == len(W) - 1 else np.tanh(z)  #@activate
print(a)`,
      note: 'This draws its own random weights, so its numbers differ from the lab.',
    },
    {
      language: 'pytorch',
      code: `
import torch
from torch import nn

net = nn.Sequential(
    nn.Linear(2, 3), nn.Tanh(),  #@affine
    nn.Linear(3, 3), nn.Tanh(),  #@activate
    nn.Linear(3, 1),
)
y = net(torch.tensor([1.0, -0.5]))`,
    },
  ],
  simplifications: [
    'The weights are random and untrained, so the output means nothing beyond showing the calculation.',
    'Weights use Xavier or He initialisation and biases are drawn with standard deviation 0.5 so they are visible.',
    'One example at a time. Real training runs a batch of examples through together.',
  ],
});
