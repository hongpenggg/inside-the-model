import { useMemo } from 'react';
import { ParameterSlider, PlaybackControls, SeedControl, Select } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { ChartData, Dot, Line, Plot } from '@/components/plot/Plot';
import { Readout, Readouts } from '@/components/ui/misc';
import { gradientFlowEquations } from '@/content/equations/optimization';
import { ACTIVATIONS, gradientFlow, type Activation } from '@/engine/optimizers';
import { choice, defineConfig, num, seed } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { DASHES, MARKS, SeriesLegend, SeriesPath } from './parts';

interface Config {
  depth: number;
  activation: Activation;
  scale: number;
  seed: number;
}
const config = defineConfig<Config>({
  depth: num(20, { min: 2, max: 50, integer: true }),
  activation: choice(ACTIVATIONS, 'sigmoid'),
  scale: num(1, { min: 0.2, max: 4 }),
  seed: seed(1),
});

const NAMES: Record<Activation, string> = {
  linear: 'No activation',
  tanh: 'tanh',
  sigmoid: 'Sigmoid',
  relu: 'ReLU',
};
const COLORS = ['var(--text)', 'var(--hidden)', 'var(--grad)', 'var(--param)'];
const styleOf = (a: Activation) => {
  const i = ACTIVATIONS.indexOf(a);
  return { color: COLORS[i]!, dash: DASHES[i], mark: MARKS[i]! };
};
const log10 = (x: number) => Math.log10(Math.max(1e-300, x));

function verdict(overall: number): string {
  if (overall < 1e-3)
    return 'The gradient has all but vanished: the first layers would learn extremely slowly.';
  if (overall > 1e3)
    return 'The gradient has exploded: the first layers would receive enormous updates.';
  return 'The gradient keeps a usable size from the output back to the input.';
}

function Flow({ config: c, set }: LabProps<Config>) {
  const all = useMemo(
    () =>
      ACTIVATIONS.map((a) => ({
        activation: a,
        flow: gradientFlow({ depth: c.depth, activation: a, scale: c.scale, seed: c.seed }),
      })),
    [c.depth, c.scale, c.seed],
  );
  const flow = all.find((a) => a.activation === c.activation)!.flow;
  // Step 1 is the layer nearest the output, because that is where the backward pass starts.
  const playback = usePlayback(c.depth, { stepMs: 300, initial: c.depth - 1 });
  const [activeOp] = useActiveOp();
  const layer = flow.layers[c.depth - 1 - playback.index]!;
  const change = (patch: Partial<Config>) => {
    playback.seek(Number.MAX_SAFE_INTEGER);
    set(patch);
  };

  usePublish(
    useMemo(
      () => ({
        symbols: {
          below: `length ${fmt(layer.gradNorm, 4)}`,
          above: `length ${fmt(layer.gradNorm / (layer.factor || 1), 4)}`,
          slope: `mean ${fmt(layer.meanSlope, 3)}`,
          W: `scale ${fmt(c.scale, 2)}`,
        },
        tensors: [
          {
            id: 'norms',
            name: 'gradient length by layer',
            shape: [flow.layers.length],
            axes: ['layer'],
            data: flow.layers.map((l) => l.gradNorm),
            role: 'grad' as const,
            operationId: 'backward',
          },
          {
            id: 'slopes',
            name: 'mean activation slope by layer',
            shape: [flow.layers.length],
            axes: ['layer'],
            data: flow.layers.map((l) => l.meanSlope),
            role: 'hidden' as const,
            operationId: 'slope',
          },
        ],
      }),
      [flow, layer, c.scale],
    ),
  );

  const values = all.flatMap((a) => a.flow.layers.map((l) => log10(l.gradNorm)));
  const lo = Math.max(-40, Math.min(-1, ...values));
  const hi = Math.min(40, Math.max(1, ...values));
  const points = (a: (typeof all)[number]) => [
    ...a.flow.layers.map((l) => [l.layer, log10(l.gradNorm)] as const),
    [c.depth + 1, 0] as const,
  ];

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Activation"
            value={c.activation}
            options={ACTIVATIONS.map((a) => ({ value: a, label: NAMES[a] }))}
            onChange={(activation) => change({ activation })}
          />
          <ParameterSlider
            label="Depth, in layers"
            value={c.depth}
            min={2}
            max={50}
            step={1}
            digits={0}
            onChange={(v) => change({ depth: Math.round(v) })}
          />
          <ParameterSlider
            label="Weight scale"
            value={c.scale}
            min={0.2}
            max={4}
            step={0.05}
            onChange={(v) => change({ scale: Number(v.toFixed(2)) })}
          />
          <SeedControl value={c.seed} onChange={(s) => change({ seed: s })} />
        </>
      }
      footer={
        <ChartData
          caption={`Backward pass through ${c.depth} layers with ${NAMES[c.activation]}`}
          columns={[
            'Layer',
            'Gradient length',
            'Factor at this layer',
            'Mean slope',
            'Activation size',
          ]}
          rows={flow.layers.map((l) => [
            String(l.layer),
            l.gradNorm,
            l.factor,
            l.meanSlope,
            l.activationRms,
          ])}
          maxRows={60}
        />
      }
    >
      <div>
        <h4 className="text-sm font-semibold">Gradient length at each layer, as a power of ten</h4>
        <Plot
          title={`Power of ten of the gradient length by layer. ${NAMES[c.activation]}: ${fmt(flow.overall, 3)} at layer 1.`}
          x={[1, c.depth + 1]}
          y={[lo * 1.05, hi * 1.05]}
          height={340}
          xLabel="layer (input side on the left)"
        >
          <Line
            points={[
              [1, 0],
              [c.depth + 1, 0],
            ]}
            color="var(--line-strong)"
            width={1}
          />
          {all.map((a) => (
            <SeriesPath
              key={a.activation}
              {...styleOf(a.activation)}
              width={a.activation === c.activation ? (activeOp === 'backward' ? 6 : 3.5) : 1.5}
              points={points(a)}
            />
          ))}
          <Dot
            at={[layer.layer, log10(layer.gradNorm)]}
            color={styleOf(c.activation).color}
            r={9}
          />
        </Plot>
      </div>
      <SeriesLegend
        items={ACTIVATIONS.map((a) => ({
          label: a === c.activation ? `${NAMES[a]} (selected)` : NAMES[a],
          ...styleOf(a),
        }))}
      />
      <PlaybackControls
        playback={playback}
        unit="Layer back"
        describe={() =>
          `At layer ${layer.layer} the gradient has length ${fmt(layer.gradNorm, 4)}, ${fmt(layer.factor, 3)} times what arrived from above.`
        }
      />
      <p
        className={cx(
          'rounded-md px-3 py-2 font-mono text-sm',
          activeOp === 'slope' && 'bg-raised',
        )}
      >
        length {fmt(layer.gradNorm / (layer.factor || 1), 4)} × {fmt(layer.factor, 3)} ={' '}
        <span className="text-grad">{fmt(layer.gradNorm, 4)}</span>
      </p>
      <Readouts>
        <Readout label="Gradient at the output" value="1" role="grad" />
        <Readout label="Gradient at the input" value={fmt(flow.overall, 3)} role="grad" />
        <Readout label="Mean slope at this layer" value={fmt(layer.meanSlope, 3)} role="hidden" />
      </Readouts>
      <p className="max-w-[68ch]" aria-live="polite">
        {verdict(flow.overall)}
      </p>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'gradient-flow',
  title: 'Vanishing and exploding gradients',
  summary:
    'Push a gradient back through a deep chain of layers and measure its size at each depth.',
  config,
  Component: Flow,
  presets: [
    { id: 'vanish', label: 'Sigmoid vanishes', config: { activation: 'sigmoid' } },
    { id: 'explode', label: 'Large weights explode', config: { activation: 'linear', scale: 2 } },
    { id: 'tanh', label: 'tanh at scale 1', config: { activation: 'tanh' } },
    { id: 'relu', label: 'ReLU at scale √2', config: { activation: 'relu', scale: 1.41 } },
  ],
  equations: gradientFlowEquations,
  code: [
    {
      language: 'steps',
      code: `
Draw random weights with the chosen scale  #@weights
Run forwards, remembering each layer's input to the activation
Start a gradient of length 1 at the output
At each layer, multiply by the activation slope  #@slope
Then multiply by the transposed weights and record the length  #@backward`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(1)
depth, width, scale = 20, 16, 1.0
sigmoid = lambda z: 1 / (1 + np.exp(-z))

h = rng.standard_normal(width)
cache = []
for layer in range(depth):
    W = rng.standard_normal((width, width)) * scale / np.sqrt(width)  #@weights
    z = W @ h
    h = sigmoid(z)
    cache.append((W, z))

g = rng.standard_normal(width)
g /= np.linalg.norm(g)
for W, z in reversed(cache):
    slope = sigmoid(z) * (1 - sigmoid(z))  #@slope
    g = W.T @ (slope * g)  #@backward
    print(np.linalg.norm(g))`,
      note: 'NumPy draws different random weights from the lab.',
    },
    {
      language: 'pytorch',
      code: `
import torch

depth, width = 20, 16
h = torch.randn(width, requires_grad=True)
x = h
for _ in range(depth):
    W = torch.randn(width, width) / width**0.5  #@weights
    x = torch.sigmoid(W @ x)
g = torch.randn(width)
x.backward(g / g.norm())  #@backward
print(h.grad.norm())`,
    },
  ],
  simplifications: [
    'Every layer has 16 units, no biases, and independent random weights. Nothing is trained.',
    'Residual connections and normalization layers, which keep gradients usable in deep networks, are left out.',
    'One random input and one output direction; other seeds give other values of a similar size.',
  ],
});
