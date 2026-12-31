import { useMemo } from 'react';
import { ParameterSlider, Select } from '@/components/controls';
import { usePublish } from '@/components/inspector/store';
import { ChartData, Dot, DragHandle, Legend, Line, Plot } from '@/components/plot/Plot';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { activationEquations } from '@/content/equations/neural-networks';
import {
  activationIds,
  compoundSlope,
  getActivation,
  type Activation,
  type ActivationId,
} from '@/engine/activations';
import { linspace } from '@/engine/core';
import { choice, defineConfig, num } from '@/lib/config';
import { fmt } from '@/lib/format';
import { extent } from '@/lib/scale';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { activationOptions } from './shared';

const X: [number, number] = [-6, 6];
interface Config {
  fn: ActivationId;
  compare: ActivationId | 'none';
  z: number;
  slope: number;
}
const config = defineConfig<Config>({
  fn: choice(activationIds, 'sigmoid'),
  compare: choice(['none', ...activationIds] as const, 'none'),
  z: num(1, { min: X[0], max: X[1] }),
  slope: num(0.1, { min: 0, max: 0.5 }),
});

const DEPTH = 10;
type Points = [number, number][];

const curve = (f: (x: number) => number, lo: number, hi: number): Points =>
  linspace(lo, hi, 161).map((x) => [x, f(x)]);

/** The kinked functions have a jump in slope at 0, which must not be drawn as a steep line. */
const hasKink = (id: ActivationId) => id === 'relu' || id === 'leaky-relu';

function Curve({ phi, dashed }: { phi: Activation; dashed?: boolean }) {
  return <Line points={curve(phi.f, ...X)} role="output" style={dashed ? 'dashed' : 'solid'} />;
}

function Slope({ phi, dashed }: { phi: Activation; dashed?: boolean }) {
  const style = dashed ? 'dashed' : 'solid';
  if (!hasKink(phi.id))
    return <Line points={curve(phi.derivative, ...X)} role="grad" style={style} />;
  const [left, right] = [phi.derivative(-1), phi.derivative(1)];
  return (
    <>
      <Line
        points={[
          [X[0], left],
          [0, left],
        ]}
        role="grad"
        style={style}
      />
      <Line
        points={[
          [0, right],
          [X[1], right],
        ]}
        role="grad"
        style={style}
      />
      <Dot at={[0, phi.derivative(0)]} role="grad" r={4.5} />
      <Dot at={[0, right]} role="grad" r={4.5} hollow />
    </>
  );
}

function diagnose(phi: Activation, z: number): { title: string; text: string } | null {
  const d = phi.derivative(z);
  if (phi.id === 'relu' && z <= 0)
    return {
      title: 'No gradient here',
      text: 'The slope is 0, so nothing flows back through this neuron for this example. If z is negative for every example, the weights feeding it never change. That is a dead ReLU.',
    };
  if (phi.id === 'identity')
    return {
      title: 'No nonlinearity',
      text: 'Two linear layers with no activation between them compute one linear map, so a deep network of them can do no more than a single layer.',
    };
  if (Math.abs(d) < 0.05)
    return {
      title: 'Saturated',
      text: `The slope is ${fmt(d, 4)}. Moving z a little barely moves the output, and a gradient passing through is shrunk to almost nothing.`,
    };
  return null;
}

function ActivationFunctions({ config: c, set }: LabProps<Config>) {
  const phi = useMemo(() => getActivation(c.fn, { slope: c.slope }), [c.fn, c.slope]);
  const other = useMemo(
    () =>
      c.compare === 'none' || c.compare === c.fn
        ? null
        : getActivation(c.compare, { slope: c.slope }),
    [c.compare, c.fn, c.slope],
  );
  const z = c.z;
  const a = phi.f(z);
  const d = phi.derivative(z);
  const shown = useMemo(() => (other ? [phi, other] : [phi]), [phi, other]);
  const yValues = useMemo(() => shown.flatMap((p) => curve(p.f, ...X).map((q) => q[1])), [shown]);
  const dValues = useMemo(
    () => shown.flatMap((p) => curve(p.derivative, ...X).map((q) => q[1])),
    [shown],
  );
  const yDomain = extent([...yValues, -0.2, 1.1], 0.06);
  const dDomain = extent([...dValues, -0.1, 1.1], 0.08);

  usePublish(
    useMemo(
      () => ({
        symbols: { z: fmt(z), a: fmt(phi.f(z)), d: fmt(phi.derivative(z)), phi: phi.label },
        tensors: [
          { id: 'z', name: 'z', shape: [], axes: [], data: [z], role: 'input' as const },
          {
            id: 'a',
            name: 'a',
            shape: [],
            axes: [],
            data: [phi.f(z)],
            role: 'output' as const,
            operationId: 'evaluate',
          },
          {
            id: 'd',
            name: 'da/dz',
            shape: [],
            axes: [],
            data: [phi.derivative(z)],
            role: 'grad' as const,
            operationId: 'slope',
          },
        ],
      }),
      [phi, z],
    ),
  );

  const note = diagnose(phi, z);
  const usesSlope = c.fn === 'leaky-relu' || c.compare === 'leaky-relu';
  const legend = [
    { label: phi.label, color: 'var(--text)' },
    ...(other ? [{ label: other.label, color: 'var(--text)', style: 'dashed' as const }] : []),
  ];
  return (
    <LabLayout
      controls={
        <>
          <Select
            label="Activation"
            value={c.fn}
            options={activationOptions}
            onChange={(fn) => set({ fn })}
          />
          <Select
            label="Compare with"
            value={c.compare}
            options={[{ value: 'none' as const, label: 'Nothing' }, ...activationOptions]}
            onChange={(compare) => set({ compare })}
          />
          <ParameterSlider
            label="Input z"
            role="input"
            value={z}
            min={X[0]}
            max={X[1]}
            step={0.05}
            onChange={(v) => set({ z: Number(v.toFixed(4)) })}
          />
          {usesSlope && (
            <ParameterSlider
              label="Leak slope"
              value={c.slope}
              min={0}
              max={0.5}
              step={0.01}
              onChange={(v) => set({ slope: Number(v.toFixed(4)) })}
            />
          )}
        </>
      }
      footer={
        <>
          <Readouts>
            <Readout label="Output a" value={fmt(a, 4)} role="output" />
            <Readout label="Slope da/dz" value={fmt(d, 4)} role="grad" />
            {other && (
              <>
                <Readout label={`${other.label}: output`} value={fmt(other.f(z), 4)} />
                <Readout label={`${other.label}: slope`} value={fmt(other.derivative(z), 4)} />
              </>
            )}
          </Readouts>
          <p className="max-w-[68ch]">
            If {DEPTH} layers in a row had this slope, a gradient passing back through the
            activations would be multiplied by{' '}
            <span className="font-mono">{fmt(compoundSlope(d, DEPTH), 6)}</span>. The weights
            multiply it too.
          </p>
          <p className="max-w-[68ch] text-sm text-muted">{phi.note}</p>
        </>
      }
    >
      <div>
        <h4 className="text-sm font-semibold text-output">Output a = φ(z)</h4>
        <Plot
          title={`${phi.label}: output against z, at z = ${fmt(z, 2)} the output is ${fmt(a, 3)}`}
          x={X}
          y={yDomain}
          height={270}
          xLabel="z"
          origin
        >
          {other && <Curve phi={other} dashed />}
          <Curve phi={phi} />
          <Line
            points={[
              [z, yDomain[0]],
              [z, yDomain[1]],
            ]}
            color="var(--muted)"
            style="dotted"
            width={1.5}
          />
          {other && <Dot at={[z, other.f(z)]} role="output" hollow />}
          <DragHandle
            at={[z, a]}
            axis="x"
            step={0.05}
            role="input"
            label="Input point z"
            onMove={([v]) => set({ z: v })}
            bounds={[X[0], X[1], yDomain[0], yDomain[1]]}
          />
        </Plot>
      </div>
      <div>
        <h4 className="text-sm font-semibold text-grad">Slope da/dz</h4>
        <Plot
          title={`${phi.label}: slope against z, at z = ${fmt(z, 2)} the slope is ${fmt(d, 3)}`}
          x={X}
          y={dDomain}
          height={210}
          xLabel="z"
          origin
        >
          {other && <Slope phi={other} dashed />}
          <Slope phi={phi} />
          <Line
            points={[
              [z, dDomain[0]],
              [z, dDomain[1]],
            ]}
            color="var(--muted)"
            style="dotted"
            width={1.5}
          />
          {other && <Dot at={[z, other.derivative(z)]} role="grad" hollow />}
          <Dot at={[z, d]} role="grad" r={6} />
        </Plot>
      </div>
      {other && <Legend items={legend} />}
      <p className="text-sm text-muted">Drag the blue point, or focus it and use the arrow keys.</p>
      {note && (
        <Callout tone="warning" title={note.title}>
          <p>{note.text}</p>
        </Callout>
      )}
      <ChartData
        caption={`Values of ${phi.label}${other ? ` and ${other.label}` : ''}`}
        columns={[
          'z',
          phi.label,
          'slope',
          ...(other ? [other.label, `slope of ${other.label}`] : []),
        ]}
        rows={linspace(X[0], X[1], 25).map((t) => [
          t,
          phi.f(t),
          phi.derivative(t),
          ...(other ? [other.f(t), other.derivative(t)] : []),
        ])}
      />
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'activation-functions',
  title: 'Activation functions',
  summary: 'Drag an input along an activation function and watch its value and slope.',
  config,
  Component: ActivationFunctions,
  presets: [
    { id: 'sigmoid', label: 'Sigmoid', config: { fn: 'sigmoid', z: 1 } },
    { id: 'saturated', label: 'Saturated tanh', config: { fn: 'tanh', z: 4 } },
    { id: 'dying', label: 'Dying ReLU', config: { fn: 'relu', z: -2 } },
    {
      id: 'leaky',
      label: 'Leaky beside ReLU',
      config: { fn: 'leaky-relu', compare: 'relu', z: -3 },
    },
    { id: 'smooth', label: 'GELU beside ReLU', config: { fn: 'gelu', compare: 'relu', z: -0.75 } },
    { id: 'linear', label: 'No activation', config: { fn: 'identity', z: 2 } },
  ],
  equations: activationEquations,
  code: [
    {
      language: 'steps',
      code: `
Take the weighted sum z from the neuron
Apply the activation to get the output a  #@evaluate
On the way back, multiply the gradient by the slope at z  #@slope`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

z = np.array([-2.0, 0.0, 1.0])
sigmoid = 1 / (1 + np.exp(-z))  #@evaluate
d_sigmoid = sigmoid * (1 - sigmoid)  #@slope
tanh = np.tanh(z)  #@evaluate
d_tanh = 1 - tanh**2  #@slope
relu = np.maximum(0, z)  #@evaluate
d_relu = (z > 0).astype(float)  # 0 chosen at z = 0  #@slope
silu = z * sigmoid  #@evaluate`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

z = torch.tensor([-2.0, 0.0, 1.0], requires_grad=True)
a = F.gelu(z)  # exact; F.gelu(z, approximate="tanh") for the other form  #@evaluate
a.sum().backward()  # z.grad now holds the slopes  #@slope`,
    },
  ],
  simplifications: [
    'Each function is shown on a single number. A layer applies it to every entry of z separately.',
    'The 10-layer factor ignores the weights, which also scale the gradient.',
  ],
});
