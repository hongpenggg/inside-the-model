import { Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  ControlGroup,
  NumberInput,
  ParameterSlider,
  Segmented,
  SeedControl,
  Select,
} from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { DecisionBoundary, PointMarker } from '@/components/plot/DecisionBoundary';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { NetworkDiagram, type NodeRef } from '@/components/plot/NetworkDiagram';
import { ChartData } from '@/components/plot/Plot';
import { Button } from '@/components/ui/Button';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { trainingEquations } from '@/content/equations/neural-networks';
import { getActivation } from '@/engine/activations';
import { sigmoid } from '@/engine/core';
import { countParameters, forward, type Mlp } from '@/engine/neural-network';
import { OPTIMIZER_KINDS, OPTIMIZER_LABELS, type OptimizerKind } from '@/engine/optimizers';
import {
  DATA_LIMITS,
  DATASET_KINDS,
  DATASET_LABELS,
  diagnose,
  HIDDEN_ACTIVATIONS,
  makeDataset,
  NETWORK_LIMITS,
  predictGrid,
  TRAINING_LIMITS,
  type DatasetKind,
  type HiddenActivation,
  type TrainerConfig,
} from '@/engine/training';
import { choice, custom, defineConfig, num, seed } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { ArchitectureEditor } from './trainer/ArchitectureEditor';
import { Curves } from './trainer/Curves';
import { ModelFile } from './trainer/ModelFile';
import { MAX_EPOCHS, useTraining } from './trainer/useTraining';

interface Config {
  dataset: DatasetKind;
  points: number;
  noise: number;
  dataSeed: number;
  validation: number;
  layers: number[];
  activation: HiddenActivation;
  optimizer: OptimizerKind;
  learningRate: number;
  batchSize: number;
  weightDecay: number;
  seed: number;
}

const range = ([min, max]: readonly [number, number], def: number, integer = false) =>
  num(def, { min, max, integer });

const config = defineConfig<Config>({
  dataset: choice(DATASET_KINDS, 'xor'),
  points: num(200, { min: DATA_LIMITS.points[0], max: 400, integer: true }),
  noise: range(DATA_LIMITS.noise, 0.1),
  dataSeed: seed(7),
  validation: range(DATA_LIMITS.validationFraction, 0.25),
  layers: custom<number[]>([4], (v) =>
    Array.isArray(v) &&
    v.length <= NETWORK_LIMITS.layers &&
    v.every((n) => Number.isInteger(n) && n >= 1 && n <= NETWORK_LIMITS.width)
      ? (v as number[])
      : undefined,
  ),
  activation: choice(HIDDEN_ACTIVATIONS, 'tanh'),
  optimizer: choice(OPTIMIZER_KINDS, 'adam'),
  learningRate: range(TRAINING_LIMITS.learningRate, 0.03),
  batchSize: range(TRAINING_LIMITS.batchSize, 16, true),
  weightDecay: range(TRAINING_LIMITS.weightDecay, 0),
  seed: seed(1),
});

const toTrainer = (c: Config): TrainerConfig => ({
  data: {
    dataset: c.dataset,
    points: c.points,
    noise: c.noise,
    seed: c.dataSeed,
    validationFraction: c.validation,
  },
  hidden: c.layers,
  activation: c.activation,
  optimizer: c.optimizer,
  learningRate: c.learningRate,
  batchSize: c.batchSize,
  weightDecay: c.weightDecay,
  seed: c.seed,
});
const fromTrainer = (t: TrainerConfig): Config => ({
  dataset: t.data.dataset,
  points: t.data.points,
  noise: t.data.noise,
  dataSeed: t.data.seed,
  validation: t.data.validationFraction,
  layers: t.hidden,
  activation: t.activation,
  optimizer: t.optimizer,
  learningRate: t.learningRate,
  batchSize: t.batchSize,
  weightDecay: t.weightDecay,
  seed: t.seed,
});

const EXTENT = 1.6;
const GRID = { xDomain: [-EXTENT, EXTENT], yDomain: [-EXTENT, EXTENT], nx: 50, ny: 50 } as const;

const percent = (v: number) => `${fmt(100 * v, 0)}%`;

function Trainer({ config: c, set }: LabProps<Config>) {
  const { dataset, points, noise, dataSeed, validation } = c;
  const data = useMemo(
    () =>
      makeDataset({
        dataset,
        points,
        noise,
        seed: dataSeed,
        validationFraction: validation,
      }),
    [dataset, points, noise, dataSeed, validation],
  );
  const trainer = toTrainer(c);
  const { state, running, restarted, ...run } = useTraining(trainer, data);
  const { mlp, history, epoch, status } = state;
  const last = history.at(-1)!;

  const [probe, setProbe] = useState<[number, number]>([0.5, 0.5]);
  const [picked, setPicked] = useState<NodeRef | null>(null);
  const sizes = mlp.sizes;
  const L = sizes.length - 1;
  const selected =
    picked && picked.column <= L && picked.node < (sizes[picked.column] ?? 0) ? picked : null;

  const field = useMemo(() => predictGrid(mlp, GRID), [mlp]);
  const unitField = useMemo(
    () =>
      selected ? predictGrid(mlp, GRID, { layer: selected.column, unit: selected.node }) : null,
    [mlp, selected],
  );
  const trace = useMemo(() => forward(mlp, [probe]), [mlp, probe]);
  const probability = sigmoid(trace.output[0]![0]!);
  const positiveShare = useMemo(
    () => field.reduce((n, p) => n + (p >= 0.5 ? 1 : 0), 0) / field.length,
    [field],
  );

  const columnName = (l: number) => (l === 0 ? 'input' : l === L ? 'output' : `layer ${l}`);
  const unitName = (l: number, k: number) =>
    l === 0 ? `x${k + 1}` : l === L ? 'z' : `h${l}.${k + 1}`;
  const columns = sizes.map((n, l) => ({
    title: columnName(l),
    nodes: Array.from({ length: n }, (_, k) => ({
      name: unitName(l, k),
      value: l === 0 ? probe[k] : trace.layers[l - 1]!.a[0]![k],
      role: l === 0 ? ('input' as const) : l === L ? ('output' as const) : ('hidden' as const),
    })),
  }));

  usePublish(
    useMemo(() => {
      const tensors: NamedTensor[] = [
        { id: 'x', name: 'probe x', shape: [2], axes: ['input'], data: probe, role: 'input' },
      ];
      mlp.layers.forEach((l, k) => {
        tensors.push(
          {
            id: `W${k + 1}`,
            name: `W${k + 1}`,
            shape: [l.weights.length, l.weights[0]!.length],
            axes: ['unit', 'input'],
            data: l.weights.flat(),
            role: 'param',
            operationId: 'update',
          },
          {
            id: `b${k + 1}`,
            name: `b${k + 1}`,
            shape: [l.bias.length],
            axes: ['unit'],
            data: l.bias,
            role: 'param',
            operationId: 'update',
          },
        );
      });
      return {
        symbols: {
          loss: fmt(last.train.loss, 4),
          p: fmt(probability, 3),
          z: fmt(trace.output[0]![0]!, 3),
          eta: String(c.learningRate),
          lambda: String(c.weightDecay),
        },
        tensors,
      };
    }, [probe, mlp, last, probability, trace, c.learningRate, c.weightDecay]),
  );

  // The operation picked in the equations or code is marked in the diagram and on the numbers.
  const [activeOp] = useActiveOp();
  const onWeights = activeOp === 'backward' || activeOp === 'update';

  const diagnosis = diagnose(history);
  const curved = c.dataset !== 'linear';
  const reading =
    status === 'diverged'
      ? null
      : diagnosis === 'worse-than-start'
        ? 'The loss is higher than when training started: each step overshoots. Lower the learning rate, then reset the weights.'
        : diagnosis === 'overfitting'
          ? 'Training loss is still falling but validation loss has turned upwards. The network is fitting the noise in its training points. This is overfitting.'
          : c.layers.length === 0 && curved
            ? `With no hidden layer the boundary is one straight line, and no straight line separates ${DATASET_LABELS[c.dataset]}. More epochs will not help. Add a hidden layer.`
            : null;

  const describeState =
    status === 'diverged'
      ? `Stopped at epoch ${epoch}.`
      : epoch >= MAX_EPOCHS
        ? `Stopped at the limit of ${MAX_EPOCHS} epochs.`
        : running
          ? 'Training.'
          : epoch === 0
            ? 'Not trained yet. The shading is what random weights predict. Press Train and watch it change.'
            : `Paused after epoch ${epoch}.`;
  const canTrain = status === 'ok' && epoch < MAX_EPOCHS;
  const incoming = selected ? mlp.layers[selected.column - 1]! : null;

  const importConfig = (next: TrainerConfig, weights?: Mlp) => {
    const patch = fromTrainer(next);
    const { invalid } = config.parse(patch);
    if (invalid.length > 0)
      return `This page supports at most 400 points; check ${invalid.join(', ')}.`;
    set(patch);
    run.load(next, makeDataset(next.data), weights);
    return null;
  };

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Training">
            <ParameterSlider
              label="Learning rate"
              value={c.learningRate}
              min={0.001}
              max={30}
              log
              digits={c.learningRate < 0.1 ? 3 : 2}
              onChange={(learningRate) => set({ learningRate })}
              hint="Can change while training."
            />
            <Select
              label="Optimizer"
              value={c.optimizer}
              options={OPTIMIZER_KINDS.map((value) => ({ value, label: OPTIMIZER_LABELS[value] }))}
              onChange={(optimizer) => set({ optimizer })}
            />
            <NumberInput
              label="Batch size"
              value={c.batchSize}
              min={1}
              max={1000}
              integer
              onChange={(batchSize) => set({ batchSize })}
            />
            <ParameterSlider
              label="Weight decay"
              value={c.weightDecay}
              min={0}
              max={1}
              step={0.01}
              onChange={(weightDecay) => set({ weightDecay })}
            />
            <Select
              label="Activation"
              value={c.activation}
              options={HIDDEN_ACTIVATIONS.map((value) => ({
                value,
                label: getActivation(value).label,
              }))}
              onChange={(activation) => set({ activation })}
            />
            <NumberInput
              label="Weight seed"
              value={c.seed}
              min={0}
              max={999_999}
              integer
              onChange={(s) => set({ seed: s })}
              className="w-32"
            />
          </ControlGroup>
          <ControlGroup title="Data">
            <ParameterSlider
              label="Noise"
              role="input"
              value={c.noise}
              min={0}
              max={0.6}
              step={0.01}
              onChange={(v) => set({ noise: Number(v.toFixed(2)) })}
            />
            <ParameterSlider
              label="Points"
              role="input"
              value={c.points}
              min={20}
              max={400}
              step={10}
              digits={0}
              onChange={(v) => set({ points: Math.round(v) })}
            />
            <ParameterSlider
              label="Validation share"
              role="input"
              value={c.validation}
              min={0.1}
              max={0.6}
              step={0.05}
              onChange={(v) => set({ validation: Number(v.toFixed(2)) })}
            />
            <SeedControl value={c.dataSeed} onChange={(s) => set({ dataSeed: s })} />
          </ControlGroup>
          <p className="text-sm text-muted">
            Changing the data, layers, activation, optimizer or weight seed restarts training.
          </p>
        </>
      }
      footer={<ModelFile config={trainer} mlp={mlp} onImport={importConfig} />}
    >
      <div className="@container space-y-5">
        <Segmented
          label="Dataset"
          value={c.dataset}
          options={DATASET_KINDS.map((value) => ({ value, label: DATASET_LABELS[value] }))}
          onChange={(d) => set({ dataset: d })}
        />
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="primary"
              size="md"
              className="min-w-32"
              disabled={!canTrain}
              onClick={running ? run.pause : run.play}
            >
              {running ? <Pause size={18} aria-hidden /> : <Play size={18} aria-hidden />}
              {running ? 'Pause' : 'Train'}
            </Button>
            <Button size="md" disabled={!canTrain || running} onClick={run.step}>
              <StepForward size={18} aria-hidden /> One epoch
            </Button>
            <Button variant="ghost" size="md" onClick={run.reset}>
              <RotateCcw size={18} aria-hidden /> Reset weights
            </Button>
          </div>
          <p role="status" className="text-sm">
            {restarted && 'Training restarted because the data or the network changed. '}
            {describeState}
          </p>
          {status === 'diverged' && (
            <Callout tone="error" title="Training diverged">
              {state.message}
            </Callout>
          )}
        </div>
        <div
          className={cx(
            'rounded-md',
            activeOp === 'loss' && 'outline-2 outline-offset-4 outline-loss',
          )}
        >
          <Readouts>
            <Readout label="Epoch" value={String(epoch)} />
            <Readout label="Training loss" value={fmt(last.train.loss, 3)} role="loss" />
            <Readout label="Validation loss" value={fmt(last.validation.loss, 3)} role="loss" />
            <Readout label="Training accuracy" value={percent(last.train.accuracy)} role="output" />
            <Readout
              label="Validation accuracy"
              value={percent(last.validation.accuracy)}
              role="output"
            />
          </Readouts>
        </div>
        {reading && <Callout tone="warning">{reading}</Callout>}

        <div className="grid items-start gap-5 @xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
          <div className="min-w-0 space-y-2">
            <DecisionBoundary
              title={`Decision boundary. The network predicts class 1 over ${percent(positiveShare)} of the square, and classifies ${percent(last.train.accuracy)} of training points and ${percent(last.validation.accuracy)} of validation points correctly.`}
              field={field}
              nx={GRID.nx}
              ny={GRID.ny}
              extent={EXTENT}
              data={data}
              probe={probe}
              onProbe={setProbe}
            />
            <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
              {(
                [
                  [0, false, 'class 0'],
                  [1, false, 'class 1'],
                  [0, true, 'hollow: validation'],
                ] as const
              ).map(([label, held, text]) => (
                <li key={text} className="flex items-center gap-1.5">
                  <svg width={14} height={14} viewBox="-7 -7 14 14" aria-hidden>
                    <PointMarker label={label} held={held} />
                  </svg>
                  {text}
                </li>
              ))}
            </ul>
            <p className="text-sm text-muted">
              Shading is the predicted class, stronger where the network is surer. The line is
              probability 0.5. At the probe point ({fmt(probe[0], 2)}, {fmt(probe[1], 2)}) the
              probability of class 1 is{' '}
              <span className="text-output">{probability.toFixed(3)}</span>.
            </p>
            {!running && (
              <ChartData
                caption="Each point, its label and the probability of class 1 the network gives it."
                columns={['x1', 'x2', 'Class', 'Set', 'p(class 1)']}
                rows={(['train', 'validation'] as const).flatMap((name) => {
                  const out = forward(mlp, data[name].x).output;
                  return data[name].x.map(([a, b], i) => [
                    a,
                    b,
                    String(data[name].y[i]),
                    name,
                    sigmoid(out[i]![0]!),
                  ]);
                })}
              />
            )}
          </div>
          <Curves history={history} running={running} />
        </div>

        <div className="space-y-3">
          <h3 className="text-base font-semibold">
            The network, {countParameters(mlp)} parameters
          </h3>
          <NetworkDiagram
            title={`Network with layer sizes ${sizes.join(', ')}, showing values at the probe point`}
            columns={columns}
            weights={mlp.layers.map((l) => l.weights)}
            selected={selected}
            onSelect={setPicked}
            highlightEdge={(column, to) =>
              onWeights ||
              (selected !== null && column === selected.column - 1 && to === selected.node)
            }
            highlightNode={(column) => activeOp === 'forward' && column > 0}
          />
          <ArchitectureEditor hidden={c.layers} onChange={(layers) => set({ layers })} />
        </div>

        {selected && incoming && unitField ? (
          <div className="grid items-start gap-5 border-t border-line pt-4 @lg:grid-cols-[minmax(0,16rem)_minmax(0,1fr)]">
            <DecisionBoundary
              title={`Activation of ${unitName(selected.column, selected.node)} across the input plane`}
              field={unitField}
              nx={GRID.nx}
              ny={GRID.ny}
              extent={EXTENT}
              kind="activation"
              maxSize={256}
            />
            <div className="min-w-0 space-y-3">
              <h3 className="text-base font-semibold">
                {selected.column === L
                  ? 'The output unit (logit z)'
                  : `Unit ${unitName(selected.column, selected.node)} in layer ${selected.column}`}
              </h3>
              <p className="text-sm">
                The picture shows its value at every input. Teal is positive, grey is negative and
                the line is 0.
              </p>
              <p className="text-sm">Incoming weights</p>
              <MatrixGrid
                label="Incoming weights"
                role="param"
                data={[incoming.weights[selected.node]!]}
                colLabels={incoming.weights[selected.node]!.map((_, i) =>
                  unitName(selected.column - 1, i),
                )}
              />
              <p className="font-mono text-sm">
                bias <span className="text-param">{fmt(incoming.bias[selected.node]!, 3)}</span>
              </p>
              <Button variant="ghost" onClick={() => setPicked(null)}>
                Close this unit
              </Button>
            </div>
          </div>
        ) : (
          <p className="text-sm text-muted">
            Select a unit in the diagram to see what it responds to. The numbers in the circles are
            the values at the probe point, which you can drag on the boundary picture.
          </p>
        )}
      </div>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'network-trainer',
  title: 'Train a network',
  summary: 'Choose data and layers, press Train and watch the decision boundary form.',
  config,
  Component: Trainer,
  presets: [
    {
      id: 'linear',
      label: 'Linear data, no hidden layer',
      config: { dataset: 'linear', layers: [] },
    },
    { id: 'xor-linear', label: 'XOR, no hidden layer', config: { layers: [] } },
    { id: 'xor', label: 'XOR, 4 hidden units', config: config.defaults },
    { id: 'circles', label: 'Circles', config: { dataset: 'circles', layers: [6] } },
    {
      id: 'spirals',
      label: 'Spirals',
      config: { dataset: 'spirals', noise: 0.03, layers: [8, 8] },
    },
    {
      id: 'overfit',
      label: 'Overfitting',
      config: {
        dataset: 'moons',
        points: 40,
        noise: 0.35,
        validation: 0.5,
        layers: [8, 8, 8],
        seed: 3,
      },
    },
    {
      id: 'too-fast',
      label: 'Learning rate too high',
      config: { dataset: 'circles', layers: [6], optimizer: 'sgd', learningRate: 20 },
    },
  ],
  equations: trainingEquations,
  code: [
    {
      language: 'steps',
      code: `
For each epoch, shuffle the training points and cut them into mini-batches
  Forward: compute a logit and a probability for each point in the batch  #@forward
  Loss: average the binary cross entropy over the batch  #@loss
  Backward: get the gradient of that loss for every weight and bias  #@backward
  Update: move each parameter a step against its gradient  #@update
After the epoch, measure loss and accuracy on the training and validation points`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (200, 2))
y = (X[:, 0] * X[:, 1] < 0).astype(float)          # XOR

W1, b1 = rng.normal(0, 0.6, (4, 2)), np.zeros(4)
W2, b2 = rng.normal(0, 0.6, 4), 0.0
lr = 0.5

for epoch in range(200):
    for idx in np.array_split(rng.permutation(200), 13):
        x, t = X[idx], y[idx]
        h = np.tanh(x @ W1.T + b1)                  #@forward
        z = h @ W2 + b2                             #@forward
        loss = np.mean(np.logaddexp(0, z) - t * z)  #@loss
        dz = (1 / (1 + np.exp(-z)) - t) / len(t)    #@backward
        dh = np.outer(dz, W2) * (1 - h**2)          #@backward
        W2 = W2 - lr * (h.T @ dz)                   #@update
        b2 = b2 - lr * dz.sum()                     #@update
        W1 = W1 - lr * (dh.T @ x)                   #@update
        b1 = b1 - lr * dh.sum(0)                    #@update

z = np.tanh(X @ W1.T + b1) @ W2 + b2
print("accuracy", np.mean((z > 0) == y))`,
      note: 'Plain gradient descent with its own random data, so its numbers differ from the lab.',
    },
    {
      language: 'pytorch',
      code: `
import torch
from torch import nn

X = torch.rand(200, 2) * 2 - 1
y = (X[:, 0] * X[:, 1] < 0).float()
net = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(net.parameters(), lr=0.03)

for epoch in range(100):
    for idx in torch.randperm(200).split(16):
        z = net(X[idx]).squeeze(1)      #@forward
        loss = loss_fn(z, y[idx])       #@loss
        opt.zero_grad()
        loss.backward()                 #@backward
        opt.step()                      #@update`,
    },
  ],
  notes:
    'Weight decay is applied to weights only. With AdamW it is decoupled; with the other optimizers it is an L2 penalty. The loss shown never includes the penalty.',
  simplifications: [
    'Two inputs and two classes, so the whole decision can be drawn. Real inputs have far more dimensions.',
    'There is no separate test set. If you choose settings by looking at validation loss, that number is no longer an unbiased estimate.',
    'The data are synthetic and drawn from a seed.',
    'The diverged message appears only when a number stops being finite. A too-large learning rate often shows as a loss that jumps and stays high.',
  ],
});
