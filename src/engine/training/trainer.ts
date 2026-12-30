/**
 * Training a small binary classifier.
 *
 * The network has 2 inputs and 1 output. The output layer has no activation: it gives a logit z, the
 * probability of class 1 is sigmoid(z), and the loss is binary cross entropy computed from z, which
 * stays finite for every finite logit. One epoch visits every training point once, in mini-batches
 * whose order depends only on the seed and the epoch number.
 *
 * Weight decay applies to weights, not biases. It is decoupled for AdamW and an L2 penalty
 * (weightDecay * w added to the gradient) for every other optimizer. The reported loss never includes
 * the penalty, so training and validation loss can be compared.
 */
import type { ActivationId } from '../activations';
import { sigmoid, softplus } from '../core/numeric';
import { createRng } from '../core/random';
import { assert, at, EngineError } from '../core/validation';
import {
  backward,
  countParameters,
  flattenParameters,
  forward,
  initMlp,
  withParameters,
  type Mlp,
} from '../neural-network';
import { initState, optimizerStep, type OptimizerKind, type OptimizerState } from '../optimizers';
import type { DataConfig, Dataset, Points } from './datasets';

export const HIDDEN_ACTIVATIONS = [
  'tanh',
  'relu',
  'leaky-relu',
  'sigmoid',
  'gelu',
  'silu',
] as const satisfies readonly ActivationId[];
export type HiddenActivation = (typeof HIDDEN_ACTIVATIONS)[number];

export const NETWORK_LIMITS = { layers: 4, width: 8 } as const;
export const TRAINING_LIMITS = {
  learningRate: [0.0001, 100],
  batchSize: [1, 1000],
  weightDecay: [0, 1],
} as const;

export interface TrainerConfig {
  data: DataConfig;
  /** Width of each hidden layer. An empty list is a linear model. */
  hidden: number[];
  activation: HiddenActivation;
  optimizer: OptimizerKind;
  learningRate: number;
  batchSize: number;
  weightDecay: number;
  /** Seeds the starting weights and the order of the mini-batches. */
  seed: number;
}

export interface Metrics {
  loss: number;
  accuracy: number;
}

export interface EpochRecord {
  epoch: number;
  train: Metrics;
  validation: Metrics;
}

/** Plain JSON, so it can be stored or compared. */
export interface TrainerState {
  mlp: Mlp;
  optimizer: OptimizerState;
  epoch: number;
  /** One record per epoch, starting with epoch 0: the untrained network. */
  history: EpochRecord[];
  status: 'ok' | 'diverged';
  /** Why training stopped, when status is "diverged". */
  message?: string;
}

export const networkSizes = (hidden: readonly number[]) => [2, ...hidden, 1];

export function initNetwork({ hidden, activation, seed }: TrainerConfig): Mlp {
  assert(
    hidden.length <= NETWORK_LIMITS.layers &&
      hidden.every((n) => Number.isInteger(n) && n >= 1 && n <= NETWORK_LIMITS.width),
    `Use up to ${NETWORK_LIMITS.layers} hidden layers of 1 to ${NETWORK_LIMITS.width} units.`,
  );
  return initMlp({ sizes: networkSizes(hidden), activation, seed, biasStd: 0.3 });
}

/** Mean binary cross entropy and the share of points on the right side of p = 0.5. */
export function evaluate(mlp: Mlp, points: Points): Metrics {
  assert(points.x.length > 0, 'There are no points to evaluate.');
  const out = forward(mlp, points.x).output;
  let loss = 0;
  let correct = 0;
  out.forEach((row, n) => {
    const z = row[0] as number;
    const y = at(points.y, n);
    loss += y * softplus(-z) + (1 - y) * softplus(z);
    if (Number(z >= 0) === y) correct++;
  });
  return { loss: loss / out.length, accuracy: correct / out.length };
}

/** Gradient of the mean loss over a batch, in the order flattenParameters uses. */
export function batchGradient(mlp: Mlp, batch: Points): number[] {
  const trace = forward(mlp, batch.x);
  // backward() averages over the batch itself, so each row is that example's own dl/dz = p - y.
  const dZ = trace.output.map((row, n) => [sigmoid(row[0] as number) - at(batch.y, n)]);
  return flattenParameters(backward(mlp, trace, { dZ }).layers);
}

/** True for weights and false for biases, in flattened order. */
export const weightMask = (mlp: Mlp): boolean[] =>
  mlp.layers.flatMap((l) => [
    ...l.weights.flatMap((row) => row.map(() => true)),
    ...l.bias.map(() => false),
  ]);

/** Mini-batch order for one epoch: a permutation fixed by the seed and the epoch number. */
export function epochOrder(seed: number, epoch: number, n: number): number[] {
  const mixed = (Math.imul(seed + 1, 0x9e3779b1) ^ Math.imul(epoch + 1, 0x85ebca6b)) >>> 0;
  return createRng(mixed).shuffle(Array.from({ length: n }, (_, i) => i));
}

const record = (mlp: Mlp, data: Dataset, epoch: number): EpochRecord => ({
  epoch,
  train: evaluate(mlp, data.train),
  validation: evaluate(mlp, data.validation),
});

/** The untrained network. `mlp` replaces the random starting weights, e.g. after an import. */
export function createTrainer(config: TrainerConfig, data: Dataset, mlp?: Mlp): TrainerState {
  const net = mlp ?? initNetwork(config);
  return {
    mlp: net,
    optimizer: initState(config.optimizer, countParameters(net)),
    epoch: 0,
    history: [record(net, data, 0)],
    status: 'ok',
  };
}

const DIVERGED =
  'Training diverged: a number grew too large to represent. The last finite network is shown. Lower the learning rate and reset.';

/**
 * One pass over the training data. Returns a new state and leaves its argument alone. If anything
 * becomes non-finite, the returned state keeps the network from before this epoch and says why.
 */
export function trainEpoch(
  state: TrainerState,
  data: Dataset,
  config: TrainerConfig,
): TrainerState {
  if (state.status !== 'ok') return state;
  const { batchSize, learningRate, weightDecay } = config;
  assert(Number.isInteger(batchSize) && batchSize >= 1, 'The batch size must be 1 or more.');
  const stop: TrainerState = { ...state, status: 'diverged', message: DIVERGED };
  const n = data.train.x.length;
  const order = epochOrder(config.seed, state.epoch, n);
  const decayMask = weightMask(state.mlp);
  let mlp = state.mlp;
  let optimizer = state.optimizer;
  try {
    for (let start = 0; start < n; start += batchSize) {
      const idx = order.slice(start, start + batchSize);
      const batch: Points = {
        x: idx.map((i) => at(data.train.x, i)),
        y: idx.map((i) => at(data.train.y, i)),
      };
      const step = optimizerStep(
        config.optimizer,
        flattenParameters(mlp.layers),
        batchGradient(mlp, batch),
        optimizer,
        { lr: learningRate, weightDecay, decayMask },
      );
      if (!step.params.every(Number.isFinite)) return stop;
      mlp = withParameters(mlp, step.params);
      optimizer = step.state;
    }
    const next = record(mlp, data, state.epoch + 1);
    if (!Number.isFinite(next.train.loss + next.validation.loss)) return stop;
    return {
      mlp,
      optimizer,
      epoch: next.epoch,
      history: [...state.history, next],
      status: 'ok',
    };
  } catch (error) {
    // The dense layer refuses to produce Infinity or NaN.
    if (error instanceof EngineError) return stop;
    throw error;
  }
}

/** The epoch with the lowest validation loss: where early stopping would have stopped. */
export function bestValidation(history: readonly EpochRecord[]): EpochRecord {
  return history.reduce((best, r) => (r.validation.loss < best.validation.loss ? r : best));
}

export type Diagnosis = 'worse-than-start' | 'overfitting' | null;

/**
 * A rule of thumb for reading the curves, not a test. "worse-than-start": the training loss is well
 * above where it began. "overfitting": the validation loss has risen by at least half from its lowest
 * point, at least 20 epochs ago, while the training loss kept falling.
 */
export function diagnose(history: readonly EpochRecord[]): Diagnosis {
  const first = history[0];
  const last = history.at(-1);
  if (!first || !last) return null;
  if (last.train.loss > 1.5 * first.train.loss) return 'worse-than-start';
  const best = bestValidation(history);
  return last.epoch - best.epoch >= 20 &&
    last.validation.loss > 1.5 * best.validation.loss &&
    last.train.loss < best.train.loss
    ? 'overfitting'
    : null;
}
