/**
 * The toy networks of the interpretability laboratory. They are small, but really trained, from fixed
 * seeds, on synthetic data whose generating rule is known. That is what lets a method be checked: we
 * can compare what it reports with what made the labels.
 */
import { sigmoid, softplus } from '../core/numeric';
import { createRng } from '../core/random';
import { assert, at } from '../core/validation';
import {
  backward,
  countParameters,
  flattenParameters,
  forward,
  initMlp,
  withParameters,
  type Mlp,
} from '../neural-network';
import { initState, optimizerStep } from '../optimizers';
import { createTrainer, epochOrder, makeDataset, trainEpoch } from '../training';

export interface LabelledData {
  /** One row per example. */
  x: number[][];
  /** 0 or 1. */
  y: number[];
}

export type ModelId = 'rule' | 'plane' | 'plane-relu';

export interface ToyModel {
  id: ModelId;
  featureNames: string[];
  /** How the labels were made, in words. */
  rule: string;
  mlp: Mlp;
  train: LabelledData;
  /** Examples the network did not train on. */
  test: LabelledData;
}

export const RULE_FEATURES = ['signal', 'left', 'right', 'shadow', 'noise'];

/**
 * The quantity that decides the label in the five-input task. "shadow" and "noise" are not in it.
 * The label is 1 when it is above 0.
 */
export const ruleScore = (x: readonly number[]) => at(x, 0) + 2 * at(x, 1) * at(x, 2);
export const ruleGradient = (x: readonly number[]) => [1, 2 * at(x, 2), 2 * at(x, 1), 0, 0];

/**
 * signal, left, right and noise are independent and uniform on [-1, 1]. shadow is signal plus Gaussian
 * jitter, so it is strongly correlated with a cause of the label without being one.
 */
export function makeRuleData(points: number, seed: number): LabelledData {
  assert(Number.isInteger(points) && points > 0, 'Ask for at least one example.');
  const rng = createRng(seed);
  const x = Array.from({ length: points }, () => {
    const signal = rng.uniform(-1, 1);
    const left = rng.uniform(-1, 1);
    const right = rng.uniform(-1, 1);
    const shadow = signal + rng.normal(0, 0.25);
    const noise = rng.uniform(-1, 1);
    return [signal, left, right, shadow, noise];
  });
  return { x, y: x.map((row) => Number(ruleScore(row) > 0)) };
}

/** Mini-batch Adam on binary cross entropy computed from the logit. */
function fit(start: Mlp, data: LabelledData, seed: number, epochs: number): Mlp {
  let mlp = start;
  let state = initState('adam', countParameters(mlp));
  const n = data.x.length;
  for (let epoch = 0; epoch < epochs; epoch++) {
    const order = epochOrder(seed, epoch, n);
    for (let from = 0; from < n; from += 32) {
      const idx = order.slice(from, from + 32);
      const trace = forward(
        mlp,
        idx.map((i) => at(data.x, i)),
      );
      const dZ = trace.output.map((row, k) => [sigmoid(at(row, 0)) - at(data.y, at(idx, k))]);
      const step = optimizerStep(
        'adam',
        flattenParameters(mlp.layers),
        flattenParameters(backward(mlp, trace, { dZ }).layers),
        state,
        { lr: 0.02 },
      );
      mlp = withParameters(mlp, step.params);
      state = step.state;
    }
  }
  return mlp;
}

function trainRule(seed: number): ToyModel {
  const train = makeRuleData(400, 11);
  const start = initMlp({ sizes: [5, 6, 1], activation: 'tanh', seed, biasStd: 0.3 });
  return {
    id: 'rule',
    featureNames: RULE_FEATURES,
    rule: 'label 1 when signal + 2 × left × right is above 0',
    mlp: fit(start, train, seed, 60),
    train,
    test: makeRuleData(400, 12),
  };
}

/** The two-input networks use the same trainer as the neural network laboratory. */
function trainPlane(id: 'plane' | 'plane-relu', seed: number): ToyModel {
  const relu = id === 'plane-relu';
  const config = {
    data: {
      dataset: 'circles' as const,
      points: 240,
      noise: 0.08,
      seed: 7,
      validationFraction: 0.25,
    },
    hidden: [6],
    activation: relu ? ('relu' as const) : ('tanh' as const),
    optimizer: 'adam' as const,
    learningRate: 0.03,
    batchSize: 16,
    weightDecay: 0,
    seed,
  };
  const data = makeDataset(config.data);
  let state = createTrainer(config, data);
  for (let epoch = 0; epoch < 60; epoch++) state = trainEpoch(state, data, config);
  return {
    id,
    featureNames: ['x₁', 'x₂'],
    rule: 'label 1 on the inner circle (radius 0.4), label 0 on the outer circle (radius 1)',
    mlp: state.mlp,
    train: data.train,
    test: data.validation,
  };
}

const cache = new Map<string, ToyModel>();

/** Trains on first use, in well under a second, and remembers the result. */
export function toyModel(id: ModelId, seed = 1): ToyModel {
  assert(
    Number.isInteger(seed) && seed >= 0 && seed <= 999_999,
    'The seed must be a whole number from 0 to 999999.',
  );
  const key = `${id}:${seed}`;
  let model = cache.get(key);
  if (!model) {
    model = id === 'rule' ? trainRule(seed) : trainPlane(id, seed);
    cache.set(key, model);
  }
  return model;
}

/** Mean binary cross entropy and accuracy from logits. */
export function score(logits: readonly number[], y: readonly number[]) {
  assert(logits.length > 0 && logits.length === y.length, 'Need one logit per label.');
  let loss = 0;
  let correct = 0;
  logits.forEach((z, i) => {
    const label = at(y, i);
    loss += label * softplus(-z) + (1 - label) * softplus(z);
    if (Number(z >= 0) === label) correct++;
  });
  return { loss: loss / logits.length, accuracy: correct / logits.length };
}
