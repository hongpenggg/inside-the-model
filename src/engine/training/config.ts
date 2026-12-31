/**
 * A network and its training settings as JSON text, to save and load. Everything read back is checked:
 * parseModelConfig never throws, it returns the problems in words.
 */
import { denseShape, type DenseParams, type Mlp } from '../neural-network';
import { OPTIMIZER_KINDS } from '../optimizers';
import { DATA_LIMITS, DATASET_KINDS } from './datasets';
import {
  HIDDEN_ACTIVATIONS,
  initNetwork,
  NETWORK_LIMITS,
  networkSizes,
  TRAINING_LIMITS,
  type TrainerConfig,
} from './trainer';

export const CONFIG_FORMAT = 'inside-the-model/network';
export const CONFIG_VERSION = 1;
export const MAX_CONFIG_CHARS = 100_000;

export function exportModelConfig(config: TrainerConfig, mlp?: Mlp): string {
  const { data, hidden, activation, optimizer, learningRate, batchSize, weightDecay, seed } =
    config;
  return JSON.stringify(
    {
      format: CONFIG_FORMAT,
      version: CONFIG_VERSION,
      data,
      model: { hidden, activation },
      training: { optimizer, learningRate, batchSize, weightDecay, seed },
      ...(mlp ? { weights: mlp.layers } : {}),
    },
    null,
    2,
  );
}

export type ParsedModelConfig =
  { ok: true; config: TrainerConfig; mlp?: Mlp } | { ok: false; errors: string[] };

type Json = Record<string, unknown>;
const isObject = (v: unknown): v is Json =>
  typeof v === 'object' && v !== null && !Array.isArray(v);
const show = (v: unknown) => (v === undefined ? 'nothing' : JSON.stringify(v).slice(0, 40));

export function parseModelConfig(text: string): ParsedModelConfig {
  const fail = (...errors: string[]): ParsedModelConfig => ({ ok: false, errors });
  if (text.trim() === '') return fail('Paste or choose a configuration first.');
  if (text.length > MAX_CONFIG_CHARS)
    return fail(
      `The text is ${text.length} characters long. A configuration is at most ${MAX_CONFIG_CHARS}.`,
    );
  let root: unknown;
  try {
    root = JSON.parse(text);
  } catch (error) {
    return fail(`This is not valid JSON. ${error instanceof Error ? error.message : ''}`.trim());
  }
  if (!isObject(root) || root.format !== CONFIG_FORMAT)
    return fail(`This is not a network configuration: "format" should be "${CONFIG_FORMAT}".`);
  if (root.version !== CONFIG_VERSION)
    return fail(
      `This file has version ${show(root.version)}. This page reads version ${CONFIG_VERSION}.`,
    );

  const errors: string[] = [];
  const section = (name: string): Json => {
    const value = root[name];
    if (isObject(value)) return value;
    errors.push(`The "${name}" section is missing.`);
    return {};
  };
  const data = section('data');
  const model = section('model');
  const training = section('training');
  if (errors.length > 0) return fail(...errors);

  const number = (
    where: Json,
    path: string,
    key: string,
    [min, max]: readonly [number, number],
    integer = false,
  ) => {
    const v = where[key];
    if (
      typeof v === 'number' &&
      Number.isFinite(v) &&
      v >= min &&
      v <= max &&
      (!integer || Number.isInteger(v))
    )
      return v;
    errors.push(
      `${path}.${key} must be ${integer ? 'a whole number' : 'a number'} from ${min} to ${max} (got ${show(v)}).`,
    );
    return min;
  };
  const one = <T extends string>(where: Json, path: string, key: string, options: readonly T[]) => {
    const v = options.find((o) => o === where[key]);
    if (v !== undefined) return v;
    errors.push(`${path}.${key} must be one of ${options.join(', ')} (got ${show(where[key])}).`);
    return options[0] as T;
  };

  const rawHidden = model.hidden;
  let hidden: number[] = [];
  if (
    Array.isArray(rawHidden) &&
    rawHidden.length <= NETWORK_LIMITS.layers &&
    rawHidden.every(
      (n) => typeof n === 'number' && Number.isInteger(n) && n >= 1 && n <= NETWORK_LIMITS.width,
    )
  )
    hidden = rawHidden as number[];
  else
    errors.push(
      `model.hidden must list at most ${NETWORK_LIMITS.layers} layer widths, each a whole number from 1 to ${NETWORK_LIMITS.width} (got ${show(rawHidden)}).`,
    );

  const config: TrainerConfig = {
    data: {
      dataset: one(data, 'data', 'dataset', DATASET_KINDS),
      points: number(data, 'data', 'points', DATA_LIMITS.points, true),
      noise: number(data, 'data', 'noise', DATA_LIMITS.noise),
      seed: number(data, 'data', 'seed', [0, 999_999], true),
      validationFraction: number(
        data,
        'data',
        'validationFraction',
        DATA_LIMITS.validationFraction,
      ),
    },
    hidden,
    activation: one(model, 'model', 'activation', HIDDEN_ACTIVATIONS),
    optimizer: one(training, 'training', 'optimizer', OPTIMIZER_KINDS),
    learningRate: number(training, 'training', 'learningRate', TRAINING_LIMITS.learningRate),
    batchSize: number(training, 'training', 'batchSize', TRAINING_LIMITS.batchSize, true),
    weightDecay: number(training, 'training', 'weightDecay', TRAINING_LIMITS.weightDecay),
    seed: number(training, 'training', 'seed', [0, 999_999], true),
  };
  if (errors.length > 0) return fail(...errors);
  if (root.weights === undefined) return { ok: true, config };

  const weights = parseWeights(root.weights, networkSizes(hidden));
  if (typeof weights === 'string') return fail(weights);
  return { ok: true, config, mlp: { ...initNetwork(config), layers: weights } };
}

/** The layers, or a sentence saying what is wrong with them. */
function parseWeights(raw: unknown, sizes: number[]): DenseParams[] | string {
  const layers = sizes.length - 1;
  if (!Array.isArray(raw) || raw.length !== layers)
    return `"weights" must list ${layers} layers, one per step between sizes ${sizes.join(', ')}.`;
  const numbers = (v: unknown, length: number): v is number[] =>
    Array.isArray(v) &&
    v.length === length &&
    v.every((x) => typeof x === 'number' && Number.isFinite(x));
  const out: DenseParams[] = [];
  for (let l = 0; l < layers; l++) {
    const layer: unknown = raw[l];
    const inputs = sizes[l] as number;
    const outputs = sizes[l + 1] as number;
    if (!isObject(layer)) return `weights layer ${l + 1} must have "weights" and "bias".`;
    const { weights, bias } = layer;
    if (
      !Array.isArray(weights) ||
      weights.length !== outputs ||
      !weights.every((row) => numbers(row, inputs))
    )
      return `Layer ${l + 1} needs a ${outputs}×${inputs} weight matrix of finite numbers.`;
    if (!numbers(bias, outputs))
      return `Layer ${l + 1} needs ${outputs} finite bias value${outputs === 1 ? '' : 's'}.`;
    const dense = { weights: weights as number[][], bias };
    denseShape(dense);
    out.push(dense);
  }
  return out;
}
