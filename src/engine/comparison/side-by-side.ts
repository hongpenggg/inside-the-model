/**
 * The same short sequence through one causal self-attention layer with a feed-forward network and
 * through one Mamba block, token by token, with the real engines. Weights and token vectors are
 * random and untrained, so only the shapes and the flow of data mean anything.
 */
import {
  causalMask,
  decodeWithCache,
  initAttention,
  multiHeadAttention,
  type DecodeStep,
  type MultiHeadTrace,
} from '../attention';
import { assert, at, createRng, range } from '../core';
import {
  DEFAULT_MAMBA_CONFIG,
  initMambaParams,
  initMambaState,
  mambaForward,
  mambaStep,
  parallelScan,
  scanAffineMaps,
  type MambaState,
  type MambaStepResult,
  type MambaTrace,
  type ParallelScanTrace,
} from '../mamba';
import { feedForward, initFeedForward } from '../transformer';

export const MAX_TOKENS = 12;

export const tokenize = (text: string) => text.trim().split(/\s+/).filter(Boolean);

export interface SideBySideInput {
  tokens: readonly string[];
  dModel: number;
  heads: number;
  dState: number;
  seed: number;
}

export interface TransformerStep {
  attention: DecodeStep;
  /** Output of the feed-forward network for the new position. */
  output: number[];
  /** Numbers in the key-value cache after this token. */
  stored: number;
}

export interface MambaTokenStep {
  result: MambaStepResult;
  before: MambaState;
  /** Numbers in the recurrent state after this token. */
  stored: number;
}

export interface SideBySide {
  tokens: string[];
  /** [L, d_model]. Equal words get equal vectors. */
  x: number[][];
  transformer: TransformerStep[];
  mamba: MambaTokenStep[];
  /** The whole sequence at once. */
  training: {
    attention: MultiHeadTrace;
    /** After attention and the feed-forward network, [L, d_model]. */
    transformerOutput: number[][];
    mamba: MambaTrace;
    /** The parallel form of the scan for one state entry (first channel, first component). */
    tree: ParallelScanTrace;
  };
}

const stateSize = (s: MambaState) => s.conv.flat().length + s.ssm.flat().length;

export function sideBySide({ tokens, dModel, heads, dState, seed }: SideBySideInput): SideBySide {
  assert(tokens.length >= 1, 'Type at least one word.');
  assert(tokens.length <= MAX_TOKENS, `Use at most ${MAX_TOKENS} words.`);
  const rng = createRng(seed);
  const vectors = new Map<string, number[]>();
  const x = tokens.map((t) => {
    let v = vectors.get(t);
    if (!v) {
      v = range(dModel).map(() => rng.normal());
      vectors.set(t, v);
    }
    return [...v];
  });

  const attention = initAttention(dModel, seed + 1);
  const ffn = initFeedForward(dModel, 4 * dModel, 'relu', seed + 2);
  const transformer = decodeWithCache(x, attention, heads).map((step) => ({
    attention: step,
    output: at(feedForward([step.output], ffn).output, 0),
    stored: step.keys.flat().length + step.values.flat().length,
  }));

  const params = initMambaParams(
    // Larger initial step sizes than the reference range (0.001 to 0.1), so that the tiny state visibly
    // changes within a few tokens.
    { ...DEFAULT_MAMBA_CONFIG, dModel, dState, dtMin: 0.1, dtMax: 1 },
    seed + 3,
  );
  let state = initMambaState(params);
  const mamba = x.map((token) => {
    const before = state;
    const result = mambaStep(params, token, before);
    state = result.state;
    return { result, before, stored: stateSize(state) };
  });

  const full = multiHeadAttention(x, attention, heads, { mask: causalMask(tokens.length) });
  const block = mambaForward(params, x);
  return {
    tokens: [...tokens],
    x,
    transformer,
    mamba,
    training: {
      attention: full,
      transformerOutput: feedForward(full.output, ffn).output,
      mamba: block,
      tree: parallelScan(scanAffineMaps(block.scan, 0, 0)),
    },
  };
}
