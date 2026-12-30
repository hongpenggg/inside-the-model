import { causalMask, headSplitError } from '../attention';
import { assert, createRng, range, softmax } from '../core';
import { addMatrices, matmul, transpose, type Matrix } from '../linear-algebra';
import {
  initBlock,
  transformerBlock,
  type BlockParams,
  type BlockTrace,
  type NormPlacement,
} from './block';
import { ffnParameterCount, type FfnKind } from './feed-forward';
import { initNorm, layerNorm, type LayerNormTrace, type NormParams } from './layer-norm';

/**
 * A small complete Transformer. It is UNTRAINED by construction: every weight is a seeded random
 * number, so its probabilities show the shape of the computation and say nothing about language.
 */
export type TransformerMode = 'decoder' | 'encoder' | 'encoder-decoder';
export type PositionKind = 'sinusoidal' | 'learned';

export interface ModelConfig {
  /** decoder: causal self-attention. encoder: unmasked. encoder-decoder: both, plus cross-attention. */
  mode: TransformerMode;
  vocabSize: number;
  dModel: number;
  heads: number;
  /** Blocks per stack. */
  layers: number;
  dff: number;
  ffn: FfnKind;
  norm: NormPlacement;
  positions: PositionKind;
  /** Longest sequence, which fixes the size of a learned position table. */
  maxLength: number;
  /** Use the token embedding matrix as the output projection too. */
  tieWeights: boolean;
  seed: number;
}

export interface StackParams {
  blocks: BlockParams[];
  /** Present in pre-norm stacks, whose last block leaves the residual stream unnormalized. */
  finalNorm: NormParams | null;
}

export interface ModelParams {
  /** [vocab, d_model]. Shared by the source and target sides of an encoder-decoder. */
  tokenEmbedding: number[][];
  /** [maxLength, d_model] when positions are learned. */
  positionEmbedding: number[][] | null;
  encoder: StackParams | null;
  decoder: StackParams | null;
  /** [d_model, vocab], or null when tied to the token embedding. */
  outputProjection: number[][] | null;
}

/** PE(p, 2i) = sin(p / 10000^(2i/d)), PE(p, 2i+1) = cos of the same angle (Vaswani et al. 2017). */
export const sinusoidalTable = (length: number, width: number): number[][] =>
  range(length).map((p) =>
    range(width).map((j) => {
      const angle = p / 10000 ** ((2 * Math.floor(j / 2)) / width);
      return j % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
    }),
  );

function checkConfig(c: ModelConfig) {
  for (const [name, v] of [
    ['Vocabulary size', c.vocabSize],
    ['Width', c.dModel],
    ['Layers', c.layers],
    ['Feed-forward width', c.dff],
    ['Maximum length', c.maxLength],
  ] as const)
    assert(Number.isInteger(v) && v > 0, `${name} must be a positive whole number.`);
  const error = headSplitError(c.dModel, c.heads);
  assert(error === null, error ?? '');
}

const hasEncoder = (mode: TransformerMode) => mode !== 'decoder';
const hasDecoder = (mode: TransformerMode) => mode !== 'encoder';

export function initTransformer(config: ModelConfig): ModelParams {
  checkConfig(config);
  const { vocabSize, dModel, layers, dff, ffn, norm, seed } = config;
  const rng = createRng(seed);
  const table = (rows: number, cols: number, std: number) =>
    range(rows).map(() => range(cols).map(() => rng.normal(0, std)));
  const stack = (offset: number, cross: boolean): StackParams => ({
    blocks: range(layers).map((i) =>
      initBlock(dModel, dff, ffn, seed + offset + 10 * i, { cross }),
    ),
    finalNorm: norm === 'pre' ? initNorm(dModel) : null,
  });
  return {
    tokenEmbedding: table(vocabSize, dModel, 1),
    positionEmbedding: config.positions === 'learned' ? table(config.maxLength, dModel, 0.5) : null,
    encoder: hasEncoder(config.mode) ? stack(1000, false) : null,
    decoder: hasDecoder(config.mode) ? stack(2000, config.mode === 'encoder-decoder') : null,
    outputProjection: config.tieWeights ? null : table(dModel, vocabSize, 1 / Math.sqrt(dModel)),
  };
}

export interface StackTrace {
  /** Rows of the embedding table for the input tokens. */
  embedded: number[][];
  positions: number[][];
  /** embedded + positions: what the first block receives. */
  input: number[][];
  blocks: BlockTrace[];
  finalNorm: LayerNormTrace | null;
  output: number[][];
}

export interface ForwardTrace {
  encoder: StackTrace | null;
  decoder: StackTrace | null;
  /** [positions, vocab], from the decoder if there is one, else from the encoder. */
  logits: number[][];
  /** Row-wise softmax of the logits. */
  probabilities: number[][];
}

function runStack(
  tokens: readonly number[],
  params: ModelParams,
  stack: StackParams,
  config: ModelConfig,
  options: { causal: boolean; memory?: Matrix },
): StackTrace {
  const n = tokens.length;
  assert(n > 0, 'A sequence needs at least one token.');
  assert(
    n <= config.maxLength,
    `The sequence has ${n} tokens but the model accepts at most ${config.maxLength}.`,
  );
  const embedded = tokens.map((t) => {
    const row = params.tokenEmbedding[t];
    assert(row, `Token id ${t} is outside the vocabulary of ${config.vocabSize}.`);
    return [...row];
  });
  const positions = params.positionEmbedding
    ? params.positionEmbedding.slice(0, n).map((row) => [...row])
    : sinusoidalTable(n, config.dModel);
  const input = addMatrices(embedded, positions);
  const mask = options.causal ? causalMask(n) : undefined;
  let x = input;
  const blocks = stack.blocks.map((block) => {
    const trace = transformerBlock(x, block, {
      norm: config.norm,
      heads: config.heads,
      mask,
      memory: options.memory,
    });
    x = trace.output;
    return trace;
  });
  const finalNorm = stack.finalNorm ? layerNorm(x, stack.finalNorm) : null;
  return { embedded, positions, input, blocks, finalNorm, output: finalNorm?.output ?? x };
}

/**
 * One forward pass. `tokens` are the decoder's tokens, or the encoder's in encoder-only mode.
 * `sourceTokens` are the encoder's tokens in encoder-decoder mode.
 */
export function transformerForward(
  params: ModelParams,
  config: ModelConfig,
  { tokens, sourceTokens }: { tokens: readonly number[]; sourceTokens?: readonly number[] },
): ForwardTrace {
  checkConfig(config);
  let encoder: StackTrace | null = null;
  if (params.encoder) {
    const source = config.mode === 'encoder' ? tokens : sourceTokens;
    assert(source, 'An encoder-decoder needs sourceTokens for its encoder.');
    encoder = runStack(source, params, params.encoder, config, { causal: false });
  }
  const decoder = params.decoder
    ? runStack(tokens, params, params.decoder, config, { causal: true, memory: encoder?.output })
    : null;
  const top = decoder ?? encoder;
  assert(top, 'The model has no encoder and no decoder.');
  const projection = params.outputProjection ?? transpose(params.tokenEmbedding);
  const logits = matmul(top.output, projection);
  return { encoder, decoder, logits, probabilities: logits.map((row) => softmax(row)) };
}

export interface ParameterCounts {
  tokenEmbedding: number;
  positionEmbedding: number;
  encoderSelfAttention: number;
  encoderFeedForward: number;
  encoderNorms: number;
  decoderSelfAttention: number;
  crossAttention: number;
  decoderFeedForward: number;
  decoderNorms: number;
  outputProjection: number;
  total: number;
}

/**
 * Weights by component, computed from the sizes alone. Attention projections have no bias (4 d^2),
 * each LayerNorm has a gain and a bias (2 d), and a tied output projection adds nothing.
 */
export function transformerParameterCounts(config: ModelConfig): ParameterCounts {
  checkConfig(config);
  const { vocabSize, dModel: d, layers, dff, ffn, norm, mode } = config;
  const encoder = hasEncoder(mode) ? layers : 0;
  const decoder = hasDecoder(mode) ? layers : 0;
  const cross = mode === 'encoder-decoder' ? layers : 0;
  const attention = 4 * d * d;
  const feed = ffnParameterCount(d, dff, ffn);
  const final = (blocks: number) => (blocks > 0 && norm === 'pre' ? 2 * d : 0);
  const parts = {
    tokenEmbedding: vocabSize * d,
    positionEmbedding: config.positions === 'learned' ? config.maxLength * d : 0,
    encoderSelfAttention: encoder * attention,
    encoderFeedForward: encoder * feed,
    encoderNorms: encoder * 4 * d + final(encoder),
    decoderSelfAttention: decoder * attention,
    crossAttention: cross * attention,
    decoderFeedForward: decoder * feed,
    decoderNorms: decoder * 4 * d + cross * 2 * d + final(decoder),
    outputProjection: config.tieWeights ? 0 : d * vocabSize,
  };
  return { ...parts, total: Object.values(parts).reduce((a, b) => a + b, 0) };
}
