import {
  multiHeadAttention,
  initAttention,
  type AttentionParams,
  type MultiHeadTrace,
} from '../attention';
import { assert } from '../core';
import { addMatrices, colsOf, type Matrix } from '../linear-algebra';
import {
  feedForward,
  initFeedForward,
  type FfnKind,
  type FfnParams,
  type FfnTrace,
} from './feed-forward';
import { initNorm, layerNorm, type LayerNormTrace, type NormParams } from './layer-norm';

/**
 * Where LayerNorm sits relative to the residual addition.
 * post (Vaswani et al. 2017): x = LN(x + Sublayer(x)).
 * pre (see Xiong et al. 2020, arXiv 2002.04745): x = x + Sublayer(LN(x)).
 */
export type NormPlacement = 'pre' | 'post';

export interface BlockParams {
  attention: AttentionParams;
  norm1: NormParams;
  /** Cross-attention over an encoder's output, in encoder-decoder decoder blocks. */
  cross?: { attention: AttentionParams; norm: NormParams };
  ffn: FfnParams;
  norm2: NormParams;
}

export interface SublayerTrace<T> {
  /** The residual stream entering this sublayer. */
  input: number[][];
  /** The normalization used here: of `input` for pre-norm, of `sum` for post-norm. */
  norm: LayerNormTrace;
  /** What the sublayer receives: LN(input) for pre-norm, `input` for post-norm. */
  sublayerInput: number[][];
  detail: T;
  /** The sublayer's output, which is added to the residual stream. */
  added: number[][];
  /** input + added. */
  sum: number[][];
  /** The residual stream leaving: `sum` for pre-norm, LN(sum) for post-norm. */
  output: number[][];
}

export interface BlockTrace {
  placement: NormPlacement;
  input: number[][];
  attention: SublayerTrace<MultiHeadTrace>;
  /** Null unless the block has cross-attention. */
  cross: SublayerTrace<MultiHeadTrace> | null;
  ffn: SublayerTrace<FfnTrace>;
  output: number[][];
}

export interface BlockOptions {
  norm: NormPlacement;
  heads: number;
  /** Additive self-attention mask, [positions, positions]. */
  mask?: Matrix;
  /** Encoder output, [source positions, d_model]. Required when the block has cross-attention. */
  memory?: Matrix;
  /** Additive cross-attention mask, [positions, source positions]. */
  crossMask?: Matrix;
  eps?: number;
}

function sublayer<T>(
  input: number[][],
  norm: NormParams,
  run: (x: number[][]) => { detail: T; added: number[][] },
  { norm: placement, eps }: BlockOptions,
): SublayerTrace<T> {
  if (placement === 'pre') {
    const trace = layerNorm(input, norm, eps);
    const { detail, added } = run(trace.output);
    const sum = addMatrices(input, added);
    return { input, norm: trace, sublayerInput: trace.output, detail, added, sum, output: sum };
  }
  const { detail, added } = run(input);
  const sum = addMatrices(input, added);
  const trace = layerNorm(sum, norm, eps);
  return { input, norm: trace, sublayerInput: input, detail, added, sum, output: trace.output };
}

/**
 * One Transformer layer: self-attention, then (in an encoder-decoder's decoder) cross-attention, then
 * the feed-forward network, each with a residual connection and LayerNorm. Dropout is left out.
 */
export function transformerBlock(
  x: Matrix,
  params: BlockParams,
  options: BlockOptions,
): BlockTrace {
  assert(options.norm === 'pre' || options.norm === 'post', 'norm must be "pre" or "post".');
  assert(
    colsOf(x) === params.attention.wq.length,
    `The block expects width ${params.attention.wq.length} but got ${colsOf(x)}.`,
  );
  const input = x.map((row) => [...row]);
  const attention = sublayer(
    input,
    params.norm1,
    (h) => {
      const detail = multiHeadAttention(h, params.attention, options.heads, { mask: options.mask });
      return { detail, added: detail.output };
    },
    options,
  );
  let cross: BlockTrace['cross'] = null;
  if (params.cross) {
    const { attention: weights, norm } = params.cross;
    const memory = options.memory;
    assert(memory, 'Cross-attention needs the encoder output (options.memory).');
    cross = sublayer(
      attention.output,
      norm,
      (h) => {
        const detail = multiHeadAttention(h, weights, options.heads, {
          source: memory,
          mask: options.crossMask,
        });
        return { detail, added: detail.output };
      },
      options,
    );
  }
  const ffn = sublayer(
    (cross ?? attention).output,
    params.norm2,
    (h) => {
      const detail = feedForward(h, params.ffn);
      return { detail, added: detail.output };
    },
    options,
  );
  return { placement: options.norm, input, attention, cross, ffn, output: ffn.output };
}

/** Random, untrained weights for one block. Each part gets its own seed derived from `seed`. */
export function initBlock(
  dModel: number,
  dff: number,
  ffn: FfnKind,
  seed: number,
  { cross = false }: { cross?: boolean } = {},
): BlockParams {
  return {
    attention: initAttention(dModel, seed),
    norm1: initNorm(dModel),
    ...(cross
      ? { cross: { attention: initAttention(dModel, seed + 1), norm: initNorm(dModel) } }
      : {}),
    ffn: initFeedForward(dModel, dff, ffn, seed + 2),
    norm2: initNorm(dModel),
  };
}
