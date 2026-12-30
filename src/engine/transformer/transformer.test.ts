import { describe, expect, it } from 'vitest';
import { causalMask } from '../attention';
import { transformerBlock, type BlockParams } from './block';
import {
  feedForward,
  ffnParameterCount,
  initFeedForward,
  swigluWidth,
  type FfnParams,
} from './feed-forward';
import { fixtures } from './fixtures';
import { layerNorm, rmsNorm } from './layer-norm';
import {
  initTransformer,
  sinusoidalTable,
  transformerForward,
  transformerParameterCounts,
  type ModelConfig,
  type ModelParams,
} from './model';

type Mutable<T> = T extends readonly (infer U)[]
  ? Mutable<U>[]
  : T extends object
    ? { -readonly [K in keyof T]: Mutable<T[K]> }
    : T;
const f = structuredClone(fixtures) as unknown as Mutable<typeof fixtures>;
const relu = f.relu as unknown as Extract<FfnParams, { b1: number[] }>;
const gelu: FfnParams = { ...relu, kind: 'gelu' };
const swiglu = f.swiglu as unknown as FfnParams;

const close = (got: readonly (readonly number[])[], want: readonly (readonly number[])[]) => {
  expect(got.length).toBe(want.length);
  got.forEach((row, i) => {
    expect(row.length).toBe(want[i]!.length);
    row.forEach((v, j) => expect(v).toBeCloseTo(want[i]![j]!, 9));
  });
};

const params = (ffn: FfnParams, cross = false): BlockParams => ({
  attention: f.attention,
  norm1: f.norm1,
  norm2: f.norm2,
  ffn,
  ...(cross ? { cross: { attention: f.crossAttention, norm: f.crossNorm } } : {}),
});

describe('layer normalization', () => {
  it('matches a hand calculation', () => {
    // mean 2, population variance (1 + 0 + 1) / 3, so the ends are -/+ sqrt(3/2).
    const t = layerNorm([[1, 2, 3]], { gain: [1, 1, 1], bias: [0, 0, 0] }, 0);
    expect(t.mean).toEqual([2]);
    expect(t.variance[0]).toBeCloseTo(2 / 3, 12);
    expect(t.output[0]![0]).toBeCloseTo(-Math.sqrt(1.5), 12);
    expect(t.output[0]![1]).toBeCloseTo(0, 12);
  });
  it('puts eps inside the square root', () => {
    const t = layerNorm([[5, 5]], { gain: [2, 2], bias: [1, -1] }, 1e-5);
    expect(t.std[0]).toBeCloseTo(Math.sqrt(1e-5), 12);
    expect(t.output).toEqual([[1, -1]]);
    expect(() => layerNorm([[5, 5]], { gain: [1, 1], bias: [0, 0] }, 0)).toThrow(/constant/);
  });
  it('matches NumPy, for LayerNorm and RMSNorm', () => {
    close(layerNorm(f.x, f.norm1).output, f.expected.layerNorm);
    close(rmsNorm(f.x, f.norm1.gain).output, f.expected.rmsNorm);
  });
  it('computes RMSNorm by hand without subtracting the mean', () => {
    const t = rmsNorm([[3, 4]], [1, 1], 0);
    expect(t.meanSquare).toEqual([12.5]);
    expect(t.output[0]![0]).toBeCloseTo(3 / Math.sqrt(12.5), 12);
  });
});

describe('feed-forward', () => {
  it('matches NumPy for ReLU, GELU and SwiGLU', () => {
    close(feedForward(f.x, relu).output, f.expected.ffnRelu);
    close(feedForward(f.x, gelu).output, f.expected.ffnGelu);
    close(feedForward(f.x, swiglu).output, f.expected.ffnSwiglu);
  });
  it('treats each position independently with the same weights', () => {
    const all = feedForward(f.x, swiglu).output;
    f.x.forEach((row, i) => close(feedForward([row], swiglu).output, [all[i]!]));
  });
  it('counts parameters by hand', () => {
    expect(ffnParameterCount(512, 2048, 'relu')).toBe(2 * 512 * 2048 + 2048 + 512);
    expect(ffnParameterCount(768, 2048, 'swiglu')).toBe(3 * 768 * 2048);
    // Shazeer 2020 section 3.1: 3072 becomes 2048, giving the same number of weights.
    expect(swigluWidth(3072)).toBe(2048);
    expect(3 * 768 * swigluWidth(3072)).toBe(2 * 768 * 3072);
    const p = initFeedForward(4, 6, 'relu', 1);
    expect(p.kind).toBe('relu');
    if (p.kind !== 'swiglu')
      expect([p.w1, [p.b1], p.w2, [p.b2]].flat(2)).toHaveLength(ffnParameterCount(4, 6, 'relu'));
  });
});

describe('transformer block', () => {
  const run = (ffn: FfnParams, norm: 'pre' | 'post', causal: boolean, cross = false) =>
    transformerBlock(f.x, params(ffn, cross), {
      norm,
      heads: 2,
      mask: causal ? causalMask(3) : undefined,
      memory: cross ? f.memory : undefined,
    });
  it('matches NumPy for pre- and post-norm blocks', () => {
    close(run(relu, 'post', false).output, f.expected.postRelu);
    close(run(relu, 'pre', false).output, f.expected.preRelu);
    close(run(gelu, 'post', true).output, f.expected.postGeluCausal);
    close(run(swiglu, 'pre', true).output, f.expected.preSwigluCausal);
  });
  it('matches NumPy with cross-attention', () => {
    close(run(relu, 'post', true, true).output, f.expected.postCross);
    close(run(relu, 'pre', true, true).output, f.expected.preCross);
  });
  it('wires the residual stream differently in the two placements', () => {
    const pre = run(relu, 'pre', false);
    expect(pre.attention.output).toEqual(pre.attention.sum);
    expect(pre.ffn.input).toEqual(pre.attention.sum);
    close(pre.attention.sublayerInput, layerNorm(f.x, f.norm1).output);
    const post = run(relu, 'post', false);
    expect(post.attention.sublayerInput).toEqual(f.x);
    close(post.attention.output, layerNorm(post.attention.sum, f.norm1).output);
  });
  it('does not modify its argument', () => {
    const before = structuredClone(f.x);
    run(relu, 'pre', true);
    expect(f.x).toEqual(before);
  });
});

const base: ModelConfig = {
  mode: 'decoder',
  vocabSize: 11,
  dModel: 8,
  heads: 2,
  layers: 3,
  dff: 16,
  ffn: 'gelu',
  norm: 'pre',
  positions: 'sinusoidal',
  maxLength: 8,
  tieWeights: false,
  seed: 3,
};

/** Every number held by a set of parameters. */
function countNumbers(value: unknown): number {
  if (typeof value === 'number') return 1;
  if (typeof value !== 'object' || value === null) return 0;
  return Object.values(value).reduce<number>((n, v) => n + countNumbers(v), 0);
}

describe('model', () => {
  it('has the sinusoidal values of the original paper', () => {
    const t = sinusoidalTable(3, 4);
    expect(t[0]).toEqual([0, 1, 0, 1]);
    expect(t[2]![0]).toBeCloseTo(Math.sin(2), 12);
    expect(t[2]![3]).toBeCloseTo(Math.cos(2 / 100), 12);
  });

  for (const norm of ['pre', 'post'] as const)
    it(`is causal through the whole ${norm}-norm decoder stack`, () => {
      const config = { ...base, norm };
      const p = initTransformer(config);
      const a = transformerForward(p, config, { tokens: [1, 2, 3, 4, 5] });
      const b = transformerForward(p, config, { tokens: [1, 2, 3, 9, 0] });
      close(b.logits.slice(0, 3), a.logits.slice(0, 3));
      expect(b.logits[3]).not.toEqual(a.logits[3]);
    });

  it('is bidirectional when encoder-only', () => {
    const config: ModelConfig = { ...base, mode: 'encoder' };
    const p = initTransformer(config);
    const a = transformerForward(p, config, { tokens: [1, 2, 3] });
    const b = transformerForward(p, config, { tokens: [1, 2, 7] });
    expect(a.decoder).toBeNull();
    expect(b.logits[0]).not.toEqual(a.logits[0]);
  });

  it('runs an encoder-decoder with cross-attention of the right shape', () => {
    const config: ModelConfig = { ...base, mode: 'encoder-decoder' };
    const p = initTransformer(config);
    const t = transformerForward(p, config, { tokens: [1, 2, 3], sourceTokens: [4, 5, 6, 7, 8] });
    const cross = t.decoder!.blocks[0]!.cross!.detail.heads[0]!;
    expect([cross.weights.length, cross.weights[0]!.length]).toEqual([3, 5]);
    expect([t.logits.length, t.logits[0]!.length]).toEqual([3, 11]);
    t.probabilities.forEach((row) => expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12));
    // Every source position can reach every decoder position.
    const u = transformerForward(p, config, { tokens: [1, 2, 3], sourceTokens: [4, 5, 6, 7, 9] });
    expect(u.logits[0]).not.toEqual(t.logits[0]);
  });

  it('ties the output projection to the embedding when asked', () => {
    const config = { ...base, tieWeights: true };
    const p = initTransformer(config);
    expect(p.outputProjection).toBeNull();
    const t = transformerForward(p, config, { tokens: [2] });
    const h = t.decoder!.output[0]!;
    const dot = h.reduce((s, v, j) => s + v * p.tokenEmbedding[4]![j]!, 0);
    expect(t.logits[0]![4]).toBeCloseTo(dot, 12);
  });

  it('counts parameters by hand and agrees with the arrays it creates', () => {
    // d = 8, d_ff = 16, 3 layers, 11 tokens: embedding 88, attention 3 x 256, FFN 3 x 280,
    // norms 3 x 32 + 16, projection 88.
    const c = transformerParameterCounts(base);
    expect(c).toMatchObject({
      tokenEmbedding: 88,
      decoderSelfAttention: 768,
      decoderFeedForward: 840,
      decoderNorms: 112,
      outputProjection: 88,
      total: 1896,
    });
    for (const mode of ['decoder', 'encoder', 'encoder-decoder'] as const)
      for (const extra of [
        {},
        { norm: 'post' as const, ffn: 'swiglu' as const },
        { positions: 'learned' as const, tieWeights: true },
      ]) {
        const config = { ...base, mode, ...extra };
        const p: ModelParams = initTransformer(config);
        expect(countNumbers(p)).toBe(transformerParameterCounts(config).total);
      }
  });

  it('explains impossible requests', () => {
    expect(() => initTransformer({ ...base, heads: 3 })).toThrow(/cannot be split/);
    const p = initTransformer(base);
    expect(() => transformerForward(p, base, { tokens: [11] })).toThrow(/vocabulary/);
    expect(() => transformerForward(p, base, { tokens: Array(9).fill(1) })).toThrow(/at most 8/);
  });
});
