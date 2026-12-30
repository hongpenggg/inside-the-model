/**
 * Multiply-add and memory counts for one Transformer layer (self-attention and feed-forward network)
 * and for one or two Mamba blocks, from the stated sizes. The counts follow what the engines on this
 * site compute: multiHeadAttention and feedForward for a whole sequence, decodeWithCache and mambaStep
 * token by token, mambaForward for the block. They say how much is computed and stored, not how long
 * it takes.
 */
import { headSplitError, decodeStepCount } from '../attention';
import { attentionMultiplyAdds, ffnMultiplyAdds, kvCacheBytes } from '../complexity';
import { assert, range } from '../core';
import { ffnParameterCount } from '../transformer';

export type Mode = 'inference' | 'training';
export type Metric = 'work' | 'memory';

export interface Dimensions {
  /** Sequence length L. */
  length: number;
  batch: number;
  dModel: number;
  heads: number;
  /** Feed-forward width of the Transformer layer. */
  dFF: number;
  /** State size N of Mamba. */
  dState: number;
  /** Expansion E: D_inner = E d_model. */
  expand: number;
  dConv: number;
  dtRank: number;
  /** How many Mamba blocks stand against one Transformer layer. */
  mambaBlocks: number;
  bytesPerNumber: number;
}

export function checkDimensions(d: Dimensions) {
  for (const [name, v] of Object.entries(d))
    assert(
      Number.isInteger(v) && v >= 1,
      `${name} must be a whole number of at least 1 (got ${v}).`,
    );
  const error = headSplitError(d.dModel, d.heads);
  assert(error === null, error ?? '');
}

export const innerWidth = (d: Dimensions) => d.expand * d.dModel;
/** The reference default for dt_rank. */
export const autoDtRank = (dModel: number) => Math.ceil(dModel / 16);

export interface Part {
  id: string;
  label: string;
  /** In words and symbols, per token unless stated. */
  formula: string;
  count: number;
}

const sum = (xs: readonly { count: number }[]) => xs.reduce((s, x) => s + x.count, 0);

/** Multiply-adds of one Mamba block for one token, the same in mambaForward and mambaStep. */
export function mambaTokenParts(d: Dimensions): Part[] {
  const D = innerWidth(d);
  const { dModel, dState: N, dConv: K, dtRank: r } = d;
  return [
    { id: 'in', label: 'Input projection', formula: 'd × 2D', count: 2 * dModel * D },
    { id: 'conv', label: 'Causal convolution', formula: 'D × d_conv', count: D * K },
    {
      id: 'xproj',
      label: 'Projection to Δ, B, C',
      formula: 'D × (r + 2N)',
      count: D * (r + 2 * N),
    },
    { id: 'dtproj', label: 'Step-size projection', formula: 'r × D', count: r * D },
    { id: 'scan', label: 'Selective scan', formula: '5 × D × N', count: 5 * D * N },
    { id: 'skip', label: 'Skip term and gate', formula: '2 × D', count: 2 * D },
    { id: 'out', label: 'Output projection', formula: 'D × d', count: D * dModel },
  ];
}

/**
 * Multiply-adds for the whole batch. 'training' is one pass over all L positions at once, with every
 * one of the L × L scores. 'inference' is L steps, one token at a time, with a key-value cache.
 */
export function transformerWork(d: Dimensions, mode: Mode): { parts: Part[]; total: number } {
  checkDimensions(d);
  const { length: L, batch: B, dModel, heads, dFF } = d;
  const headWidth = dModel / heads;
  const ffn = {
    id: 'ffn',
    label: 'Feed-forward network',
    formula: '2 × L × d × d_ff',
    count: B * ffnMultiplyAdds({ n: L, dModel, dFF }),
  };
  const projections = {
    id: 'projections',
    label: 'Q, K, V and output projections',
    formula: '4 × L × d²',
    count: 0,
  };
  let attention: Part;
  if (mode === 'training') {
    const a = attentionMultiplyAdds({ n: L, dModel, heads, headWidth });
    projections.count = B * a.projections;
    attention = {
      id: 'scores',
      label: 'Scores and weighted sums',
      formula: '2 × L² × d',
      count: B * (a.scores + a.weightedValues),
    };
  } else {
    // decodeStepCount(t) has 2 t d for attention; the sum over t = 1..L is L (L + 1) d.
    const first = decodeStepCount(1, dModel, true);
    projections.count = B * L * (first.projection + first.output);
    attention = {
      id: 'scores',
      label: 'Scores and weighted sums',
      formula: 'L × (L + 1) × d',
      count: B * L * (L + 1) * dModel,
    };
  }
  const parts = [projections, attention, ffn];
  return { parts, total: sum(parts) };
}

/** Both modes do the same arithmetic per token: the scan is already one step per position. */
export function mambaWork(d: Dimensions): { parts: Part[]; total: number } {
  checkDimensions(d);
  const times = d.mambaBlocks * d.batch * d.length;
  const parts = mambaTokenParts(d).map((p) => ({ ...p, count: p.count * times }));
  return { parts, total: sum(parts) };
}

/** Work for the L-th token alone, one sequence, during generation. */
export function lastTokenWork(d: Dimensions) {
  checkDimensions(d);
  return {
    transformer:
      decodeStepCount(d.length, d.dModel, true).total +
      ffnMultiplyAdds({ n: 1, dModel: d.dModel, dFF: d.dFF }),
    mamba: d.mambaBlocks * sum(mambaTokenParts(d)),
  };
}

export interface MemoryItem {
  label: string;
  /** Numbers per sequence, as symbols. */
  formula: string;
  /** For the whole batch. */
  count: number;
  /** Optimised kernels recompute this instead of holding it. */
  recomputable?: boolean;
}

export interface Memory {
  items: MemoryItem[];
  numbers: number;
  bytes: number;
}

const memory = (items: MemoryItem[], bytesPerNumber: number): Memory => ({
  items,
  numbers: sum(items),
  bytes: sum(items) * bytesPerNumber,
});

/** What generation holds between two tokens, after L tokens. */
export function keptAtInference(d: Dimensions): { transformer: Memory; mamba: Memory } {
  checkDimensions(d);
  const { length: L, batch: B, dModel, heads, dState: N, dConv: K, mambaBlocks } = d;
  const D = innerWidth(d);
  const cache = kvCacheBytes({
    batch: B,
    layers: 1,
    heads,
    n: L,
    headWidth: dModel / heads,
    bytesPerNumber: 1,
  });
  return {
    transformer: memory(
      [{ label: 'Keys and values (KV cache)', formula: '2 × L × d', count: cache }],
      d.bytesPerNumber,
    ),
    mamba: memory(
      [
        { label: 'Scan state', formula: 'blocks × D × N', count: B * mambaBlocks * D * N },
        {
          label: 'Convolution inputs',
          formula: 'blocks × D × d_conv',
          count: B * mambaBlocks * D * K,
        },
      ],
      d.bytesPerNumber,
    ),
  };
}

/**
 * The main intermediate results of one training forward pass. A simplified list: a real framework
 * also holds normalisation and residual buffers, and decides what to recompute.
 */
export function heldInTraining(
  d: Dimensions,
  keepRecomputable: boolean,
): { transformer: Memory; mamba: Memory } {
  checkDimensions(d);
  const { length: L, batch: B, dModel, heads, dFF, dState: N, mambaBlocks } = d;
  const D = innerWidth(d);
  const item = (
    label: string,
    formula: string,
    perSequence: number,
    recomputable = false,
  ): MemoryItem => ({ label, formula, count: B * perSequence, recomputable });
  const m = (label: string, formula: string, perBlockToken: number, recomputable = false) =>
    item(label, formula, mambaBlocks * L * perBlockToken, recomputable);
  const keep = (xs: MemoryItem[]) => xs.filter((x) => keepRecomputable || !x.recomputable);
  return {
    transformer: memory(
      keep([
        item('Queries, keys, values', '3 × L × d', 3 * L * dModel),
        item('Score matrices', 'heads × L²', heads * L * L, true),
        item('Attention heads, joined', 'L × d', L * dModel),
        item('Attention output', 'L × d', L * dModel),
        item('Feed-forward hidden layer', 'L × d_ff', L * dFF),
        item('Feed-forward output', 'L × d', L * dModel),
      ]),
      d.bytesPerNumber,
    ),
    mamba: memory(
      keep([
        m('Projected input, both branches', 'blocks × L × 2D', 2 * D),
        m('Convolved and activated input', 'blocks × L × D', D, true),
        m('Δ, B and C', 'blocks × L × (D + 2N)', D + 2 * N),
        m('States at every position', 'blocks × L × D × N', D * N, true),
        m('Scan output', 'blocks × L × D', D),
        m('Block output', 'blocks × L × d', dModel),
      ]),
      d.bytesPerNumber,
    ),
  };
}

/** Weights of one Transformer layer (without LayerNorm) and of the Mamba blocks. */
export function parameterCounts(d: Dimensions) {
  checkDimensions(d);
  const { dModel, dFF, dState: N, dConv: K, dtRank: r, mambaBlocks } = d;
  const D = innerWidth(d);
  const block = 2 * D * dModel + D * K + D + (r + 2 * N) * D + D * r + D + D * N + D + dModel * D;
  return {
    transformer: 4 * dModel * dModel + ffnParameterCount(dModel, dFF, 'relu'),
    mamba: mambaBlocks * block,
  };
}

export interface Totals {
  transformer: number;
  mamba: number;
}

/** The one number each curve plots: multiply-adds, or bytes. */
export function totals(
  d: Dimensions,
  mode: Mode,
  metric: Metric,
  keepRecomputable = false,
): Totals {
  if (metric === 'work')
    return { transformer: transformerWork(d, mode).total, mamba: mambaWork(d).total };
  const m = mode === 'inference' ? keptAtInference(d) : heldInTraining(d, keepRecomputable);
  return { transformer: m.transformer.bytes, mamba: m.mamba.bytes };
}

export interface CurvePoint extends Totals {
  length: number;
}

export const scalingCurve = (
  d: Dimensions,
  mode: Mode,
  metric: Metric,
  lengths: readonly number[],
  keepRecomputable = false,
): CurvePoint[] =>
  lengths.map((length) => ({
    length,
    ...totals({ ...d, length }, mode, metric, keepRecomputable),
  }));

/** Whole lengths from 1 to max, about evenly spaced on a logarithmic axis. */
export function logLengths(max: number, points = 60): number[] {
  const all = range(points + 1).map((i) => Math.round(max ** (i / points)));
  return [...new Set(all)];
}

export const CROSSOVER_LIMIT = 2 ** 30;

/**
 * The shortest sequence for which the Transformer count is the larger one, or null if there is none up
 * to CROSSOVER_LIMIT. The difference is a L² + b L − c with a ≥ 0, so it changes sign at most once
 * from negative to positive, and bisection finds that place. It holds only for these assumptions.
 */
export function crossoverLength(
  d: Dimensions,
  mode: Mode,
  metric: Metric,
  keepRecomputable = false,
): number | null {
  const above = (length: number) => {
    const t = totals({ ...d, length }, mode, metric, keepRecomputable);
    return t.transformer > t.mamba;
  };
  if (!above(CROSSOVER_LIMIT)) return null;
  let low = 0;
  let high = CROSSOVER_LIMIT;
  while (high - low > 1) {
    const mid = Math.floor((low + high) / 2);
    if (above(mid)) high = mid;
    else low = mid;
  }
  return high;
}

/** Slope of log(count) against log(L) between two lengths: 1 is linear, 2 is quadratic. */
export function scalingExponent(f: (length: number) => number, from: number, to: number) {
  return Math.log(f(to) / f(from)) / Math.log(to / from);
}

/** Every convention behind the counts, for the interface to list. */
export function assumptions(d: Dimensions, mode: Mode, keepRecomputable: boolean): string[] {
  return [
    `One Transformer layer (causal self-attention and a feed-forward network of width ${d.dFF}) against ${d.mambaBlocks} Mamba ${d.mambaBlocks === 1 ? 'block' : 'blocks'}.`,
    `Width d = ${d.dModel} for both, ${d.heads} ${d.heads === 1 ? 'head' : 'heads'} of width ${d.dModel / d.heads}; D = E × d = ${innerWidth(d)}, N = ${d.dState}, d_conv = ${d.dConv}, r = dt_rank = ${d.dtRank}.`,
    'Work counts multiply-adds of weight matrices, filters, scores and the scan. Bias additions, softmax, exp, softplus, SiLU, ReLU and normalisation are not counted.',
    'Five multiply-adds per state entry and position: two to discretise, two to update, one to read out.',
    mode === 'inference'
      ? 'Inference: tokens arrive one at a time. The Transformer keeps a key-value cache; Mamba keeps its state and the last d_conv convolution inputs.'
      : 'Training: one forward pass over all positions. The Transformer computes all L × L scores and masks the later ones, as the dense code on this site does. The backward pass is not counted.',
    mode === 'inference'
      ? 'Memory is what is held between two tokens. Weights and short-lived working buffers are left out.'
      : keepRecomputable
        ? 'Memory counts every listed intermediate, including those that optimised kernels recompute.'
        : 'Memory leaves out what optimised kernels recompute: score matrices (FlashAttention) and the expanded states of the scan.',
    ...(mode === 'training'
      ? [
          'The list of intermediates is simplified. Real kernels recompute more: Gu and Dao (appendix D) report that two Mamba layers need about the same activation memory as an attention layer and an MLP layer.',
        ]
      : []),
    `${d.bytesPerNumber} ${d.bytesPerNumber === 1 ? 'byte' : 'bytes'} per number; batch of ${d.batch}.`,
  ];
}
