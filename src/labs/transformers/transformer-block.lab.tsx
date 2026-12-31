import { useMemo, useState } from 'react';
import { PlaybackControls, Segmented, SeedControl, Select, Toggle } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import {
  layerNormEquation,
  postNormEquation,
  preNormEquation,
} from '@/content/equations/transformer';
import type { Role } from '@/content/types';
import { causalMask } from '@/engine/attention';
import { createRng, range } from '@/engine/core';
import { shapeOf } from '@/engine/linear-algebra';
import {
  initBlock,
  swigluWidth,
  transformerBlock,
  type BlockTrace,
  type FfnKind,
  type NormPlacement,
} from '@/engine/transformer';
import { bool, choice, defineConfig, seed } from '@/lib/config';
import { fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { defineLab, type LabProps } from '../types';
import { BlockDiagram } from './block/BlockDiagram';
import { names, NamedMatrix } from './block/common';

const TOKENS = ['the', 'cat', 'sat', 'down'];
const WIDTH = 8;
const DFF = 16;

interface Config {
  norm: NormPlacement;
  ffn: FfnKind;
  heads: '1' | '2' | '4' | '8';
  causal: boolean;
  seed: number;
}
const config = defineConfig<Config>({
  norm: choice(['pre', 'post'], 'pre'),
  ffn: choice(['relu', 'gelu', 'swiglu'], 'gelu'),
  heads: choice(['1', '2', '4', '8'], '2'),
  causal: bool(true),
  seed: seed(4),
});

interface Stage {
  id: string;
  label: string;
  role: Role;
  what: string;
  output: number[][];
}

function stagesOf(t: BlockTrace): Stage[] {
  const pre = t.placement === 'pre';
  const norm = (n: 1 | 2): Stage => {
    const s = n === 1 ? t.attention : t.ffn;
    return {
      id: `norm${n}`,
      label: `LayerNorm ${n}`,
      role: 'hidden',
      what: pre
        ? `Normalizes a copy of the residual stream before ${n === 1 ? 'attention' : 'the feed-forward network'} reads it. The stream itself is not changed.`
        : 'Normalizes the sum, and the result becomes the new residual stream.',
      output: s.norm.output,
    };
  };
  const add = (n: 1 | 2): Stage => ({
    id: `add${n}`,
    label: `Add: residual ${n}`,
    role: n === 2 && pre ? 'output' : 'hidden',
    what: `Adds the ${n === 1 ? 'attention' : 'feed-forward'} output to what arrived on the residual path, number by number.`,
    output: (n === 1 ? t.attention : t.ffn).sum,
  });
  const input: Stage = {
    id: 'input',
    label: 'Input',
    role: 'input',
    what: 'Four token vectors of width 8, standing in for embeddings plus positions.',
    output: t.input,
  };
  const attention: Stage = {
    id: 'attention',
    label: 'Multi-head attention',
    role: 'hidden',
    what: 'Each position takes a weighted average of values from the positions it may see. This is the only stage that mixes positions.',
    output: t.attention.added,
  };
  const ffn: Stage = {
    id: 'ffn',
    label: 'Feed-forward',
    role: 'hidden',
    what: 'The same small network applied to each position on its own.',
    output: t.ffn.added,
  };
  if (pre) return [input, norm(1), attention, add(1), norm(2), ffn, add(2)];
  const last: Stage = { ...norm(2), role: 'output' };
  return [input, attention, add(1), norm(1), ffn, add(2), last];
}

/** Which node each skip connection copies from, and which Add node it feeds. */
const RESIDUALS: Record<NormPlacement, [number, number][]> = {
  pre: [
    [0, 3],
    [3, 6],
  ],
  post: [
    [0, 2],
    [3, 5],
  ],
};

const length = (row: readonly number[]) => Math.hypot(...row);

function TransformerBlockLab({ config: c, set }: LabProps<Config>) {
  const trace = useMemo(() => {
    const rng = createRng(c.seed + 99);
    const x = TOKENS.map(() => range(WIDTH).map(() => Math.round(rng.normal() * 100) / 100));
    const params = initBlock(WIDTH, c.ffn === 'swiglu' ? swigluWidth(DFF) : DFF, c.ffn, c.seed);
    return transformerBlock(x, params, {
      norm: c.norm,
      heads: Number(c.heads),
      mask: c.causal ? causalMask(TOKENS.length) : undefined,
    });
  }, [c]);
  const stages = useMemo(() => stagesOf(trace), [trace]);
  const playback = usePlayback(stages.length, { stepMs: 1600 });
  const stage = stages[playback.index]!;
  const [activeOp, setActiveOp] = useActiveOp();
  const [token, setToken] = useState('1');
  const row = Number(token);

  const select = (i: number) => {
    playback.seek(i);
    setActiveOp(stages[i]?.id ?? null);
  };

  usePublish(
    useMemo(() => {
      const tensor = (s: Stage): NamedTensor => ({
        id: s.id,
        name: s.label,
        shape: shapeOf(s.output),
        axes: ['position', 'feature'],
        data: s.output.flat(),
        role: s.role,
        operationId: s.id,
        rowLabels: TOKENS,
        note: s.what,
      });
      const shape = `[${TOKENS.length}, ${WIDTH}]`;
      return {
        symbols: { x: shape, y: shape, h: shape },
        tensors: [tensor(stages[0]!), tensor(stage)].filter(
          (t, i, all) => i === 0 || t.id !== all[0]!.id,
        ),
      };
    }, [stages, stage]),
  );

  const features = names('f', WIDTH);
  const matrix = (name: string, data: number[][], role: Role = 'hidden', text?: string) => (
    <NamedMatrix
      name={name}
      data={data}
      role={role}
      rowLabels={TOKENS}
      colLabels={names('f', data[0]?.length ?? 0)}
      text={text}
    />
  );

  const details = () => {
    if (stage.id === 'input') return matrix('Input x', stage.output, 'input');
    if (stage.id === 'norm1' || stage.id === 'norm2') {
      const s = stage.id === 'norm1' ? trace.attention : trace.ffn;
      return (
        <>
          {matrix('LayerNorm input', c.norm === 'pre' ? s.input : s.sum)}
          <NamedMatrix
            name="Statistics of each row"
            data={s.norm.mean.map((m, i) => [m, s.norm.std[i]!])}
            rowLabels={TOKENS}
            colLabels={['mean', 'std']}
            text="std is the square root of the variance plus ε."
          />
          {matrix('LayerNorm output', s.norm.output, stage.role)}
        </>
      );
    }
    if (stage.id === 'attention') {
      const a = trace.attention;
      return (
        <>
          {matrix('Attention input', a.sublayerInput)}
          <div className="flex flex-wrap gap-4">
            {a.detail.heads.map((h, i) => (
              <div key={i} className="max-w-full min-w-0">
                <p className="text-sm font-semibold">
                  Head {i + 1} weights, [{TOKENS.length}, {TOKENS.length}]
                </p>
                <MatrixGrid
                  label={`Head ${i + 1} weights`}
                  data={h.weights}
                  rowLabels={TOKENS}
                  colLabels={TOKENS}
                  domain={1}
                />
              </div>
            ))}
          </div>
          {matrix('Attention output', a.added)}
        </>
      );
    }
    if (stage.id === 'ffn') {
      const f = trace.ffn;
      return (
        <>
          {matrix('Feed-forward input', f.sublayerInput)}
          {matrix(
            c.ffn === 'swiglu' ? 'Hidden layer after the gate' : 'Hidden layer after activation',
            f.detail.hidden,
          )}
          {matrix('Feed-forward output', f.added)}
        </>
      );
    }
    const s = stage.id === 'add1' ? trace.attention : trace.ffn;
    return (
      <>
        {matrix('Residual path', s.input, 'hidden', 'Arrives unchanged along the skip line.')}
        {matrix('Added by the sublayer', s.added)}
        {matrix('Sum', s.sum, stage.role)}
      </>
    );
  };

  const lengths: { label: string; stream: number; added?: number }[] = [
    { label: 'Input', stream: length(trace.input[row]!) },
    ...[trace.attention, trace.ffn].flatMap((s, i) => {
      const sum = {
        label: `After residual ${i + 1}`,
        stream: length(s.sum[row]!),
        added: length(s.added[row]!),
      };
      return c.norm === 'pre'
        ? [sum]
        : [sum, { label: `After LayerNorm ${i + 1}`, stream: length(s.output[row]!) }];
    }),
  ];
  const longest = Math.max(...lengths.map((l) => Math.max(l.stream, l.added ?? 0)));
  const bar = (v: number, className: string) => (
    <span className="flex items-center gap-2">
      <span
        aria-hidden
        className={className}
        style={{ width: `${(v / longest) * 6}rem`, height: '0.75rem' }}
      />
      <span className="font-mono tabular-nums">{fmt(v, 2)}</span>
    </span>
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <Segmented
          label="Normalization"
          value={c.norm}
          options={[
            { value: 'pre', label: 'Pre-LayerNorm' },
            { value: 'post', label: 'Post-LayerNorm' },
          ]}
          onChange={(norm) => set({ norm })}
        />
        <Select
          label="Feed-forward type"
          value={c.ffn}
          options={[
            { value: 'relu', label: 'ReLU' },
            { value: 'gelu', label: 'GELU' },
            { value: 'swiglu', label: 'SwiGLU' },
          ]}
          onChange={(ffn) => set({ ffn })}
        />
        <Select
          label="Heads"
          value={c.heads}
          options={(['1', '2', '4', '8'] as const).map((h) => ({ value: h, label: h }))}
          onChange={(heads) => set({ heads })}
        />
        <Toggle label="Causal mask" checked={c.causal} onChange={(causal) => set({ causal })} />
        <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
      </div>
      <p className="max-w-[72ch] text-sm">
        {c.norm === 'pre' ? (
          <>
            This example uses <strong>pre-LayerNorm</strong>, the ordering in GPT-2: each sublayer
            reads a normalized copy and adds its result to an unnormalized stream. Stacks built this
            way add one more LayerNorm after the last block, not shown here.
          </>
        ) : (
          <>
            This example uses <strong>post-LayerNorm</strong>, the ordering of the original 2017
            Transformer and BERT: the sum of the stream and the sublayer is normalized.
          </>
        )}{' '}
        Neither ordering is universal.
      </p>
      <PlaybackControls
        playback={playback}
        unit="Stage"
        describe={() => `${stage.label}. ${stage.what}`}
      />
      <div className="grid items-start gap-6 @2xl:grid-cols-[300px_minmax(0,1fr)]">
        <BlockDiagram
          nodes={stages}
          residuals={RESIDUALS[c.norm]}
          current={playback.index}
          activeOp={activeOp}
          onSelect={select}
        />
        <section aria-label="Selected stage" className="min-w-0 space-y-3">
          <p className="text-base font-semibold">{stage.label}</p>
          <p className="text-sm">
            Output shape{' '}
            <span className="font-mono">
              [{stage.output.length}, {features.length}]
            </span>
            <span className="text-muted">, positions by width</span>
          </p>
          {details()}
        </section>
      </div>
      <section aria-label="Residual stream lengths" className="space-y-2 border-t border-line pt-4">
        <Segmented
          label="Length of the vector at position"
          value={token}
          options={TOKENS.map((t, i) => ({ value: String(i), label: t }))}
          onChange={setToken}
        />
        <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Vector lengths">
          <table className="text-sm">
            <caption className="sr-only">Length of the residual stream at each step</caption>
            <thead className="text-muted">
              <tr>
                {['Point in the block', 'Stream length', 'Length added'].map((h) => (
                  <th key={h} scope="col" className="py-1 pr-4 text-left font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {lengths.map((l) => (
                <tr key={l.label} className="border-t border-line">
                  <th scope="row" className="py-1 pr-4 text-left font-normal">
                    {l.label}
                  </th>
                  <td className="py-1 pr-4">{bar(l.stream, 'bg-hidden')}</td>
                  <td className="py-1">
                    {l.added === undefined ? (
                      <span className="text-muted">nothing</span>
                    ) : (
                      bar(l.added, 'border border-text')
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'transformer-block',
  title: 'Inside one Transformer block',
  summary:
    'Follow four token vectors through attention, the feed-forward network and both residual paths.',
  config,
  Component: TransformerBlockLab,
  presets: [
    { id: 'pre', label: 'Pre-LayerNorm (GPT-2 order)', config: { norm: 'pre' } },
    { id: 'post', label: 'Post-LayerNorm (2017 order)', config: { norm: 'post', ffn: 'relu' } },
    { id: 'swiglu', label: 'SwiGLU', config: { norm: 'pre', ffn: 'swiglu' } },
  ],
  equations: [preNormEquation, postNormEquation, layerNormEquation],
  code: [
    {
      language: 'steps',
      code: `
Start with one row per position  #@input
Self-attention mixes information between positions  #@attention
Add the attention output to the residual path  #@add1
LayerNorm (before attention in pre-norm, after the add in post-norm)  #@norm1
Feed-forward network on each position separately  #@ffn
Add the feed-forward output to the residual path  #@add2
Second LayerNorm, placed the same way as the first  #@norm2`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
n, d, d_ff = 4, 8, 16
x = rng.normal(size=(n, d))  #@input
W_q, W_k, W_v, W_o = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
W1, W2 = rng.normal(size=(d, d_ff)) / np.sqrt(d), rng.normal(size=(d_ff, d)) / np.sqrt(d_ff)
causal = np.triu(np.full((n, n), -np.inf), k=1)

def layer_norm(h, gain=1.0, bias=0.0, eps=1e-5):
    mu = h.mean(-1, keepdims=True)
    return gain * (h - mu) / np.sqrt(h.var(-1, keepdims=True) + eps) + bias

def attention(h, heads=2):
    q, k, v = h @ W_q, h @ W_k, h @ W_v
    outs = []
    for qh, kh, vh in zip(*(np.split(m, heads, axis=-1) for m in (q, k, v))):
        s = qh @ kh.T / np.sqrt(qh.shape[-1]) + causal
        w = np.exp(s - s.max(-1, keepdims=True))
        outs.append(w / w.sum(-1, keepdims=True) @ vh)
    return np.concatenate(outs, axis=-1) @ W_o

def ffn(h):
    return np.maximum(h @ W1, 0) @ W2  # biases are zero here

# Pre-LayerNorm
h = x + attention(layer_norm(x))  #@norm1
h = h + ffn(layer_norm(h))  #@norm2
pre = h

# Post-LayerNorm
a = attention(x)  #@attention
h = layer_norm(x + a)  #@add1
f = ffn(h)  #@ffn
post = layer_norm(h + f)  #@add2

assert pre.shape == post.shape == (n, d)
assert np.allclose(post.mean(-1), 0)`,
    },
  ],
  simplifications: [
    'The weights are random and untrained, so the numbers show how the block computes, not anything learned.',
    'Dropout is left out, and attention projections have no bias.',
    'Width is 8, four positions, and the feed-forward hidden width is 16 (11 for SwiGLU).',
  ],
});
