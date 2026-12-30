import { useMemo, useState, type ReactNode } from 'react';
import { Link } from 'react-router';
import { NumberInput, Segmented, Select, Toggle } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Callout } from '@/components/ui/misc';
import { getTopic } from '@/content';
import { decoderStackEquation } from '@/content/equations/transformer';
import { headSplitError } from '@/engine/attention';
import {
  transformerParameterCounts,
  type FfnKind,
  type ModelConfig,
  type NormPlacement,
  type ParameterCounts,
  type PositionKind,
  type TransformerMode,
} from '@/engine/transformer';
import { bool, choice, defineConfig, num } from '@/lib/config';
import { cx, fmtInt } from '@/lib/format';
import { useWidth } from '@/lib/hooks';
import { defineLab, type LabProps } from '../types';
import { COUNT_LABELS, describeParts, type Part, type Side } from './block/architecture';

const LAYERS = ['1', '2', '6', '12', '24', '48', '96'] as const;
const WIDTHS = ['64', '256', '512', '768', '1024', '4096'] as const;
const HEADS = ['1', '4', '8', '12', '16', '32'] as const;
const HIDDEN = ['256', '1024', '2048', '3072', '4096', '11008', '16384'] as const;

interface Config {
  mode: TransformerMode;
  layers: (typeof LAYERS)[number];
  width: (typeof WIDTHS)[number];
  heads: (typeof HEADS)[number];
  hidden: (typeof HIDDEN)[number];
  vocab: number;
  sourceLength: number;
  targetLength: number;
  maxLength: number;
  ffn: FfnKind;
  norm: NormPlacement;
  positions: PositionKind;
  tied: boolean;
}

const config = defineConfig<Config>({
  mode: choice(['decoder', 'encoder', 'encoder-decoder'], 'decoder'),
  layers: choice(LAYERS, '6'),
  width: choice(WIDTHS, '512'),
  heads: choice(HEADS, '8'),
  hidden: choice(HIDDEN, '2048'),
  vocab: num(32000, { min: 2, max: 500_000, integer: true }),
  sourceLength: num(12, { min: 1, max: 100_000, integer: true }),
  targetLength: num(10, { min: 1, max: 100_000, integer: true }),
  maxLength: num(1024, { min: 1, max: 100_000, integer: true }),
  ffn: choice(['relu', 'gelu', 'swiglu'], 'gelu'),
  norm: choice(['pre', 'post'], 'pre'),
  positions: choice(['sinusoidal', 'learned'], 'learned'),
  tied: bool(true),
});

const modelOf = (c: Config): ModelConfig => ({
  mode: c.mode,
  vocabSize: c.vocab,
  dModel: Number(c.width),
  heads: Number(c.heads),
  layers: Number(c.layers),
  dff: Number(c.hidden),
  ffn: c.ffn,
  norm: c.norm,
  positions: c.positions,
  maxLength: c.maxLength,
  tieWeights: c.tied,
  seed: 0,
});

/** Exact below a million, then rounded with the exact figure alongside. */
const big = (n: number) =>
  n >= 1e9
    ? `${(n / 1e9).toFixed(2)} billion`
    : n >= 1e6
      ? `${(n / 1e6).toFixed(1)} million`
      : fmtInt(n);

function Details({ part }: { part: Part }) {
  const topic = getTopic(part.lesson);
  const rows: [string, ReactNode][] = [
    ['Goes in', part.input],
    ['Comes out', part.output],
    ['Mask', part.mask],
    ['Parameters', part.params === 0 ? 'none' : `${fmtInt(part.params)} across all its copies`],
  ];
  return (
    <section
      aria-label="Selected component"
      className="space-y-2 rounded-md border border-line-strong bg-bg p-3 text-sm"
    >
      <p className="text-base font-semibold">{part.label}</p>
      <p>{part.what}</p>
      <dl className="space-y-1">
        {rows.map(([term, value]) => (
          <div key={term}>
            <dt className="inline font-medium">{term}: </dt>
            <dd className="inline break-words">{value}</dd>
          </div>
        ))}
      </dl>
      {topic?.minutes !== undefined && (
        <p>
          <Link className="underline underline-offset-4" to={`/learn/${part.lesson}`}>
            Read the lesson: {topic.title}
          </Link>
        </p>
      )}
    </section>
  );
}

function ArchitectureExplorer({ config: c, set }: LabProps<Config>) {
  const model = useMemo(() => modelOf(c), [c]);
  const splitError = headSplitError(model.dModel, model.heads);
  const counts = useMemo(
    () => (splitError ? null : transformerParameterCounts(model)),
    [model, splitError],
  );
  const parts = useMemo(
    () => (counts ? describeParts(model, counts, c) : null),
    [model, counts, c],
  );
  const [selected, setSelected] = useState('decoder-attention');
  const [activeOp, setActiveOp] = useActiveOp();
  const [ref, width] = useWidth<HTMLDivElement>();
  const narrow = width < 620;
  const current = parts?.get(selected) ?? parts?.values().next().value;

  usePublish(
    useMemo(
      () => ({
        symbols: {
          h0: `[${c.targetLength}, ${c.width}]`,
          e: `[${c.vocab}, ${c.width}]`,
          p: `[${c.targetLength}, ${c.width}]`,
          o: `[${c.width}, ${c.vocab}]`,
          pr: `[${c.targetLength}, ${c.vocab}]`,
        },
      }),
      [c],
    ),
  );

  const select = (part: Part) => {
    setSelected(part.id);
    setActiveOp(part.op);
  };
  const node = (id: string) => {
    const part = parts?.get(id);
    if (!part) return null;
    const on = part.id === current?.id;
    return (
      <div key={id} className="space-y-1.5">
        <button
          type="button"
          aria-pressed={on}
          onClick={() => select(part)}
          className={cx(
            'min-h-10 w-full rounded-md border bg-surface px-2 py-1 text-sm hover:border-text',
            on ? 'border-2 border-text bg-raised font-medium' : 'border-line-strong',
            activeOp === part.op && !on && 'border-text border-dashed',
          )}
        >
          {part.label}
        </button>
        {narrow && on && <Details part={part} />}
      </div>
    );
  };

  /** A sublayer with its skip connection drawn as a bracket around it. */
  const sublayer = (normId: string, opId: string, addId: string) => {
    const pre = c.norm === 'pre';
    return (
      <div className="space-y-1.5">
        <div className="flex gap-1.5">
          <div
            aria-hidden
            title="residual connection"
            className="my-1 w-3 shrink-0 rounded-l-md border-y-2 border-l-2 border-hidden"
          />
          <div className="min-w-0 flex-1 space-y-1.5">
            {pre && node(normId)}
            {node(opId)}
            {node(addId)}
          </div>
        </div>
        {!pre && <div className="pl-[1.125rem]">{node(normId)}</div>}
      </div>
    );
  };

  const stack = (side: Side) => {
    const enc = side === 'encoder';
    return (
      <div className="min-w-0 space-y-2" role="group" aria-label={enc ? 'Encoder' : 'Decoder'}>
        <p className="text-base font-semibold">{enc ? 'Encoder' : 'Decoder'}</p>
        {node(`${side}-tokens`)}
        {node(`${side}-embed`)}
        {node(`${side}-position`)}
        <div className="space-y-3 rounded-lg border border-dashed border-line-strong p-2">
          <p className="text-sm text-muted">
            Block, repeated {c.layers} {c.layers === '1' ? 'time' : 'times'}
          </p>
          {sublayer(`${side}-norm1`, `${side}-attention`, `${side}-add1`)}
          {!enc && c.mode === 'encoder-decoder' && (
            <>
              <p className="text-sm text-muted">Encoder output enters here as keys and values.</p>
              {sublayer('cross-norm', 'cross-attention', 'cross-add')}
            </>
          )}
          {sublayer(`${side}-norm2`, `${side}-ffn`, `${side}-add2`)}
        </div>
        {node(`${side}-final`)}
        {(!enc || c.mode === 'encoder') && (
          <>
            {node('projection')}
            {node('softmax')}
          </>
        )}
      </div>
    );
  };

  const largest = counts ? Math.max(...COUNT_LABELS.map(([k]) => counts[k])) : 1;
  const countRows = (all: ParameterCounts) =>
    COUNT_LABELS.filter(([k]) => all[k] > 0 || k === 'outputProjection');
  const number = (
    label: string,
    key: 'vocab' | 'sourceLength' | 'targetLength' | 'maxLength',
    min: number,
    max: number,
  ) => (
    <NumberInput
      label={label}
      value={c[key]}
      min={min}
      max={max}
      integer
      onChange={(v) => set({ [key]: v })}
    />
  );
  const list = <T extends string>(
    label: string,
    value: T,
    options: readonly T[],
    onChange: (v: T) => void,
  ) => (
    <Select
      label={label}
      value={value}
      options={options.map((o) => ({ value: o, label: o }))}
      onChange={onChange}
    />
  );

  return (
    <div className="space-y-5" ref={ref}>
      <Segmented
        label="Architecture"
        value={c.mode}
        options={[
          { value: 'decoder', label: 'Decoder-only' },
          { value: 'encoder', label: 'Encoder-only' },
          { value: 'encoder-decoder', label: 'Encoder-decoder' },
        ]}
        onChange={(mode) => set({ mode })}
      />
      <p className="max-w-[72ch] text-sm">
        Not every modern Transformer has both an encoder and a decoder. GPT-2 is decoder-only, BERT
        is encoder-only, and the original 2017 Transformer is an encoder-decoder.
      </p>
      <div className="grid grid-cols-2 items-end gap-3 @lg:grid-cols-3 @3xl:grid-cols-4">
        {list('Layers per stack', c.layers, LAYERS, (layers) => set({ layers }))}
        {list('Width d_model', c.width, WIDTHS, (w) => set({ width: w }))}
        {list('Heads', c.heads, HEADS, (heads) => set({ heads }))}
        {list('Hidden width d_ff', c.hidden, HIDDEN, (hidden) => set({ hidden }))}
        {number('Vocabulary size', 'vocab', 2, 500_000)}
        {c.mode !== 'decoder' && number('Source length', 'sourceLength', 1, 100_000)}
        {c.mode !== 'encoder' && number('Target length', 'targetLength', 1, 100_000)}
        {c.positions === 'learned' && number('Position table rows', 'maxLength', 1, 100_000)}
        <Select
          label="Feed-forward"
          value={c.ffn}
          options={[
            { value: 'relu', label: 'ReLU' },
            { value: 'gelu', label: 'GELU' },
            { value: 'swiglu', label: 'SwiGLU' },
          ]}
          onChange={(ffn) => set({ ffn })}
        />
        <Select
          label="LayerNorm placement"
          value={c.norm}
          options={[
            { value: 'pre', label: 'Pre-norm' },
            { value: 'post', label: 'Post-norm' },
          ]}
          onChange={(norm) => set({ norm })}
        />
        <Select
          label="Positions"
          value={c.positions}
          options={[
            { value: 'learned', label: 'Learned' },
            { value: 'sinusoidal', label: 'Sinusoidal' },
          ]}
          onChange={(positions) => set({ positions })}
        />
        <Toggle
          label="Tie output to embedding"
          checked={c.tied}
          onChange={(tied) => set({ tied })}
        />
      </div>
      {c.positions === 'learned' &&
        Math.max(
          c.mode === 'decoder' ? 0 : c.sourceLength,
          c.mode === 'encoder' ? 0 : c.targetLength,
        ) > c.maxLength && (
          <Callout tone="warning" title="Sequence longer than the position table">
            <p>A learned table has no row for positions beyond {c.maxLength}.</p>
          </Callout>
        )}
      {splitError || !counts || !current ? (
        <Callout tone="error" title="These sizes do not fit together">
          <p>{splitError} Choose another width or head count.</p>
        </Callout>
      ) : (
        <>
          <div
            className={cx('grid items-start gap-5', !narrow && 'grid-cols-[minmax(0,1fr)_17rem]')}
          >
            <div
              className={cx(
                'grid items-start gap-4',
                c.mode === 'encoder-decoder' && !narrow && 'grid-cols-2',
                c.mode !== 'encoder-decoder' && 'w-full max-w-sm justify-self-center',
              )}
            >
              {c.mode !== 'decoder' && stack('encoder')}
              {c.mode !== 'encoder' && stack('decoder')}
            </div>
            {!narrow && (
              <div className="sticky top-20">
                <Details part={current} />
              </div>
            )}
          </div>
          <div className="space-y-2 border-t border-line pt-4">
            <p className="text-sm" aria-live="polite">
              Total parameters: <strong className="font-mono">{fmtInt(counts.total)}</strong>
              {counts.total >= 1e6 && ` (${big(counts.total)})`}
            </p>
            <div
              className="overflow-x-auto"
              tabIndex={0}
              role="group"
              aria-label="Parameters by component"
            >
              <table className="text-sm">
                <caption className="sr-only">Parameters by component</caption>
                <tbody>
                  {countRows(counts).map(([key, label]) => (
                    <tr key={key} className="border-t border-line">
                      <th scope="row" className="py-1 pr-3 text-left font-normal">
                        {label}
                      </th>
                      <td className="py-1 pr-3 text-right font-mono tabular-nums">
                        {fmtInt(counts[key])}
                      </td>
                      <td className="w-24 py-1 @lg:w-48">
                        <span
                          aria-hidden
                          className="block h-2.5 bg-param"
                          style={{ width: `${(counts[key] / largest) * 100}%` }}
                        />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'architecture-explorer',
  title: 'Transformer architectures',
  summary: 'Switch between decoder-only, encoder-only and encoder-decoder, and inspect every part.',
  config,
  Component: ArchitectureExplorer,
  presets: [
    {
      id: 'original',
      label: 'Original Transformer shape',
      config: {
        mode: 'encoder-decoder',
        layers: '6',
        width: '512',
        heads: '8',
        hidden: '2048',
        vocab: 37000,
        ffn: 'relu',
        norm: 'post',
        positions: 'sinusoidal',
        tied: true,
      },
    },
    {
      id: 'gpt2',
      label: 'GPT-2 small shape',
      config: {
        mode: 'decoder',
        layers: '12',
        width: '768',
        heads: '12',
        hidden: '3072',
        vocab: 50257,
        ffn: 'gelu',
        norm: 'pre',
        positions: 'learned',
        maxLength: 1024,
        tied: true,
      },
    },
    {
      id: 'bert',
      label: 'BERT base shape',
      config: {
        mode: 'encoder',
        layers: '12',
        width: '768',
        heads: '12',
        hidden: '3072',
        vocab: 30522,
        ffn: 'gelu',
        norm: 'post',
        positions: 'learned',
        maxLength: 512,
        tied: true,
      },
    },
  ],
  equations: [decoderStackEquation],
  code: [
    {
      language: 'steps',
      code: `
Embed the token ids and add position information  #@embed
Run the stack of blocks (and the encoder first, if there is one)  #@blocks
Project each position to one score per vocabulary entry  #@logits
Softmax each row into probabilities  #@softmax`,
    },
    {
      language: 'numpy',
      note: 'The blocks are replaced by a stand-in; the block lab has their code.',
      code: `
import numpy as np

rng = np.random.default_rng(0)
vocab, d, layers = 11, 8, 3
E = rng.normal(size=(vocab, d))
tokens = np.array([1, 4, 2])
pos = np.arange(len(tokens))[:, None] / 10000 ** (np.arange(0, d, 2) / d)
P = np.stack([np.sin(pos), np.cos(pos)], axis=-1).reshape(len(tokens), d)

H = E[tokens] + P  #@embed
for _ in range(layers):
    H = H + np.tanh(H @ rng.normal(size=(d, d)) / d)  #@blocks
logits = H @ E.T  # tied output projection  #@logits
p = np.exp(logits - logits.max(-1, keepdims=True))
p /= p.sum(-1, keepdims=True)  #@softmax
assert p.shape == (3, vocab) and np.allclose(p.sum(-1), 1)`,
    },
  ],
  simplifications: [
    'Counts cover embeddings, attention, feed-forward networks, LayerNorms and the output projection. Real checkpoints also differ in details such as attention biases, segment embeddings and task heads.',
    'Presets copy the sizes of published models, not their weights or training.',
    'Dropout is not shown.',
  ],
});
