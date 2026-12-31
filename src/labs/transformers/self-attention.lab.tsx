import { useEffect, useMemo, useState } from 'react';
import { PlaybackControls, Segmented, TextInput, Toggle } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Callout } from '@/components/ui/misc';
import { maskedAttentionEquation, projectionEquation } from '@/content/equations/attention';
import { traceMatmul, transpose, type Matrix } from '@/engine/linear-algebra';
import { choice, custom, defineConfig } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { buildMask, selfAttention, type MaskKind } from './attention/selfAttention';
import { cellText } from './attention/cell';
import { Threads } from './attention/Threads';
import { embedWord, parseSentence, projections, TOY_WIDTH } from './attention/toy';

interface Config {
  sentence: string;
  /** Word to vector, for words whose row you changed. */
  edits: Record<string, number[]>;
  dk: '2' | '3' | '4';
  mask: MaskKind;
  /** Positions treated as padding when the mask includes padding. */
  padding: number[];
}

const LIMIT = 3;
const config = defineConfig<Config>({
  sentence: custom('the cat sat down', (v) =>
    typeof v === 'string' && v.length <= 100 && !parseSentence(v).error ? v : undefined,
  ),
  edits: custom<Record<string, number[]>>({}, (v) =>
    typeof v === 'object' &&
    v !== null &&
    !Array.isArray(v) &&
    Object.values(v).every(
      (row) =>
        Array.isArray(row) &&
        row.length === TOY_WIDTH &&
        row.every((x) => typeof x === 'number' && Math.abs(x) <= LIMIT),
    )
      ? (v as Record<string, number[]>)
      : undefined,
  ),
  dk: choice(['2', '3', '4'], '2'),
  mask: choice(['none', 'causal', 'padding', 'both'], 'none'),
  padding: custom([3], (v) =>
    Array.isArray(v) && v.every((i) => Number.isInteger(i) && i >= 0 && i < 6)
      ? (v as number[])
      : undefined,
  ),
});

const STEPS = [
  { short: 'X', op: 'input', title: 'Token vectors X' },
  { short: 'W', op: 'project', title: 'Projection matrices' },
  { short: 'Q K V', op: 'project', title: 'Queries, keys and values' },
  { short: 'Scores', op: 'scores', title: 'Scores: every query with every key' },
  { short: 'Scale', op: 'scale', title: 'Divide by the square root of d_k' },
  { short: 'Mask', op: 'mask', title: 'Add the mask' },
  { short: 'Softmax', op: 'weights', title: 'Softmax across each row' },
  { short: 'Sum', op: 'output', title: 'Weighted sum of the values' },
  { short: 'Output', op: 'output', title: 'Output vectors' },
] as const;

const features = (n: number) => Array.from({ length: n }, (_, i) => `${i + 1}`);

function SelfAttention({ config: c, set }: LabProps<Config>) {
  const { tokens } = useMemo(() => parseSentence(c.sentence), [c.sentence]);
  const n = tokens.length;
  const dk = Number(c.dk);
  const [draft, setDraft] = useState(c.sentence);
  const draftError = parseSentence(draft).error;
  const [query, setQuery] = useState(1);
  const q = Math.min(query, n - 1);
  const [keyCell, setKeyCell] = useState(0);
  const j = Math.min(keyCell, n - 1);

  const isPadding = useMemo(() => tokens.map((_, i) => c.padding.includes(i)), [tokens, c.padding]);
  const r = useMemo(() => {
    const x = tokens.map((t) => embedWord(t, c.edits));
    const w = projections(dk);
    const trace = selfAttention(x, w, buildMask(c.mask, isPadding));
    return { x, w, trace, dots: traceMatmul(trace.q, transpose(trace.k)) };
  }, [tokens, c.edits, c.mask, dk, isPadding]);
  const { x, w, trace } = r;
  const rowSums = trace.weights.map((row) => [row.reduce((a, b) => a + b, 0)]);
  const gone = (i: number, k: number) => trace.mask[i]?.[k] === -Infinity;

  const playback = usePlayback(STEPS.length, { stepMs: 1800 });
  const step = STEPS[playback.index]!;
  const [activeOp, setActiveOp] = useActiveOp();
  useEffect(() => {
    if (playback.index > 0 || playback.playing) setActiveOp(STEPS[playback.index]!.op);
  }, [playback.index, playback.playing, setActiveOp]);

  usePublish(
    useMemo(() => {
      const t = (
        id: string,
        name: string,
        data: Matrix,
        axes: [string, string],
        role: NamedTensor['role'],
        operationId: string,
        rows: readonly string[],
        cols: readonly string[],
      ): NamedTensor => ({
        id,
        name,
        shape: [data.length, data[0]?.length ?? 0],
        axes,
        data: data.flat(),
        role,
        operationId,
        rowLabels: rows,
        colLabels: cols,
      });
      const f = features(dk);
      const fx = features(TOY_WIDTH);
      const seq = 'token';
      return {
        symbols: {
          X: `shape [${n}, ${TOY_WIDTH}]`,
          WQ: `shape [${TOY_WIDTH}, ${dk}]`,
          WK: `shape [${TOY_WIDTH}, ${dk}]`,
          WV: `shape [${TOY_WIDTH}, ${dk}]`,
          Q: `row "${tokens[q]}": ${fmtVec(trace.q[q] ?? [])}`,
          K: `shape [${n}, ${dk}]`,
          V: `shape [${n}, ${dk}]`,
          dk: `√${dk} = ${fmt(Math.sqrt(dk), 3)}`,
          M: c.mask === 'none' ? 'all zeros' : `${c.mask} mask`,
          weights: fmtVec(trace.weights[q] ?? []),
          out: fmtVec(trace.output[q] ?? []),
        },
        tensors: [
          t('X', 'X', x, [seq, 'feature'], 'input', 'input', tokens, fx),
          t('WQ', 'W_Q', w.wq, ['input feature', 'query feature'], 'param', 'project', fx, f),
          t('WK', 'W_K', w.wk, ['input feature', 'key feature'], 'param', 'project', fx, f),
          t('WV', 'W_V', w.wv, ['input feature', 'value feature'], 'param', 'project', fx, f),
          t('Q', 'Q', trace.q, [seq, 'feature'], 'param', 'project', tokens, f),
          t('K', 'K', trace.k, [seq, 'feature'], 'param', 'project', tokens, f),
          t('V', 'V', trace.v, [seq, 'feature'], 'input', 'project', tokens, f),
          t('scores', 'Scores', trace.scores, ['query', 'key'], 'hidden', 'scores', tokens, tokens),
          t('scaled', 'Scaled', trace.scaled, ['query', 'key'], 'hidden', 'scale', tokens, tokens),
          t('masked', 'Masked', trace.masked, ['query', 'key'], 'hidden', 'mask', tokens, tokens),
          t(
            'weights',
            'Weights',
            trace.weights,
            ['query', 'key'],
            'hidden',
            'weights',
            tokens,
            tokens,
          ),
          t('output', 'Output', trace.output, [seq, 'feature'], 'output', 'output', tokens, f),
        ],
      };
    }, [c.mask, dk, n, q, tokens, trace, w, x]),
  );

  const qRow = (i: number) => i === q;
  const grid = (
    label: string,
    data: Matrix,
    role: 'input' | 'param' | 'hidden' | 'output',
    extra: Partial<Parameters<typeof MatrixGrid>[0]> = {},
    caption = `${label}, [${data.length}, ${data[0]?.length ?? 0}]`,
  ) => (
    <div className="max-w-full min-w-0">
      <p className="mb-1 text-sm font-semibold">{caption}</p>
      <MatrixGrid label={label} data={data} role={role} format={cellText} {...extra} />
    </div>
  );
  const perToken = { rowLabels: tokens, colLabels: features(dk), highlight: qRow };
  const square = { rowLabels: tokens, colLabels: tokens, rowTitle: 'query', colTitle: 'key' };
  const selectCell = (i: number, k: number) => {
    setQuery(i);
    setKeyCell(k);
  };
  const cell = r.dots.cells[q * n + j]!;
  const weighted = traceMatmul([trace.weights[q] ?? []], trace.v);

  const panel = () => {
    switch (playback.index) {
      case 0:
        return (
          <>
            <p>
              One row per token, {TOY_WIDTH} numbers each. The row for “{tokens[q]}” is{' '}
              <span className="font-mono">{fmtVec(x[q] ?? [], 1)}</span>.
            </p>
            {grid('X', x, 'input', {
              rowLabels: tokens,
              colLabels: features(TOY_WIDTH),
              highlight: qRow,
              format: (v) => fmt(v, 1),
            })}
          </>
        );
      case 1:
        return (
          <>
            <p>
              Three separate matrices turn each {TOY_WIDTH}-number token vector into {dk} numbers.
              In a real model they are learned.
            </p>
            <div className="flex flex-wrap gap-x-6 gap-y-4">
              {grid('W_Q', w.wq, 'param', { format: (v) => fmt(v, 1) })}
              {grid('W_K', w.wk, 'param', { format: (v) => fmt(v, 1) })}
              {grid('W_V', w.wv, 'param', { format: (v) => fmt(v, 1) })}
            </div>
          </>
        );
      case 2:
        return (
          <>
            <p>
              Q = X W_Q, K = X W_K, V = X W_V. For “{tokens[q]}” the query is{' '}
              <span className="font-mono">{fmtVec(trace.q[q] ?? [])}</span>.
            </p>
            <div className="flex flex-wrap gap-x-6 gap-y-4">
              {grid('Q', trace.q, 'param', perToken)}
              {grid('K', trace.k, 'param', perToken)}
              {grid('V', trace.v, 'input', perToken)}
            </div>
          </>
        );
      case 3:
        return (
          <>
            <p>
              Row i, column j is the dot product of query i with key j. Choose a cell to see its
              terms.
            </p>
            {grid('Scores Q Kᵀ', trace.scores, 'hidden', {
              ...square,
              selected: [q, j],
              onSelect: selectCell,
              highlight: qRow,
            })}
            <p className="font-mono break-words" aria-live="polite">
              query “{tokens[q]}” · key “{tokens[j]}” ={' '}
              {cell.terms.map((t) => `(${fmt(t.a, 2)})(${fmt(t.b, 2)})`).join(' + ')} ={' '}
              <strong>{fmt(cell.value, 2)}</strong>
            </p>
          </>
        );
      case 4:
        return (
          <>
            <p>
              Every score is divided by √{dk} = {fmt(Math.sqrt(dk), 3)}. For “{tokens[q]}” with “
              {tokens[j]}”:{' '}
              <span className="font-mono">
                {fmt(trace.scores[q]?.[j] ?? 0, 2)} / {fmt(Math.sqrt(dk), 3)} ={' '}
                {fmt(trace.scaled[q]?.[j] ?? 0, 2)}
              </span>
              .
            </p>
            {grid('Scaled scores', trace.scaled, 'hidden', {
              ...square,
              selected: [q, j],
              onSelect: selectCell,
              highlight: qRow,
            })}
          </>
        );
      case 5:
        return (
          <>
            <p>
              {c.mask === 'none'
                ? 'No mask is on, so M is all zeros and nothing changes. Try the causal or padding mask.'
                : 'M holds 0 where a query may look and −∞ where it may not. A crossed cell is removed: adding −∞ to any score gives −∞.'}
            </p>
            <div className="flex flex-wrap gap-x-6 gap-y-4">
              {grid('Mask M', trace.mask, 'hidden', {
                ...square,
                shade: false,
                format: (v) => fmt(v, 0),
                removed: gone,
                highlight: qRow,
              })}
              {grid('Masked scores', trace.masked, 'hidden', {
                ...square,
                removed: gone,
                highlight: qRow,
              })}
            </div>
          </>
        );
      case 6:
        return (
          <>
            <p>
              Each row becomes positive weights that sum to 1. A removed key gets exactly 0, because
              e to the power −∞ is 0.
            </p>
            <div className="flex flex-wrap items-start gap-x-4 gap-y-4">
              {grid('Weights', trace.weights, 'hidden', {
                ...square,
                removed: gone,
                format: (v, i, k) => (gone(i, k) ? '0' : cellText(v)),
                highlight: qRow,
                domain: 1,
              })}
              {grid(
                'Row sums',
                rowSums,
                'hidden',
                {
                  rowLabels: tokens,
                  colLabels: ['sum'],
                  shade: false,
                  highlight: qRow,
                },
                'Row sums',
              )}
            </div>
            <p className="font-mono break-words">
              softmax({fmtVec(trace.masked[q] ?? [])}) ={' '}
              {trace.dead[q] ? 'undefined' : fmtVec(trace.weights[q] ?? [])}
            </p>
          </>
        );
      case 7:
        return (
          <>
            <p>
              Scale each value row by its weight and add the rows. That sum is the output for “
              {tokens[q]}”.
            </p>
            <div
              className="max-w-full overflow-x-auto"
              tabIndex={0}
              role="group"
              aria-label="Weighted sum of values"
            >
              <table className="font-mono tabular-nums">
                <caption className="sr-only">Weight times value for each token</caption>
                <thead className="font-sans text-muted">
                  <tr>
                    {['key token', 'weight', 'value row', 'weight × value'].map((h) => (
                      <th key={h} scope="col" className="px-2 py-1 text-right font-medium">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {tokens.map((t, k) => (
                    <tr key={k} className="border-t border-line text-right">
                      <th scope="row" className="px-2 py-1 font-sans font-medium">
                        {t}
                      </th>
                      <td className="px-2 py-1">{fmt(trace.weights[q]?.[k] ?? 0, 3)}</td>
                      <td className="px-2 py-1 whitespace-nowrap">{fmtVec(trace.v[k] ?? [])}</td>
                      <td className="px-2 py-1 whitespace-nowrap">
                        {fmtVec(weighted.cells.map((cl) => cl.terms[k]?.product ?? 0))}
                      </td>
                    </tr>
                  ))}
                  <tr className="border-t-2 border-output text-right">
                    <th scope="row" className="px-2 py-1 font-sans font-semibold">
                      sum
                    </th>
                    <td className="px-2 py-1">{fmt(rowSums[q]?.[0] ?? 0, 3)}</td>
                    <td />
                    <td className="px-2 py-1 whitespace-nowrap text-output">
                      {fmtVec(trace.output[q] ?? [])}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </>
        );
      default:
        return (
          <>
            <p>
              One vector of {dk} numbers per token, in the same order. Each is a mixture of value
              rows.
            </p>
            {grid('Output matrix', trace.output, 'output', perToken, `Output, [${n}, ${dk}]`)}
          </>
        );
    }
  };

  const padded = c.mask === 'padding' || c.mask === 'both';
  return (
    <LabLayout
      controls={
        <div className="space-y-4">
          <div>
            <TextInput
              label="Sentence, 3 to 6 words"
              value={draft}
              maxLength={100}
              onChange={(v) => {
                setDraft(v);
                if (!parseSentence(v).error) set({ sentence: v });
              }}
            />
            {draftError && (
              <p role="alert" className="mt-1 text-sm text-loss">
                {draftError} Still showing “{c.sentence}”.
              </p>
            )}
          </div>
          <Segmented
            label="Key width d_k"
            value={c.dk}
            options={['2', '3', '4'].map((v) => ({ value: v as Config['dk'], label: v }))}
            onChange={(v) => set({ dk: v })}
          />
          <Segmented<MaskKind>
            label="Mask"
            value={c.mask}
            options={[
              { value: 'none', label: 'None' },
              { value: 'causal', label: 'Causal' },
              { value: 'padding', label: 'Padding' },
              { value: 'both', label: 'Both' },
            ]}
            onChange={(v) => set({ mask: v })}
          />
          {padded && (
            <fieldset className="space-y-1">
              <legend className="mb-1 text-sm">Which tokens are padding</legend>
              {tokens.map((t, i) => (
                <Toggle
                  key={i}
                  label={`${i + 1}: ${t}`}
                  checked={c.padding.includes(i)}
                  onChange={(on) =>
                    set({
                      padding: on ? [...c.padding, i].sort() : c.padding.filter((p) => p !== i),
                    })
                  }
                />
              ))}
            </fieldset>
          )}
        </div>
      }
      footer={
        <div className="space-y-2">
          <p className="text-sm font-semibold">Embedding table (edit any number)</p>
          <p className="max-w-[68ch] text-sm text-muted">
            These vectors are invented. A few words have hand-picked rows and every other word gets
            numbers seeded by its spelling. Nothing was learned from text.
          </p>
          <MatrixGrid
            label="Embedding table"
            data={x}
            role="input"
            rowLabels={tokens}
            colLabels={features(TOY_WIDTH)}
            min={-LIMIT}
            max={LIMIT}
            highlight={qRow}
            onEdit={(i, col, value) =>
              set({
                edits: {
                  ...c.edits,
                  [tokens[i]!.toLowerCase()]: (x[i] ?? []).map((old, k) =>
                    k === col ? value : old,
                  ),
                },
              })
            }
          />
        </div>
      }
    >
      <Threads
        tokens={tokens}
        selected={q}
        onSelect={setQuery}
        weights={trace.weights[q] ?? []}
        output={trace.output[q] ?? []}
        removed={tokens.map((_, k) => gone(q, k))}
      />
      {trace.dead[q] && (
        <Callout tone="note" title="Every key is masked for this query">
          <p>
            Softmax would divide 0 by 0, so the weights are undefined. This lab leaves the row
            empty: all weights 0 and a zero output. Libraries differ here, and some return NaN. It
            usually happens in a row that is itself padding, whose output is thrown away.
          </p>
        </Callout>
      )}
      <nav aria-label="Data path" className="border-t border-line pt-4">
        <ol className="flex flex-wrap gap-1">
          {STEPS.map((s, i) => (
            <li key={s.short}>
              <button
                type="button"
                aria-current={i === playback.index ? 'step' : undefined}
                aria-label={`${s.short}, step ${i + 1}: ${s.title}`}
                onClick={() => {
                  playback.seek(i);
                  setActiveOp(s.op);
                }}
                className={cx(
                  'min-h-9 rounded-md border px-2 text-sm',
                  i === playback.index
                    ? 'border-text bg-raised font-semibold'
                    : activeOp === s.op
                      ? 'border-dashed border-text'
                      : 'border-line hover:border-line-strong',
                )}
              >
                {s.short}
              </button>
            </li>
          ))}
        </ol>
      </nav>
      <PlaybackControls playback={playback} />
      <section
        aria-label="Current step"
        className={cx(
          'space-y-3 rounded-lg border-l-4 py-1 pl-3 text-sm',
          activeOp === step.op ? 'border-text' : 'border-line',
        )}
      >
        <p className="text-base font-semibold">{step.title}</p>
        {panel()}
      </section>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'self-attention',
  title: 'Self-attention, step by step',
  summary: 'Follow a short sentence through every matrix of single-head self-attention.',
  config,
  Component: SelfAttention,
  presets: [
    { id: 'short', label: 'The cat sat down', config: {} },
    { id: 'long', label: 'Six words', config: { sentence: 'the cat was it was tired' } },
    {
      id: 'causal',
      label: 'Causal mask',
      config: { sentence: 'the dog saw the cat', mask: 'causal' },
    },
    {
      id: 'padded',
      label: 'Padded sequence',
      config: { sentence: 'a cat sat <pad> <pad>', mask: 'padding', padding: [3, 4] },
    },
    {
      id: 'dead',
      label: 'Nothing to attend to',
      config: { sentence: '<pad> the cat sat', mask: 'both', padding: [0] },
    },
  ],
  equations: [projectionEquation, maskedAttentionEquation],
  code: [
    {
      language: 'steps',
      code: `
Look up one vector per token, giving X  #@input
Multiply X by three matrices to get Q, K and V  #@project
Take the dot product of every query with every key  #@scores
Divide by the square root of d_k  #@scale
Add the mask: 0 keeps a pair, minus infinity removes it  #@mask
Apply softmax to each row  #@weights
Average the value rows with those weights  #@output`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
n, d_model, d_k = 4, 4, 2
X = rng.standard_normal((n, d_model))  #@input
W_Q, W_K, W_V = (rng.standard_normal((d_model, d_k)) for _ in range(3))

Q, K, V = X @ W_Q, X @ W_K, X @ W_V  #@project
scores = Q @ K.T  #@scores
scaled = scores / np.sqrt(d_k)  #@scale
M = np.where(np.tril(np.ones((n, n))) == 1, 0.0, -np.inf)  # causal  #@mask
masked = scaled + M  #@mask
e = np.exp(masked - masked.max(axis=-1, keepdims=True))  #@weights
weights = e / e.sum(axis=-1, keepdims=True)  #@weights
output = weights @ V  #@output
assert np.allclose(weights.sum(axis=-1), 1)`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

X = torch.randn(4, 4)  #@input
W_Q, W_K, W_V = (torch.randn(4, 2) for _ in range(3))
Q, K, V = X @ W_Q, X @ W_K, X @ W_V  #@project
# Scores, scaling, mask, softmax and the weighted sum in one call.
out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)  #@output`,
    },
  ],
  simplifications: [
    'Token vectors and projection matrices are invented numbers. The weights say nothing about how a trained model reads the sentence.',
    'Words are split on spaces. Real models split text into tokens from a learned vocabulary.',
    'One head, one sequence, no batch axis, no biases, no output projection and no positional information.',
    'A row with every key masked is given zero weights and a zero output. The mathematics leaves it undefined.',
  ],
});
