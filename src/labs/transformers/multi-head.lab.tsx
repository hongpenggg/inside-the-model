import { useMemo } from 'react';
import { SeedControl, Segmented, Toggle } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { multiHeadEquation } from '@/content/equations/attention';
import { causalMask, headSplitError, initAttention, multiHeadAttention } from '@/engine/attention';
import { bool, choice, defineConfig, seed } from '@/lib/config';
import { cx, fmtInt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { cellText } from './attention/cell';
import { embedWord } from './attention/toy';

const WIDTHS = ['4', '8', '12'] as const;
const HEADS = ['1', '2', '3', '4', '6'] as const;
const TOKENS = ['the', 'cat', 'sat', 'down'];

interface Config {
  dModel: (typeof WIDTHS)[number];
  heads: (typeof HEADS)[number];
  seed: number;
  causal: boolean;
}

/** One pattern per head, so blocks can be told apart without colour. */
const PATTERNS = [
  'linear-gradient(var(--text), var(--text))',
  'repeating-linear-gradient(45deg, var(--text) 0 2px, transparent 2px 5px)',
  'radial-gradient(var(--text) 35%, transparent 40%) 0 0 / 5px 5px',
  'repeating-linear-gradient(90deg, var(--text) 0 2px, transparent 2px 5px)',
  'repeating-linear-gradient(0deg, var(--text) 0 2px, transparent 2px 5px)',
  'repeating-conic-gradient(var(--text) 0 25%, transparent 0 50%) 0 0 / 8px 8px',
];
const Swatch = ({ head }: { head: number }) => (
  <span
    aria-hidden
    className="inline-block size-3.5 shrink-0 rounded-sm border border-text"
    style={{ background: PATTERNS[head] }}
  />
);

const features = (n: number) => Array.from({ length: n }, (_, i) => `${i + 1}`);
const sizeOfMatrix = (m: number[][]) => m.length * (m[0]?.length ?? 0);

/** Head outputs side by side, with each head's columns named and patterned. */
function Concat({ data, width }: { data: number[][]; width: number }) {
  const heads = (data[0]?.length ?? 0) / width;
  const edge = (j: number) => j % width === 0 && 'border-l-4 border-l-text';
  return (
    <div
      className="max-w-full overflow-x-auto"
      tabIndex={0}
      role="group"
      aria-label="Concatenated head outputs"
    >
      <table className="border-separate border-spacing-0.5 font-mono text-sm tabular-nums">
        <caption className="sr-only">Concatenated head outputs, grouped by head</caption>
        <thead className="font-sans">
          <tr>
            <td />
            {Array.from({ length: heads }, (_, h) => (
              <th key={h} colSpan={width} scope="colgroup" className="px-1 pb-1 font-medium">
                <span className="flex items-center justify-center gap-1.5 whitespace-nowrap">
                  <Swatch head={h} />
                  head {h + 1}
                </span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.map((row, i) => (
            <tr key={i}>
              <th scope="row" className="pr-2 text-left font-sans font-medium text-muted">
                {TOKENS[i]}
              </th>
              {row.map((v, j) => (
                <td key={j} className={cx('h-9 min-w-14 bg-raised px-1.5 text-center', edge(j))}>
                  {cellText(v)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function MultiHead({ config: c, set }: LabProps<Config>) {
  const d = Number(c.dModel);
  const h = Number(c.heads);
  const error = headSplitError(d, h);
  const r = useMemo(() => {
    const x = TOKENS.map((t) => embedWord(t, {}, d));
    const params = initAttention(d, c.seed);
    const trace =
      headSplitError(d, h) === null
        ? multiHeadAttention(x, params, h, c.causal ? { mask: causalMask(TOKENS.length) } : {})
        : null;
    const total = [params.wq, params.wk, params.wv, params.wo].reduce(
      (s, m) => s + sizeOfMatrix(m),
      0,
    );
    return { x, params, trace, total };
  }, [d, h, c.seed, c.causal]);
  const { trace } = r;
  const [activeOp] = useActiveOp();

  usePublish(
    useMemo((): Parameters<typeof usePublish>[0] => {
      if (!trace) return { symbols: { head: 'not defined for this split' } };
      const n = TOKENS.length;
      const t = (
        id: string,
        name: string,
        data: number[][],
        role: NamedTensor['role'],
        operationId: string,
        axes: [string, string] = ['token', 'feature'],
      ): NamedTensor => ({
        id,
        name,
        shape: [data.length, data[0]?.length ?? 0],
        axes,
        data: data.flat(),
        role,
        operationId,
      });
      return {
        symbols: {
          head: `${h} of shape [${n}, ${trace.headWidth}]`,
          concat: `shape [${n}, ${d}]`,
          WO: `shape [${d}, ${d}]`,
          out: `shape [${n}, ${d}]`,
        },
        tensors: [
          t('X', 'X', r.x, 'input', 'heads'),
          ...trace.heads.map((head, i) =>
            t(`head${i}`, `Head ${i + 1} output`, head.output, 'hidden', 'heads'),
          ),
          t('concat', 'Concatenation', trace.concat, 'hidden', 'concat'),
          t('WO', 'W_O', r.params.wo, 'param', 'output', ['input feature', 'output feature']),
          t('output', 'Output', trace.output, 'output', 'output'),
        ],
      };
    }, [trace, r, d, h]),
  );

  const section = (op: string) =>
    cx('space-y-2 border-l-4 pl-3', activeOp === op ? 'border-text' : 'border-transparent');

  return (
    <LabLayout
      controls={
        <div className="space-y-4">
          <Segmented
            label="Model width d_model"
            value={c.dModel}
            options={WIDTHS.map((v) => ({ value: v, label: v }))}
            onChange={(v) => set({ dModel: v })}
          />
          <Segmented
            label="Number of heads h"
            value={c.heads}
            options={HEADS.map((v) => ({ value: v, label: v }))}
            onChange={(v) => set({ heads: v })}
          />
          <Toggle label="Causal mask" checked={c.causal} onChange={(v) => set({ causal: v })} />
          <SeedControl value={c.seed} onChange={(v) => set({ seed: v })} />
        </div>
      }
      footer={
        <>
          {trace && (
            <>
              <div className={section('concat')}>
                <p className="text-base font-semibold">
                  Concatenation, [{TOKENS.length}, {d}]
                </p>
                <p className="max-w-[68ch] text-sm">
                  The {h} head output{h > 1 ? 's are' : ' is'} placed side by side. No numbers
                  change.
                </p>
                <Concat data={trace.concat} width={trace.headWidth} />
              </div>
              <div className={section('output')}>
                <p className="text-base font-semibold">Output projection</p>
                <div className="flex flex-wrap gap-x-8 gap-y-4">
                  <div className="max-w-full min-w-0">
                    <p className="mb-1 text-sm font-semibold text-param">
                      W_O, [{d}, {d}]
                    </p>
                    <MatrixGrid format={cellText} label="W_O" data={r.params.wo} role="param" />
                  </div>
                  <div className="max-w-full min-w-0">
                    <p className="mb-1 text-sm font-semibold text-output">
                      Output = concatenation × W_O, [{TOKENS.length}, {d}]
                    </p>
                    <MatrixGrid
                      format={cellText}
                      label="Multi-head output"
                      data={trace.output}
                      role="output"
                      rowLabels={TOKENS}
                    />
                  </div>
                </div>
              </div>
            </>
          )}
          <div
            className="max-w-full overflow-x-auto"
            tabIndex={0}
            role="group"
            aria-label="Parameters for each head count"
          >
            <table className="w-full max-w-xl text-sm tabular-nums">
              <caption className="pb-2 text-left">
                <span className="font-semibold">Parameters at width {d}.</span> Three projections of
                size d_model × d_k in each head, plus W_O. No biases.
              </caption>
              <thead className="text-muted">
                <tr>
                  {['heads', 'd_k', 'Q, K, V together', 'W_O', 'total'].map((head) => (
                    <th key={head} scope="col" className="px-2 py-1 text-right font-medium">
                      {head}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono">
                {HEADS.map(Number).map((count) => {
                  const valid = headSplitError(d, count) === null;
                  return (
                    <tr
                      key={count}
                      aria-current={count === h ? 'true' : undefined}
                      className={cx(
                        'border-t border-line text-right',
                        count === h && 'bg-raised font-semibold',
                      )}
                    >
                      <th scope="row" className="px-2 py-1">
                        {count}
                      </th>
                      {valid ? (
                        <>
                          <td className="px-2 py-1">{d / count}</td>
                          <td className="px-2 py-1">{fmtInt(3 * count * d * (d / count))}</td>
                          <td className="px-2 py-1">{fmtInt(d * d)}</td>
                          <td className="px-2 py-1">{fmtInt(r.total)}</td>
                        </>
                      ) : (
                        <td colSpan={4} className="px-2 py-1 font-sans text-muted">
                          {d} does not divide by {count}
                        </td>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      }
    >
      <p className="max-w-[68ch] text-sm">
        The projection weights are random and untrained. The patterns below show the mechanics and
        mean nothing about language.
      </p>
      <Readouts>
        <Readout label="Width per head d_k" value={error ? 'not defined' : String(d / h)} />
        <Readout label="Parameters" value={fmtInt(r.total)} />
      </Readouts>
      {error && (
        <Callout tone="error" title="This split is not possible">
          <p>{error}</p>
          <p className="mt-1">Choose a head count that divides the width, or change the width.</p>
        </Callout>
      )}
      {trace && (
        <div className={cx(section('heads'), 'flex flex-wrap gap-x-8 gap-y-5 space-y-0')}>
          {trace.heads.map((head, i) => (
            <div key={i} className="max-w-full min-w-0 space-y-2">
              <p className="flex items-center gap-2 font-semibold">
                <Swatch head={i} />
                Head {i + 1}
              </p>
              <div>
                <p className="mb-1 text-sm">Weights, query rows by key columns</p>
                <MatrixGrid
                  format={cellText}
                  label={`Head ${i + 1} weights`}
                  data={head.weights}
                  domain={1}
                  rowLabels={TOKENS}
                  colLabels={TOKENS}
                />
              </div>
              <div>
                <p className="mb-1 text-sm">
                  Output, [{TOKENS.length}, {trace.headWidth}]
                </p>
                <MatrixGrid
                  format={cellText}
                  label={`Head ${i + 1} output`}
                  data={head.output}
                  rowLabels={TOKENS}
                  colLabels={features(trace.headWidth)}
                />
              </div>
            </div>
          ))}
        </div>
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'multi-head',
  title: 'Multi-head attention',
  summary: 'Run several attention heads side by side, join their outputs and count the parameters.',
  config: defineConfig<Config>({
    dModel: choice(WIDTHS, '8'),
    heads: choice(HEADS, '2'),
    seed: seed(7),
    causal: bool(false),
  }),
  Component: MultiHead,
  presets: [
    { id: 'two', label: 'Width 8, 2 heads', config: {} },
    { id: 'one', label: 'One wide head', config: { heads: '1' } },
    { id: 'six', label: 'Width 12, 6 heads', config: { dModel: '12', heads: '6' } },
    { id: 'invalid', label: 'Width 8, 3 heads', config: { heads: '3' } },
  ],
  equations: [multiHeadEquation],
  code: [
    {
      language: 'steps',
      code: `
Project X into queries, keys and values, then split the columns into h groups  #@heads
Run scaled dot-product attention in each group by itself  #@heads
Place the head outputs side by side  #@concat
Multiply by the output matrix W_O  #@output`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
n, d_model, h = 4, 8, 2
assert d_model % h == 0
d_k = d_model // h
X = rng.standard_normal((n, d_model))
W_Q, W_K, W_V, W_O = (rng.standard_normal((d_model, d_model)) / np.sqrt(d_model) for _ in range(4))

def split(M):  # [n, d_model] -> [h, n, d_k]
    return M.reshape(n, h, d_k).transpose(1, 0, 2)

Q, K, V = split(X @ W_Q), split(X @ W_K), split(X @ W_V)  #@heads
s = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)  #@heads
w = np.exp(s - s.max(-1, keepdims=True))
w /= w.sum(-1, keepdims=True)
heads = w @ V  # [h, n, d_k]  #@heads
concat = heads.transpose(1, 0, 2).reshape(n, d_model)  #@concat
output = concat @ W_O  #@output
assert output.shape == (n, d_model)`,
    },
    {
      language: 'pytorch',
      code: `
import torch

layer = torch.nn.MultiheadAttention(embed_dim=8, num_heads=2, bias=False, batch_first=True)
x = torch.randn(1, 4, 8)
# Splitting, attention, concatenation and W_O all happen inside.
out, weights = layer(x, x, x, average_attn_weights=False)  #@output`,
    },
  ],
  simplifications: [
    'The projections are random numbers from a seed. Nothing is trained, so no head has a role or a meaning.',
    'Equal widths per head (d_k = d_v = d_model / h), one sequence, no batch axis and no biases.',
    'Each head here takes its own block of columns from one large matrix, which is the same as giving every head its own projections.',
  ],
});
