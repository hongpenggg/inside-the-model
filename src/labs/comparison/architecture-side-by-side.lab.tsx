import { useMemo, useState } from 'react';
import { PlaybackControls, Segmented, SeedControl, TextInput } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Callout } from '@/components/ui/misc';
import { mixingEquations } from '@/content/equations/comparison';
import { MAX_TOKENS, sideBySide, tokenize, type SideBySide } from '@/engine/comparison';
import { at, range } from '@/engine/core';
import { choice, defineConfig, seed, text } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { defineLab, type LabProps } from '../types';
import { Caveat, ComparisonTable } from './shared';

const D_MODEL = 4;
const HEADS = 2;
const SENTENCE = 'the cat sat on the mat because it was tired';

interface Config {
  sentence: string;
  view: 'inference' | 'training';
  dState: '2' | '4' | '8';
  scan: 'sequence' | 'tree';
  seed: number;
}

const config = defineConfig<Config>({
  sentence: text(SENTENCE, 160),
  view: choice(['inference', 'training'], 'inference'),
  dState: choice(['2', '4', '8'], '4'),
  scan: choice(['sequence', 'tree'], 'sequence'),
  seed: seed(),
});

/** Non-breaking spaces keep a row label on one line in narrow grids. */
const names = (prefix: string, n: number) => range(n).map((i) => `${prefix}\u00a0${i + 1}`);
const tokenLabels = (tokens: readonly string[]) => tokens.map((t, i) => `${i + 1}\u00a0${t}`);

/** One labelled line of the read, compute, store account, outlined when that operation is chosen. */
function Line({ op, term, children }: { op: string; term: string; children: string }) {
  const [active] = useActiveOp();
  return (
    <div className={cx('rounded-md px-2 py-1', active === op && 'bg-raised')}>
      <dt className="inline font-semibold">{term}: </dt>
      <dd className="inline">{children}</dd>
    </div>
  );
}

function Picture({
  op,
  caption,
  children,
}: {
  op: string;
  caption: string;
  children: React.ReactNode;
}) {
  const [active] = useActiveOp();
  return (
    <figure
      className={cx(
        'min-w-0 rounded-md p-1',
        active === op && 'outline-2 outline-line-strong outline-solid',
      )}
    >
      <figcaption className="mb-1 text-sm">{caption}</figcaption>
      {children}
    </figure>
  );
}

function Inference({ r, k }: { r: SideBySide; k: number }) {
  const [head, setHead] = useState('0');
  const t = at(r.transformer, k);
  const m = at(r.mamba, k);
  const n = k + 1;
  const h = Number(head);
  const tokens = r.tokens.slice(0, n);
  const weights = range(n).map((i) => {
    const row = at(at(r.transformer, i).attention.weights, h);
    return range(n).map((j) => row[j] ?? 0);
  });
  const channels = m.result.state.ssm.length;
  const dState = at(m.result.state.ssm, 0).length;
  const dConv = m.result.state.conv.length;
  const window = range(channels).map((d) => m.result.state.conv.map((row) => at(row, d)));
  return (
    <div className="grid gap-6 @2xl:grid-cols-2">
      <section aria-label="Transformer layer" className="min-w-0 space-y-3">
        <p className="font-semibold">Transformer layer</p>
        <dl className="space-y-1 text-sm">
          <Line op="read" term="Read">
            {`this token and the ${n} cached ${n === 1 ? 'key and value' : 'keys and values'}`}
          </Line>
          <Line op="compute" term="Computed">
            {`q, k, v, then ${n} ${n === 1 ? 'score' : 'scores'} per head and a weighted sum, then the feed-forward network: ${t.attention.count.total} multiply-adds in attention`}
          </Line>
          <Line op="store" term="Stored">
            {`one new key and value; the cache now holds ${t.stored} numbers`}
          </Line>
        </dl>
        <Picture op="compute" caption={`Causal attention so far, head ${h + 1}`}>
          <Segmented
            label="Head shown"
            value={head}
            options={range(HEADS).map((i) => ({ value: String(i), label: `Head ${i + 1}` }))}
            onChange={setHead}
          />
          <MatrixGrid
            label="Attention pattern so far"
            data={weights}
            role="hidden"
            domain={1}
            rowLabels={tokenLabels(tokens)}
            colLabels={range(n).map((i) => String(i + 1))}
            removed={(i, j) => j > i}
            highlight={(i) => i === k}
            format={(v, i, j) => (j > i ? '' : fmt(v, 2))}
          />
        </Picture>
        <Picture op="store" caption={`KV cache, keys: ${n} ${n === 1 ? 'row' : 'rows'} of 4`}>
          <MatrixGrid
            label="Cached keys"
            data={t.attention.keys}
            role="hidden"
            rowLabels={tokenLabels(tokens)}
            highlight={(i) => i === k}
          />
        </Picture>
        <Picture op="store" caption={`KV cache, values: ${n} ${n === 1 ? 'row' : 'rows'} of 4`}>
          <MatrixGrid
            label="Cached values"
            data={t.attention.values}
            role="hidden"
            rowLabels={tokenLabels(tokens)}
            highlight={(i) => i === k}
          />
        </Picture>
      </section>
      <section aria-label="Mamba block" className="min-w-0 space-y-3">
        <p className="font-semibold">Mamba block</p>
        <dl className="space-y-1 text-sm">
          <Line op="read" term="Read">
            {`this token, the last ${dConv} convolution inputs and the state`}
          </Line>
          <Line op="compute" term="Computed">
            {`convolution, Δ, B and C, one update of ${channels} × ${dState} state entries, gate and output`}
          </Line>
          <Line op="store" term="Stored">
            {`the same arrays, rewritten: ${m.stored} numbers`}
          </Line>
        </dl>
        <Picture op="store" caption={`Scan state, ${channels} channels × ${dState} entries`}>
          <MatrixGrid
            label="Recurrent state"
            data={m.result.state.ssm}
            role="hidden"
            digits={3}
            rowLabels={names('ch', channels)}
          />
        </Picture>
        <Picture op="read" caption={`Last ${dConv} convolution inputs, newest on the right`}>
          <MatrixGrid
            label="Convolution inputs"
            data={window}
            role="input"
            rowLabels={names('ch', channels)}
          />
        </Picture>
      </section>
    </div>
  );
}

function Training({ r, scan }: { r: SideBySide; scan: 'sequence' | 'tree' }) {
  const L = r.tokens.length;
  const { attention, mamba, tree } = r.training;
  const head = at(attention.heads, 0);
  return (
    <div className="space-y-6">
      <section aria-label="Transformer layer" className="min-w-0 space-y-2">
        <p className="font-semibold">Transformer layer: the whole matrix at once</p>
        <p className="text-sm">
          {`All ${L} rows come from one matrix product, QKᵀ, so no position waits for another. It has ${L} × ${L} = ${L * L} scores per head; the ${(L * (L - 1)) / 2} above the diagonal are masked.`}
        </p>
        <MatrixGrid
          label="Whole attention matrix, head 1"
          data={head.weights}
          role="hidden"
          domain={1}
          rowLabels={tokenLabels(r.tokens)}
          colLabels={range(L).map((i) => String(i + 1))}
          removed={(i, j) => j > i}
          format={(v, i, j) => (j > i ? '' : fmt(v, 2))}
        />
      </section>
      <section aria-label="Mamba block" className="min-w-0 space-y-2">
        <p className="font-semibold">
          {scan === 'sequence'
            ? `Mamba block: the scan in sequence, ${L} ${L === 1 ? 'step' : 'steps'}`
            : `Mamba block: the scan as a tree, ${tree.depth} ${tree.depth === 1 ? 'round' : 'rounds'}`}
        </p>
        <p className="text-sm">
          {scan === 'sequence'
            ? 'One state entry, channel 1, first component. Each value needs the one before it.'
            : `The same entry. Each step is a map h ↦ a h + b, and maps can be combined in pairs: ${tree.compositions} combinations in ${tree.depth} rounds that must follow one another.`}
        </p>
        {scan === 'sequence' ? (
          <ol aria-label="Sequential scan" className="flex flex-wrap gap-2 font-mono text-sm">
            {mamba.scan.steps.map((s, i) => (
              <li key={i} className="rounded-md border border-line px-2 py-1">
                <span className="text-muted">{`${i + 1} ${r.tokens[i]} `}</span>
                <span className="text-hidden">{fmt(at(at(s.after, 0), 0), 3)}</span>
              </li>
            ))}
          </ol>
        ) : (
          <div
            className="overflow-x-auto"
            tabIndex={0}
            role="group"
            aria-label="Rounds of the parallel scan"
          >
            <table className="border-separate border-spacing-1 font-mono text-sm">
              <caption className="sr-only">
                Positions covered by each entry after each round
              </caption>
              <tbody>
                {tree.levels.map((level, i) => (
                  <tr key={i}>
                    <th scope="row" className="pr-2 text-left font-sans font-medium text-muted">
                      {i === 0 ? 'Single steps' : `Round ${i}`}
                    </th>
                    {level.map((s, j) => (
                      <td
                        key={j}
                        className={cx(
                          'min-w-12 rounded-sm border px-1.5 py-1 text-center',
                          s.combined ? 'border-text font-semibold' : 'border-line text-muted',
                        )}
                      >
                        {s.from === s.to ? s.from + 1 : `${s.from + 1}–${s.to + 1}`}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-1 text-sm">A dark border marks an entry combined in that round.</p>
          </div>
        )}
        <p className="text-sm">
          The other parts of the block work on all positions at once. Training keeps values for
          every position, for both layers, to compute gradients.
        </p>
      </section>
    </div>
  );
}

function Lab({ config: c, set }: LabProps<Config>) {
  const tokens = useMemo(() => tokenize(c.sentence), [c.sentence]);
  const problem =
    tokens.length === 0
      ? 'Type at least one word.'
      : tokens.length > MAX_TOKENS
        ? `That is ${tokens.length} words. Use at most ${MAX_TOKENS}, so that the matrices stay readable.`
        : null;
  const r = useMemo(
    () =>
      problem
        ? null
        : sideBySide({
            tokens,
            dModel: D_MODEL,
            heads: HEADS,
            dState: Number(c.dState),
            seed: c.seed,
          }),
    [tokens, problem, c.dState, c.seed],
  );
  const playback = usePlayback(r?.tokens.length ?? 0, { stepMs: 1600 });
  const k = playback.index;

  usePublish(
    useMemo(() => {
      if (!r) return {};
      const t = at(r.transformer, k);
      const m = at(r.mamba, k);
      const tensor = (
        id: string,
        name: string,
        data: number[][],
        axes: [string, string],
        role: NamedTensor['role'],
        operationId: string,
      ): NamedTensor => ({
        id,
        name,
        shape: [data.length, at(data, 0).length],
        axes,
        data: data.flat(),
        role,
        operationId,
      });
      return {
        symbols: {
          o: t.output.map((v) => fmt(v, 2)).join(', '),
          h: `${m.result.state.ssm.length}×${c.dState}`,
        },
        tensors: [
          tensor('keys', 'Cached keys', t.attention.keys, ['token', 'feature'], 'hidden', 'store'),
          tensor(
            'weights',
            'Attention weights of the new token',
            t.attention.weights,
            ['head', 'token'],
            'hidden',
            'compute',
          ),
          tensor(
            'state',
            'Scan state',
            m.result.state.ssm,
            ['channel', 'entry'],
            'hidden',
            'store',
          ),
          tensor(
            'abar',
            'Fraction of the state kept',
            m.result.scan.Abar,
            ['channel', 'entry'],
            'hidden',
            'compute',
          ),
        ],
      };
    }, [r, k, c.dState]),
  );

  return (
    <div className="space-y-6">
      <div className="space-y-4">
        <TextInput
          label="Sentence"
          value={c.sentence}
          onChange={(sentence) => set({ sentence })}
          hint={`1 to ${MAX_TOKENS} words. Each word is one token.`}
        />
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          <Segmented
            label="View"
            value={c.view}
            options={[
              { value: 'inference', label: 'Inference, one token at a time' },
              { value: 'training', label: 'Training, whole sequence at once' },
            ]}
            onChange={(view) => set({ view })}
          />
          <Segmented
            label="State size N"
            value={c.dState}
            options={(['2', '4', '8'] as const).map((n) => ({ value: n, label: n }))}
            onChange={(dState) => set({ dState })}
          />
          {c.view === 'training' && (
            <Segmented
              label="Scan drawn as"
              value={c.scan}
              options={[
                { value: 'sequence', label: 'Sequence' },
                { value: 'tree', label: 'Tree' },
              ]}
              onChange={(scan) => set({ scan })}
            />
          )}
          <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
        </div>
      </div>
      {problem && (
        <Callout tone="error" title="This sentence cannot be shown">
          <p>{problem}</p>
        </Callout>
      )}
      {r && c.view === 'inference' && (
        <>
          <PlaybackControls
            playback={playback}
            describe={() => {
              const cache = at(r.transformer, k).stored;
              const state = at(r.mamba, k).stored;
              const size =
                cache < state
                  ? 'the cache is still the smaller of the two'
                  : cache === state
                    ? 'the two are the same size'
                    : 'the cache is now the larger of the two';
              return `Token “${r.tokens[k]}”. Cache ${cache} numbers, state ${state}: ${size}.`;
            }}
          />
          <Inference r={r} k={k} />
        </>
      )}
      {r && c.view === 'training' && <Training r={r} scan={c.scan} />}
      <Caveat
        topic="the side-by-side run"
        assumptions={[
          `One causal attention layer (width ${D_MODEL}, ${HEADS} heads) with a feed-forward network of width ${4 * D_MODEL}, and one Mamba block (E = 2, D = 8, N = ${c.dState}, d_conv = 4). The scaling tab can set two blocks per layer.`,
          'Random, untrained weights and word vectors. The same word always gets the same vector.',
          'No positional encoding, normalisation or residual connections.',
          'Mamba’s initial step sizes are drawn between 0.1 and 1, larger than the reference 0.001 to 0.1, so that the tiny state visibly changes.',
        ]}
      />
      <ComparisonTable />
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'architecture-side-by-side',
  title: 'The same sentence through both',
  summary: 'Watch a KV cache grow and a recurrent state be rewritten, one token at a time.',
  config,
  Component: Lab,
  presets: [
    { id: 'short', label: 'Short sentence', config: { sentence: 'the cat sat' } },
    { id: 'default', label: 'Ten words', config: { sentence: SENTENCE } },
    { id: 'training', label: 'Training view', config: { view: 'training', scan: 'tree' } },
  ],
  equations: mixingEquations,
  code: [
    {
      language: 'steps',
      code: `
For each new token:
  Transformer: make q, k and v; append k and v to the cache  #@store
  Transformer: score q against every cached key, then take a weighted sum of values  #@compute
  Mamba: read the recent inputs and the state  #@read
  Mamba: compute Δ, B, C; scale the state and add the new input  #@compute
  Mamba: overwrite the state; it keeps the same size  #@store`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
d, channels, N = 4, 8, 4
keys, values = np.empty((0, d)), np.empty((0, d))
state = np.zeros((channels, N))
W_q, W_k, W_v = rng.normal(size=(3, d, d)) / 2
a = -np.arange(1.0, N + 1)

for t in range(10):
    x = rng.normal(size=d)
    keys = np.vstack([keys, x @ W_k])  #@store
    values = np.vstack([values, x @ W_v])  #@store
    scores = keys @ (x @ W_q) / np.sqrt(d)  #@read
    w = np.exp(scores - scores.max())
    o = (w / w.sum()) @ values  #@compute

    delta = np.log1p(np.exp(rng.normal(size=channels)))
    B, u = rng.normal(size=N), rng.normal(size=channels)
    state = np.exp(np.outer(delta, a)) * state + np.outer(delta * u, B)  #@compute
    print(t + 1, keys.size + values.size, state.size)`,
    },
  ],
  simplifications: [
    'One attention layer and one Mamba block with tiny, untrained weights.',
    'The Transformer side has no positional encoding, normalisation or residual connections.',
    'The NumPy sample shows single-head attention and the scan alone, without the convolution and gate.',
  ],
});
