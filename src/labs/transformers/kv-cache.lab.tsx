import { useMemo } from 'react';
import { PlaybackControls, ParameterSlider, Segmented, SeedControl } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { ChartData, Dot, Legend, Line, Plot } from '@/components/plot/Plot';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { kvCacheEquations } from '@/content/equations/inference';
import { decodeWithCache, decodeWithoutCache, initAttention } from '@/engine/attention';
import { kvCacheBytes } from '@/engine/complexity';
import { createRng, range, sum } from '@/engine/core';
import { tokenize, TOY_CORPUS } from '@/engine/sampling';
import { choice, defineConfig, num, seed } from '@/lib/config';
import { cx, fmt, fmtInt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { opRing, TokenBox } from './inference/shared';

interface Config {
  length: number;
  width: '4' | '8';
  heads: '1' | '2' | '4';
  seed: number;
}
const config = defineConfig<Config>({
  length: num(7, { min: 2, max: 12, integer: true }),
  width: choice(['4', '8'], '4'),
  heads: choice(['1', '2', '4'], '2'),
  seed: seed(3),
});

const STREAM = TOY_CORPUS.flatMap(tokenize);
const BYTES = 4;

function KvCache({ config: c, set }: LabProps<Config>) {
  const [activeOp] = useActiveOp();
  const d = Number(c.width);
  const heads = Number(c.heads);
  const tokens = useMemo(() => STREAM.slice(0, c.length), [c.length]);
  const r = useMemo(() => {
    const rng = createRng(c.seed);
    // One random vector per distinct word, so a repeated word has the same input.
    const table = new Map<string, number[]>();
    for (const t of tokens)
      if (!table.has(t))
        table.set(
          t,
          range(d).map(() => rng.normal()),
        );
    const x = tokens.map((t) => table.get(t) ?? []);
    const params = initAttention(d, c.seed);
    const cached = decodeWithCache(x, params, heads);
    const uncached = decodeWithoutCache(x, params, heads);
    const gap = Math.max(
      ...cached.flatMap((s, t) => s.output.map((v, j) => Math.abs(v - uncached[t]!.output[j]!))),
    );
    const running = (steps: typeof cached) =>
      steps.map((_, t) => sum(steps.slice(0, t + 1).map((s) => s.count.total)));
    const bytes = cached.map((s) =>
      kvCacheBytes({
        batch: 1,
        layers: 1,
        heads,
        n: s.tokens,
        headWidth: d / heads,
        bytesPerNumber: BYTES,
      }),
    );
    return { cached, uncached, gap, total: [running(cached), running(uncached)], bytes };
  }, [tokens, d, heads, c.seed]);
  const playback = usePlayback(c.length, { stepMs: 1500 });
  const t = playback.index;
  const now = r.cached[t]!;
  const full = r.uncached[t]!;
  const n = now.tokens;

  usePublish(
    useMemo(() => {
      const matrix = (id: string, data: number[][], op: string, note: string): NamedTensor => ({
        id,
        name: id,
        shape: [data.length, data[0]?.length ?? 0],
        axes: ['position', 'component'],
        data: data.flat(),
        role: id === 'o' ? 'output' : 'hidden',
        operationId: op,
        note,
      });
      return {
        symbols: {
          K: `${n}×${d}`,
          V: `${n}×${d}`,
          dk: String(d / heads),
          o: `${d} numbers after W_O`,
        },
        tensors: [
          matrix('K', now.keys, 'append', 'One row per position, all heads side by side.'),
          matrix('V', now.values, 'append', 'One row per position.'),
          matrix('q', [now.q], 'query', 'The new position only.'),
          matrix('o', [now.output], 'attend', 'The layer output for the new position.'),
        ],
      };
    }, [now, n, d, heads]),
  );

  const labels = tokens.slice(0, n).map((w, i) => `${w}, ${i === n - 1 ? 'new' : 'reused'}`);
  const curve = (k: 0 | 1) => r.total[k]!.map((v, i): [number, number] => [i + 1, v]);
  const last = c.length - 1;

  return (
    <LabLayout
      controls={
        <>
          <ParameterSlider
            label="Tokens to decode"
            value={c.length}
            min={2}
            max={12}
            step={1}
            digits={0}
            role="input"
            onChange={(length) => set({ length })}
          />
          <Segmented
            label="Model width"
            value={c.width}
            options={[
              { value: '4', label: '4' },
              { value: '8', label: '8' },
            ]}
            onChange={(width) => set({ width })}
          />
          <Segmented
            label="Heads"
            value={c.heads}
            options={[
              { value: '1', label: '1' },
              { value: '2', label: '2' },
              { value: '4', label: '4' },
            ]}
            onChange={(h) => set({ heads: h })}
          />
          <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
        </>
      }
      footer={
        <>
          <p className="text-base font-semibold">Multiply-adds added up over the steps</p>
          <Legend
            items={[
              { label: 'With cache', role: 'output' },
              { label: 'Without cache', role: 'param', style: 'dashed' },
            ]}
          />
          <Plot
            title="Total multiply-adds with and without the cache, by number of decoded tokens"
            x={[1, c.length]}
            y={[0, r.total[1]![last]! * 1.05]}
            height={240}
            xLabel="tokens decoded"
          >
            <Line points={curve(0)} role="output" />
            <Line points={curve(1)} role="param" style="dashed" />
            <Dot at={[t + 1, r.total[0]![t]!]} role="output" />
            <Dot at={[t + 1, r.total[1]![t]!]} role="param" hollow />
          </Plot>
          <ChartData
            caption="Totals after each step."
            columns={['Tokens', 'With cache', 'Without cache', 'Cache bytes']}
            rows={range(c.length).map((i) => [
              String(i + 1),
              fmtInt(r.total[0]![i]!),
              fmtInt(r.total[1]![i]!),
              fmtInt(r.bytes[i]!),
            ])}
          />
          <p className="text-base font-semibold">Memory held by the cache</p>
          <Plot
            title="Cache size in bytes, which grows by the same amount at every token"
            x={[1, c.length]}
            y={[0, r.bytes[last]! * 1.05]}
            height={200}
            xLabel="tokens cached"
            yLabel="bytes"
          >
            <Line points={r.bytes.map((v, i) => [i + 1, v])} role="hidden" />
            <Dot at={[t + 1, r.bytes[t]!]} role="hidden" />
          </Plot>
          <p className="max-w-[68ch] text-sm">
            Simplified memory model: one layer, one sequence, no batching, no preallocation, no
            shared or compressed heads. Bytes = 1 layer × {heads} heads × {n} tokens × {d / heads}{' '}
            numbers × 2 (keys and values) × {BYTES} bytes = {fmtInt(r.bytes[t]!)}.
          </p>
        </>
      }
    >
      <ol className="flex flex-wrap gap-1.5" aria-label="Tokens decoded so far">
        {tokens.map((w, i) => (
          <TokenBox key={i} token={w} tone={i < t ? 'plain' : i === t ? 'new' : 'outside'} />
        ))}
      </ol>
      <PlaybackControls
        playback={playback}
        unit="Token"
        describe={() =>
          n === 1
            ? `First token "${tokens[0]}": its key and value start the cache.`
            : `Token "${tokens[t]}": ${n - 1} cached ${n === 2 ? 'row is' : 'rows are'} reused and 1 new row is appended to K and to V.`
        }
      />
      <div className={cx('space-y-3 rounded-md', opRing(activeOp, 'append'))}>
        {(
          [
            ['Keys K', now.keys],
            ['Values V', now.values],
          ] as const
        ).map(([name, data]) => (
          <div key={name}>
            <p className="mb-1 text-sm font-semibold text-hidden">
              {name}, {n}×{d}
            </p>
            <MatrixGrid
              label={name}
              data={data}
              rowLabels={labels}
              highlight={(i) => i === n - 1}
              domain={2}
            />
          </div>
        ))}
      </div>
      <div className={cx('rounded-md', opRing(activeOp, 'query', 'attend'))}>
        <p className="mb-1 text-sm font-semibold">
          Attention of the new query "{tokens[t]}" over the cached rows
        </p>
        <MatrixGrid
          label="Attention weights of the new query"
          data={now.weights}
          role="output"
          rowLabels={now.weights.map((_, h) => `head ${h + 1}`)}
          colLabels={tokens.slice(0, n)}
          domain={1}
        />
      </div>
      <div>
        <p className="mb-1 text-sm font-semibold">Without a cache, this step would recompute</p>
        <ul className="flex flex-wrap gap-1 font-mono text-sm" aria-label="Rows recomputed">
          {tokens.slice(0, n).map((w, i) => (
            <li key={i} className="rounded border border-param px-2 py-0.5">
              k, v of {w}
            </li>
          ))}
          <li className="rounded border border-input px-2 py-0.5">q of {tokens[t]}</li>
        </ul>
        <p className="mt-1 max-w-[68ch] text-sm">
          That is {full.count.projectedVectors} projected rows instead of{' '}
          {now.count.projectedVectors}. The largest difference between the two outputs over all
          steps is {r.gap === 0 ? 'exactly 0' : fmt(r.gap, 1)}.
        </p>
      </div>
      <Readouts>
        <Readout
          label="This step, with cache"
          value={fmtInt(now.count.total)}
          role="output"
          hint="multiply-adds"
        />
        <Readout
          label="This step, without"
          value={fmtInt(full.count.total)}
          role="param"
          hint="multiply-adds"
        />
        <Readout label="So far, with cache" value={fmtInt(r.total[0]![t]!)} role="output" />
        <Readout label="So far, without" value={fmtInt(r.total[1]![t]!)} role="param" />
      </Readouts>
      <Callout>
        <p>
          Counts include the Q, K, V projections, the dot products, the weighted sum and the output
          projection W_O. Softmax and scaling are left out. A real model repeats this in every
          layer.
        </p>
      </Callout>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'kv-cache',
  title: 'The key-value cache',
  summary: 'Decode token by token and see which keys and values are reused.',
  config,
  Component: KvCache,
  presets: [
    { id: 'long', label: '12 tokens', config: { length: 12 } },
    { id: 'wide', label: 'Width 8, 4 heads', config: { width: '8', heads: '4' } },
  ],
  equations: kvCacheEquations,
  code: [
    {
      language: 'steps',
      code: `
Project the new token to a query  #@query
Project it to a key and a value and append both to the cache  #@append
Attend from the one query over every cached key  #@attend
Return the output row for the new position`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
d, n = 4, 6
X = rng.normal(size=(n, d))
WQ, WK, WV = (rng.normal(size=(d, d)) / 2 for _ in range(3))

def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()

K, V = np.empty((0, d)), np.empty((0, d))
for x in X:
    q = x @ WQ  #@query
    K = np.vstack([K, x @ WK])  #@append
    V = np.vstack([V, x @ WV])  #@append
    o = softmax(K @ q / np.sqrt(d)) @ V  #@attend

# the same as the last row of full causal attention
Q, Kf, Vf = X @ WQ, X @ WK, X @ WV
assert np.allclose(o, softmax(Kf @ Q[-1] / np.sqrt(d)) @ Vf)`,
      note: 'One head and no output projection, to keep it short.',
    },
  ],
  simplifications: [
    'One self-attention layer with random, untrained projections. In a deep model each layer keeps its own cache.',
    'The cache here is an array that grows. Real systems often reserve memory in advance and manage it in blocks.',
  ],
});
