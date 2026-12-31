import { useMemo } from 'react';
import { PlaybackControls, ParameterSlider, SeedControl } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { onlineSoftmaxEquation } from '@/content/equations/inference';
import {
  attentionTraffic,
  blockwiseAttention,
  scaledDotProductAttention,
  tileBytes,
} from '@/engine/attention';
import { createRng, range, sum } from '@/engine/core';
import { defineConfig, num, seed } from '@/lib/config';
import { cx, fmt, fmtInt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { opRing } from './inference/shared';

const D = 4;
const BYTES = 4;

interface Config {
  length: number;
  keyBlock: number;
  queryBlock: number;
  seed: number;
}
const size = (def: number) => num(def, { min: 1, max: 12, integer: true });
const config = defineConfig<Config>({
  length: num(8, { min: 4, max: 12, integer: true }),
  keyBlock: size(4),
  queryBlock: size(2),
  seed: seed(1),
});

const span = ([a, b]: [number, number], name: string) =>
  b - a === 1 ? `${name}${a + 1}` : `${name}${a + 1} to ${name}${b}`;

function Block({ name, detail, on }: { name: string; detail: string; on?: boolean }) {
  return (
    <li
      className={cx(
        'rounded-md border px-3 py-1.5',
        on ? 'border-2 border-hidden bg-hidden/10' : 'border-line',
      )}
    >
      <span className="block font-mono text-sm font-semibold">{name}</span>
      <span className="block text-sm text-muted">{detail}</span>
    </li>
  );
}

function FlashAttention({ config: c, set }: LabProps<Config>) {
  const [activeOp] = useActiveOp();
  const n = c.length;
  const keyBlock = Math.min(c.keyBlock, n);
  const queryBlock = Math.min(c.queryBlock, n);
  const r = useMemo(() => {
    const rng = createRng(c.seed);
    const matrix = () => range(n).map(() => range(D).map(() => rng.normal()));
    const [q, k, v] = [matrix(), matrix(), matrix()];
    const blocks = blockwiseAttention(q, k, v, { queryBlock, keyBlock, bytesPerNumber: BYTES });
    const dense = scaledDotProductAttention(q, k, v).output;
    const gap = Math.max(
      ...blocks.output.flatMap((row, i) => row.map((x, j) => Math.abs(x - dense[i]![j]!))),
    );
    const traffic = attentionTraffic({ n, d: D, queryBlock, keyBlock, bytesPerNumber: BYTES });
    return { ...blocks, dense, gap, formula: traffic };
  }, [c.seed, n, queryBlock, keyBlock]);
  const playback = usePlayback(r.tiles.length, { stepMs: 1600 });
  const tile = r.tiles[playback.index]!;
  const done = r.tiles.slice(0, playback.index + 1);
  const read = sum(done.map((t) => t.moved.read));
  const written = sum(done.map((t) => t.moved.written));
  const fits = tileBytes({ n, d: D, queryBlock, keyBlock, bytesPerNumber: BYTES });
  const denseTotal = r.formula.dense.read + r.formula.dense.written;
  const blockTotal = r.traffic.read + r.traffic.written;

  usePublish(
    useMemo(() => {
      const t = (
        id: string,
        data: number[][],
        op: string,
        axes: string[],
        note: string,
      ): NamedTensor => ({
        id,
        name: id,
        shape: [data.length, data[0]?.length ?? 0],
        axes,
        data: data.flat(),
        role: id === 'output' ? 'output' : 'hidden',
        operationId: op,
        note,
      });
      return {
        symbols: {
          S: `${tile.scores.length}×${tile.scores[0]?.length}`,
          m: 'per query, in the table',
          l: 'per query, in the table',
        },
        tensors: [
          t('S_ij', tile.scores, 'tile', ['query', 'key'], 'Scaled scores of this tile only.'),
          t(
            'm',
            tile.max.map((x) => [x]),
            'max',
            ['query', 'one'],
            'Running maximum.',
          ),
          t(
            'l',
            tile.sum.map((x) => [x]),
            'sum',
            ['query', 'one'],
            'Running sum.',
          ),
          t('output', tile.output, 'output', ['query', 'component'], 'Over the keys seen so far.'),
        ],
      };
    }, [tile]),
  );

  const seen = (query: number, key: number) =>
    done.some(
      (t) => query >= t.queries[0] && query < t.queries[1] && key >= t.keys[0] && key < t.keys[1],
    );
  const current = (query: number, key: number) =>
    query >= tile.queries[0] &&
    query < tile.queries[1] &&
    key >= tile.keys[0] &&
    key < tile.keys[1];

  return (
    <LabLayout
      controls={
        <>
          <ParameterSlider
            label="Sequence length N"
            value={n}
            min={4}
            max={12}
            step={1}
            digits={0}
            role="input"
            onChange={(length) => set({ length })}
          />
          <ParameterSlider
            label="Keys per block"
            value={keyBlock}
            min={1}
            max={n}
            step={1}
            digits={0}
            onChange={(v) => set({ keyBlock: v })}
          />
          <ParameterSlider
            label="Queries per block"
            value={queryBlock}
            min={1}
            max={n}
            step={1}
            digits={0}
            onChange={(v) => set({ queryBlock: v })}
          />
          <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
        </>
      }
      footer={
        <>
          <p className="text-base font-semibold">Running statistics for every query</p>
          <div
            className="overflow-x-auto"
            tabIndex={0}
            role="group"
            aria-label="Running statistics"
          >
            <table className="w-full font-mono text-sm tabular-nums">
              <caption className="mb-2 text-left font-sans text-muted">
                First component of each output row. The last two columns agree once every key block
                has been seen.
              </caption>
              <thead className="font-sans text-muted">
                <tr>
                  {[
                    ['Query', ''],
                    ['max m', 'max'],
                    ['sum ℓ', 'sum'],
                    ['Running output', 'output'],
                    ['Dense output', 'dense'],
                  ].map(([h, op]) => (
                    <th
                      key={h}
                      scope="col"
                      className={cx(
                        'px-2 py-1 text-right font-medium',
                        activeOp === op && 'bg-raised text-text',
                      )}
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {range(n).map((i) => (
                  <tr
                    key={i}
                    className={cx(
                      'border-t border-line text-right',
                      i >= tile.queries[0] && i < tile.queries[1] && 'bg-raised',
                    )}
                  >
                    <th scope="row" className="px-2 py-1 font-medium">
                      q{i + 1}
                    </th>
                    <td className="px-2">{fmt(tile.max[i]!, 3)}</td>
                    <td className="px-2">{fmt(tile.sum[i]!, 3)}</td>
                    <td className="px-2 text-output">
                      {tile.sum[i] === 0 ? 'none yet' : fmt(tile.output[i]![0]!, 4)}
                    </td>
                    <td className="px-2">{fmt(r.dense[i]![0]!, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="max-w-[68ch] text-sm" data-testid="equality">
            After the last tile, the largest difference from dense attention over all {n * D} output
            numbers is {fmt(r.gap, 1)}: rounding only. This is exact attention, not an
            approximation.
          </p>
          <p className="text-base font-semibold">The real hierarchy this stands for</p>
          <p className="max-w-[68ch] text-sm">
            Dao et al. (2022), section 2.1, describe an A100 GPU with 40 to 80 GB of high-bandwidth
            memory (HBM) at 1.5 to 2.0 TB/s, and 192 KB of on-chip SRAM in each of 108 streaming
            multiprocessors, at about 19 TB/s. These are their figures for that chip, not
            measurements made here.{' '}
            <a
              href="https://arxiv.org/abs/2205.14135"
              target="_blank"
              rel="noreferrer"
              className="underline underline-offset-4"
            >
              Read the paper
            </a>
            .
          </p>
        </>
      }
    >
      <Callout title="A teaching model, not a GPU kernel">
        <p>
          The arithmetic runs in JavaScript and the bytes are simulated. The attention is exact, and
          its number of floating-point operations still grows with N².
        </p>
      </Callout>
      <PlaybackControls
        playback={playback}
        unit="Tile"
        describe={() =>
          `Key block ${tile.j + 1} (${span(tile.keys, 'k')}) with query block ${tile.i + 1} (${span(tile.queries, 'q')}).${tile.loadsKeys ? ' The key and value block is copied in.' : ' The keys and values are already in fast memory.'}`
        }
      />
      <div className="grid gap-4 @md:grid-cols-2">
        <section aria-label="Slow memory" className="rounded-lg border border-line-strong p-3">
          <p className="mb-2 text-sm font-semibold">Slow memory: large</p>
          <ul className="space-y-1.5">
            <Block name={`Q, K, V, each ${n}×${D}`} detail="inputs" />
            <Block name={`O, ${n}×${D}`} detail="output so far" />
            <Block name={`m and ℓ, ${n} each`} detail="running statistics" />
          </ul>
          <p className="mt-2 text-sm text-muted">
            The {n}×{n} score matrix is never written here.
          </p>
        </section>
        <section
          aria-label="Fast memory"
          className={cx('rounded-lg border-2 border-hidden p-3', opRing(activeOp, 'load', 'tile'))}
        >
          <p className="mb-2 text-sm font-semibold">Fast memory: small</p>
          <ul className="space-y-1.5">
            <Block
              name={`K, V: ${span(tile.keys, 'k')}`}
              detail={tile.loadsKeys ? 'copied in now' : 'kept from the last tile'}
              on={tile.loadsKeys}
            />
            <Block
              name={`Q, O, m, ℓ: ${span(tile.queries, 'q')}`}
              detail="copied in now, written back after"
              on
            />
            <Block
              name={`scores ${tile.scores.length}×${tile.scores[0]!.length}`}
              detail="computed here, then dropped"
              on
            />
          </ul>
          <p className="mt-2 text-sm text-muted">This tile needs {fmtInt(fits)} bytes here.</p>
        </section>
      </div>
      <div>
        <p className="mb-1 text-sm">
          The score matrix as tiles: rows are queries, columns are keys. Filled cells are done, the
          framed tile is in fast memory now.
        </p>
        <div
          role="img"
          aria-label={`${done.length} of ${r.tiles.length} tiles processed`}
          className={cx('grid w-full max-w-72 gap-px rounded', opRing(activeOp, 'tile'))}
          style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}
        >
          {range(n).flatMap((q) =>
            range(n).map((k) => (
              <span
                key={`${q}-${k}`}
                className={cx(
                  'aspect-square border',
                  current(q, k)
                    ? 'border-text bg-hidden'
                    : seen(q, k)
                      ? 'border-hidden bg-hidden/35'
                      : 'border-line',
                )}
              />
            )),
          )}
        </div>
      </div>
      <Readouts>
        <Readout label="Read so far" value={`${fmtInt(read)} B`} />
        <Readout label="Written so far" value={`${fmtInt(written)} B`} />
        <Readout label="All tiles, total" value={`${fmtInt(blockTotal)} B`} role="hidden" />
        <Readout label="Dense, total" value={`${fmtInt(denseTotal)} B`} role="param" />
      </Readouts>
      <p className="max-w-[68ch] text-sm">
        {blockTotal < denseTotal
          ? `With these blocks, tiling moves ${fmt(denseTotal / blockTotal, 2)} times fewer bytes than the dense method.`
          : blockTotal === denseTotal
            ? 'With these blocks, both methods move the same number of bytes.'
            : 'These blocks are so small that tiling moves more bytes than the dense method: every key block reads and writes the output again. Use more keys per block.'}
      </p>
      <details className="max-w-[68ch] text-sm">
        <summary className="cursor-pointer text-muted">What the byte counts assume</summary>
        <p className="mt-1">
          {BYTES} bytes per number and head width {D}. Tiled: each key block copies K and V in once;
          each tile copies Q, O, m and ℓ in and writes O, m and ℓ out, as in Algorithm 1 of the
          paper. Dense: Q, K and V are read, the scores and weights are written to slow memory and
          read back, and the output is written, as in Algorithm 0. Fusing steps would change the
          dense count.
        </p>
      </details>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'flash-attention',
  title: 'Attention in tiles',
  summary: 'Compute exact attention block by block, without ever storing the score matrix.',
  config,
  Component: FlashAttention,
  presets: [
    { id: 'whole', label: 'One big tile', config: { keyBlock: 12, queryBlock: 12 } },
    { id: 'tiny', label: 'Tiny tiles', config: { keyBlock: 1, queryBlock: 1 } },
    { id: 'long', label: '12 tokens', config: { length: 12 } },
  ],
  equations: [onlineSoftmaxEquation],
  code: [
    {
      language: 'steps',
      code: `
For each block of keys and values, copy it to fast memory  #@load
For each block of queries, compute that tile of scores  #@tile
Update each query's running maximum  #@max
Rescale the old sum to the new maximum and add the new terms  #@sum
Blend the old output with this block's weighted values  #@output
Write the output and statistics back, and drop the scores`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
N, d, Bq, Bk = 8, 4, 2, 4
Q, K, V = (rng.normal(size=(N, d)) for _ in range(3))
m, l, O = np.full(N, -np.inf), np.zeros(N), np.zeros((N, d))

for j in range(0, N, Bk):
    Kj, Vj = K[j:j + Bk], V[j:j + Bk]  #@load
    for i in range(0, N, Bq):
        r = slice(i, i + Bq)
        S = Q[r] @ Kj.T / np.sqrt(d)  #@tile
        new_m = np.maximum(m[r], S.max(axis=1))  #@max
        P = np.exp(S - new_m[:, None])
        old = l[r] * np.exp(m[r] - new_m)  #@sum
        new_l = old + P.sum(axis=1)  #@sum
        O[r] = (old[:, None] * O[r] + P @ Vj) / new_l[:, None]  #@output
        m[r], l[r] = new_m, new_l

S = Q @ K.T / np.sqrt(d)
P = np.exp(S - S.max(axis=1, keepdims=True))
assert np.allclose(O, P / P.sum(axis=1, keepdims=True) @ V)`,
    },
  ],
  simplifications: [
    'One head, forward pass only, no mask or dropout. The paper also treats the backward pass.',
    'The fast memory is a picture: the lab reports what a tile needs but does not enforce a capacity.',
    'Real kernels run many threads in parallel and gain speed from how they use registers and memory, which is not modelled.',
  ],
});
