import { useMemo } from 'react';
import { PlaybackControls, ParameterSlider, Segmented, Select } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { ChartData, Dot, Legend, Line, Plot } from '@/components/plot/Plot';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { complexityEquations } from '@/content/equations/inference';
import { headSplitError } from '@/engine/attention';
import {
  attentionMultiplyAdds,
  BYTES_PER_NUMBER,
  ffnMultiplyAdds,
  kvCacheBytes,
  scoreEntries,
  scoreMatrixBytes,
  type Precision,
} from '@/engine/complexity';
import { linspace, range } from '@/engine/core';
import { choice, defineConfig, num } from '@/lib/config';
import { cx, fmtInt } from '@/lib/format';
import { usePlayback, useWidth } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { fmtBytes, fmtCount, fmtShort, opRing, unitName, unitOf } from './inference/shared';

const WIDTHS = ['256', '512', '768', '1024', '2048', '4096'] as const;

interface Config {
  length: number;
  heads: number;
  batch: number;
  layers: number;
  width: (typeof WIDTHS)[number];
  precision: Precision;
  axes: 'linear' | 'log';
}
const config = defineConfig<Config>({
  length: num(4096, { min: 64, max: 131_072, integer: true }),
  heads: num(16, { min: 1, max: 64, integer: true }),
  batch: num(1, { min: 1, max: 64, integer: true }),
  layers: num(32, { min: 1, max: 96, integer: true }),
  width: choice(WIDTHS, '1024'),
  precision: choice(['fp32', 'fp16', 'bf16', 'int8'], 'fp16'),
  axes: choice(['linear', 'log'], 'linear'),
});

/** Squares whose sides are proportional to n/8, n/4, n/2 and n, so their areas are the matrices. */
function Squares({ sizes, shown, max }: { sizes: number[]; shown: number; max: number }) {
  const [ref, width] = useWidth<HTMLDivElement>(320);
  const side = Math.min(width, 300);
  return (
    <div ref={ref} className="w-full min-w-0">
      <svg
        width={side}
        height={side}
        role="img"
        aria-label={`Score matrices for up to ${fmtInt(sizes[shown] ?? 0)} tokens, drawn to scale`}
        className="block"
      >
        {range(shown + 1)
          .reverse()
          .map((i) => {
            const s = ((sizes[i] ?? 0) / max) * Math.max(0, side - 2);
            return (
              <g key={i}>
                <rect
                  x={1}
                  y={1}
                  width={s}
                  height={s}
                  fill="var(--hidden)"
                  fillOpacity={0.14}
                  stroke="var(--hidden)"
                  strokeWidth={i === shown ? 3 : 1.5}
                />
                {s > 34 && (
                  <text x={s - 5} y={s - 7} textAnchor="end" fontSize={14} fill="var(--text)">
                    {fmtInt(sizes[i] ?? 0)}
                  </text>
                )}
              </g>
            );
          })}
      </svg>
    </div>
  );
}

function Complexity({ config: c, set }: LabProps<Config>) {
  const [activeOp] = useActiveOp();
  const d = Number(c.width);
  const bytesPerNumber = BYTES_PER_NUMBER[c.precision];
  const splitError = headSplitError(d, c.heads);
  const n = c.length;
  const sizes = useMemo(() => [8, 4, 2, 1].map((k) => Math.round(n / k)), [n]);
  const playback = usePlayback(sizes.length, { initial: sizes.length - 1 });
  const shown = sizes[playback.index]!;

  const at = useMemo(() => {
    const base = { batch: c.batch, heads: c.heads, bytesPerNumber };
    return (len: number) => ({
      scores: scoreMatrixBytes({ ...base, n: len }),
      cache: splitError
        ? 0
        : kvCacheBytes({ ...base, n: len, layers: c.layers, headWidth: d / c.heads }),
    });
  }, [c.batch, c.heads, c.layers, d, bytesPerNumber, splitError]);
  const here = at(shown);
  const full = at(n);
  const work = useMemo(
    () =>
      splitError
        ? null
        : {
            attention: attentionMultiplyAdds({
              n: shown,
              dModel: d,
              heads: c.heads,
              headWidth: d / c.heads,
            }),
            ffn: ffnMultiplyAdds({ n: shown, dModel: d, dFF: 4 * d }),
          },
    [shown, d, c.heads, splitError],
  );

  usePublish(
    useMemo(
      () => ({
        symbols: {
          n: fmtInt(shown),
          h: String(c.heads),
          B: String(c.batch),
          L: String(c.layers),
          b: String(bytesPerNumber),
          S: fmtBytes(here.scores),
          C: splitError ? 'undefined' : fmtBytes(here.cache),
          d: String(d),
          dh: splitError ? 'undefined' : String(d / c.heads),
          M: work ? fmtCount(work.attention.total) : 'undefined',
        },
      }),
      [shown, c, bytesPerNumber, here.scores, here.cache, splitError, d, work],
    ),
  );

  const log = c.axes === 'log';
  const lengths = useMemo(
    () =>
      log
        ? linspace(Math.log2(n / 64), Math.log2(n), 40).map((e) => Math.max(1, Math.round(2 ** e)))
        : [1, ...linspace(n / 40, n, 40).map(Math.round)],
    [n, log],
  );
  const unit = unitOf(Math.max(full.scores, full.cache));
  const series = lengths.map((len) => ({ len, ...at(len) }));
  const x = (len: number) => (log ? Math.log2(len) : len);
  const y = (bytes: number) => (log ? Math.log10(bytes) : bytes / 1024 ** unit);
  const points = (f: (p: (typeof series)[number]) => number) =>
    series.map((p): [number, number] => [x(p.len), y(f(p))]);
  const values = series.flatMap((p) => (p.cache ? [p.scores, p.cache] : [p.scores]));
  const domainY: [number, number] = log
    ? [Math.floor(y(Math.min(...values))), Math.ceil(y(Math.max(...values)))]
    : [0, y(Math.max(...values)) * 1.05];
  // A straight line that meets the score curve at n / 4, to set linear growth against quadratic.
  const reference = at(n / 4 >= 1 ? Math.round(n / 4) : 1).scores / Math.round(n / 4);

  return (
    <LabLayout
      controls={
        <>
          <ParameterSlider
            label="Sequence length n"
            value={n}
            min={64}
            max={131072}
            log
            digits={0}
            role="input"
            onChange={(v) => set({ length: Math.round(v) })}
          />
          <ParameterSlider
            label="Heads"
            value={c.heads}
            min={1}
            max={64}
            step={1}
            digits={0}
            onChange={(heads) => set({ heads })}
          />
          <ParameterSlider
            label="Batch size"
            value={c.batch}
            min={1}
            max={64}
            step={1}
            digits={0}
            onChange={(batch) => set({ batch })}
          />
          <ParameterSlider
            label="Layers"
            value={c.layers}
            min={1}
            max={96}
            step={1}
            digits={0}
            onChange={(layers) => set({ layers })}
          />
          <Select
            label="Model width d"
            value={c.width}
            options={WIDTHS.map((w) => ({ value: w, label: w }))}
            onChange={(width) => set({ width })}
          />
          <Select
            label="Precision"
            value={c.precision}
            options={[
              { value: 'fp32', label: 'fp32, 4 bytes' },
              { value: 'fp16', label: 'fp16, 2 bytes' },
              { value: 'bf16', label: 'bf16, 2 bytes' },
              { value: 'int8', label: 'int8, 1 byte' },
            ]}
            onChange={(precision) => set({ precision })}
          />
        </>
      }
      footer={
        <>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-base font-semibold">Memory against sequence length</p>
            <Segmented
              label="Axes"
              value={c.axes}
              options={[
                { value: 'linear', label: 'Linear' },
                { value: 'log', label: 'Log' },
              ]}
              onChange={(axes) => set({ axes })}
            />
          </div>
          <Legend
            items={[
              { label: 'Score matrices, one layer (quadratic)', role: 'hidden' },
              { label: 'KV cache, all layers (linear)', role: 'param', style: 'dashed' },
              { label: 'Linear growth, matched to the scores at n / 4', style: 'dotted' },
            ]}
          />
          <Plot
            title={`Score matrix and cache memory against sequence length, ${c.axes} axes`}
            x={[x(lengths[0]!), x(n) * (log ? 1.005 : 1.02)]}
            y={domainY}
            height={300}
            xLabel={log ? 'log₂ of n' : 'n (tokens)'}
            yLabel={log ? 'log₁₀ of bytes' : unitName(unit)}
          >
            <Line points={points((p) => reference * p.len)} color="var(--muted)" style="dotted" />
            <Line points={points((p) => p.scores)} role="hidden" />
            {!splitError && (
              <Line points={points((p) => p.cache)} role="param" style="dashed" width={3} />
            )}
            <Dot at={[x(shown), y(here.scores)]} role="hidden" />
          </Plot>
          <ChartData
            caption="Memory by sequence length."
            columns={['n', 'Score matrices', 'KV cache']}
            maxRows={12}
            rows={series.map((p) => [
              fmtInt(p.len),
              fmtBytes(p.scores),
              splitError ? 'undefined' : fmtBytes(p.cache),
            ])}
          />
        </>
      }
    >
      <Callout title="These are sizes, not speeds">
        <p>
          Asymptotic cost is not a wall-clock prediction: hardware, memory movement and software
          decide the time. Implementations such as FlashAttention never store the score matrix, and
          still compute exact attention.
        </p>
      </Callout>
      {splitError && (
        <Callout tone="error" title="This head count does not divide the width">
          <p>{splitError}</p>
          <p>The score matrices are still defined. Head width, cache size and work are not.</p>
        </Callout>
      )}
      <div className={cx('rounded-md', opRing(activeOp, 'scores'))}>
        <p className="mb-2 text-sm">
          One score matrix, {fmtInt(shown)} × {fmtInt(shown)}. Doubling n gives four times the area.
        </p>
        <Squares sizes={sizes} shown={playback.index} max={n} />
      </div>
      <PlaybackControls
        playback={playback}
        unit="Size"
        describe={(i) =>
          `n = ${fmtInt(sizes[i]!)}: ${fmtCount(sizes[i]! ** 2)} entries in each score matrix.`
        }
      />
      <Readouts>
        <Readout
          label="Score entries, one layer"
          value={fmtShort(scoreEntries({ batch: c.batch, heads: c.heads, n: shown }))}
        />
        <Readout
          label="Score memory, one layer"
          value={fmtBytes(here.scores)}
          role="hidden"
          hint={`${fmtBytes(here.scores * c.layers)} if all ${c.layers} layers are kept`}
        />
        <Readout
          label={
            <span className={cx('rounded-sm', opRing(activeOp, 'cache'))}>
              KV cache, all layers
            </span>
          }
          value={splitError ? 'undefined' : fmtBytes(here.cache)}
          role="param"
        />
        <Readout
          label={
            <span className={cx('rounded-sm', opRing(activeOp, 'flops'))}>
              Attention multiply-adds
            </span>
          }
          value={work ? fmtShort(work.attention.total) : 'undefined'}
          hint="one layer, one sequence"
        />
        <Readout
          label="Feed-forward multiply-adds"
          value={work ? fmtShort(work.ffn) : 'undefined'}
          hint="inner width 4d"
        />
      </Readouts>
      {work && (
        <p className="max-w-[68ch] text-sm">
          Of the attention work, {fmtCount(work.attention.projections)} multiply-adds are in the
          four projections (linear in n) and{' '}
          {fmtCount(work.attention.scores + work.attention.weightedValues)} in the scores and
          weighted sums (quadratic in n).
        </p>
      )}
      <p className="text-sm text-muted">1 KiB is 1,024 bytes.</p>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'attention-complexity',
  title: 'Cost and memory of attention',
  summary:
    'Grow the sequence and compare what grows with its square and what grows with its length.',
  config,
  Component: Complexity,
  presets: [
    { id: 'short', label: '512 tokens', config: { length: 512 } },
    { id: 'long', label: '128K tokens', config: { length: 131_072 } },
    { id: 'log', label: 'Log axes', config: { axes: 'log' } },
    { id: 'uneven', label: 'Uneven split', config: { heads: 12 } },
  ],
  equations: complexityEquations,
  code: [
    {
      language: 'steps',
      code: `
Score matrices: batch x heads x n x n x bytes  #@scores
KV cache: batch x layers x heads x n x head width x 2 x bytes  #@cache
Attention work: four projections plus two n x n x d products  #@flops`,
    },
    {
      language: 'numpy',
      code: `
B, L, h, n, d, b = 1, 32, 16, 4096, 1024, 2
score_bytes = B * h * n * n * b  #@scores
cache_bytes = B * L * h * n * (d // h) * 2 * b  #@cache
multiply_adds = 4 * n * d * d + 2 * n * n * d  #@flops
print(score_bytes / 2**20, "MiB")   # 512.0 MiB
print(cache_bytes / 2**20, "MiB")   # 512.0 MiB`,
    },
  ],
  simplifications: [
    'Every head has its own keys and values, of width d / heads. Grouped or multi-query attention stores fewer.',
    'Activations, weights, gradients and framework overhead are not counted.',
    'The feed-forward count assumes two matrices with an inner width of 4d.',
  ],
});
