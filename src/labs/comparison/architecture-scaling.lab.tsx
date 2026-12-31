import { useMemo } from 'react';
import { ParameterSlider, Segmented, Select, Toggle } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { Dot, Legend, Line, Plot, PlotLabel } from '@/components/plot/Plot';
import { Callout } from '@/components/ui/misc';
import { scalingEquations } from '@/content/equations/comparison';
import { headSplitError } from '@/engine/attention';
import { BYTES_PER_NUMBER, type Precision } from '@/engine/complexity';
import {
  assumptions,
  autoDtRank,
  crossoverLength,
  heldInTraining,
  keptAtInference,
  lastTokenWork,
  logLengths,
  mambaWork,
  parameterCounts,
  scalingCurve,
  transformerWork,
  type Dimensions,
  type Metric,
  type Mode,
} from '@/engine/comparison';
import { bool, choice, defineConfig, num } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { Caveat } from './shared';

const MAX_LENGTH = 65536;
const WIDTHS = ['64', '128', '256', '512', '1024', '2048', '4096'] as const;
const HEAD_COUNTS = ['1', '2', '4', '8', '12', '16', '32'] as const;
const STATES = ['4', '8', '16', '32', '64', '128'] as const;
const DCONV = 4;

interface Config {
  length: number;
  batch: number;
  dModel: (typeof WIDTHS)[number];
  heads: (typeof HEAD_COUNTS)[number];
  dState: (typeof STATES)[number];
  expand: '1' | '2' | '4';
  blocks: '1' | '2';
  precision: Precision;
  mode: Mode;
  axes: 'log' | 'linear';
  keepRecomputable: boolean;
}

const config = defineConfig<Config>({
  length: num(1024, { min: 1, max: MAX_LENGTH, integer: true }),
  batch: num(1, { min: 1, max: 64, integer: true }),
  dModel: choice(WIDTHS, '256'),
  heads: choice(HEAD_COUNTS, '8'),
  dState: choice(STATES, '16'),
  expand: choice(['1', '2', '4'], '2'),
  blocks: choice(['1', '2'], '2'),
  precision: choice(['fp32', 'fp16', 'bf16', 'int8'], 'bf16'),
  mode: choice(['inference', 'training'], 'inference'),
  axes: choice(['log', 'linear'], 'log'),
  keepRecomputable: bool(false),
});

const options = <T extends string>(xs: readonly T[]) => xs.map((x) => ({ value: x, label: x }));
const whole = (n: number) => n.toLocaleString('en-US');
const SUPERSCRIPT = '⁰¹²³⁴⁵⁶⁷⁸⁹';
const powerOfTen = (e: number) =>
  Number.isInteger(e)
    ? `10${[...String(e)].map((c) => SUPERSCRIPT[Number(c)] ?? '').join('')}`
    : '';

const SCALES = [
  { at: 1e12, name: 'trillions' },
  { at: 1e9, name: 'billions' },
  { at: 1e6, name: 'millions' },
  { at: 1e3, name: 'thousands' },
  { at: 1, name: '' },
];

function Curve({
  dims,
  c,
  metric,
  cross,
}: {
  dims: Dimensions;
  c: Config;
  metric: Metric;
  cross: number | null;
}) {
  const [active] = useActiveOp();
  const log = c.axes === 'log';
  const max = Math.min(MAX_LENGTH, Math.max(2048, dims.length * 2));
  const lengths = log
    ? logLengths(max)
    : [...new Set([1, ...Array.from({ length: 60 }, (_, i) => Math.ceil(((i + 1) * max) / 60))])];
  const points = scalingCurve(dims, c.mode, metric, lengths, c.keepRecomputable);
  const [now] = scalingCurve(dims, c.mode, metric, [dims.length], c.keepRecomputable);
  if (!now) return null;
  const values = points.flatMap((p) => [p.transformer, p.mamba]);
  const peak = Math.max(...values);
  const unit = SCALES.find((s) => peak >= s.at) ?? { at: 1, name: '' };
  const name = metric === 'work' ? 'multiply-adds' : 'bytes';
  const x = (L: number) => (log ? Math.log10(L) : L);
  const y = (v: number) => (log ? Math.log10(v) : v / unit.at);
  const yRange: [number, number] = log
    ? [Math.floor(Math.log10(Math.min(...values))), Math.ceil(Math.log10(peak))]
    : [0, (peak / unit.at) * 1.08];
  const title =
    metric === 'work'
      ? c.mode === 'inference'
        ? 'Multiply-adds to process L tokens one at a time'
        : 'Multiply-adds of one forward pass'
      : c.mode === 'inference'
        ? 'Bytes kept between tokens'
        : 'Bytes of intermediates in a forward pass';
  const activeSeries =
    active === 'transformer' || active === 'cache'
      ? 'transformer'
      : active === 'mamba' || active === 'state'
        ? 'mamba'
        : null;
  const width = (s: 'transformer' | 'mamba') => (activeSeries === s ? 4.5 : 2.5);
  const showCross = cross !== null && cross > 1 && cross <= max;
  return (
    <figure className="min-w-0 space-y-1">
      <figcaption className="font-semibold">{title}</figcaption>
      <p className="text-sm text-muted">
        {log
          ? 'Both axes are logarithmic.'
          : `Both axes are linear${unit.name ? `; counts in ${unit.name} of ${name}` : ''}.`}
      </p>
      <Plot
        title={`${title} against sequence length`}
        x={log ? [0, Math.log10(max)] : [0, max]}
        y={yRange}
        height={300}
        xLabel="sequence length L"
        xTickFormat={log ? powerOfTen : undefined}
        yTickFormat={log ? powerOfTen : undefined}
      >
        {showCross && (
          <Line
            points={[
              [x(cross), yRange[0]],
              [x(cross), yRange[1]],
            ]}
            color="var(--line-strong)"
            style="dotted"
          />
        )}
        <Line
          points={points.map((p) => [x(p.length), y(p.transformer)])}
          color="var(--text)"
          width={width('transformer')}
        />
        <Line
          points={points.map((p) => [x(p.length), y(p.mamba)])}
          color="var(--muted)"
          style="dashed"
          width={width('mamba')}
        />
        <Dot at={[x(dims.length), y(now.transformer)]} color="var(--text)" />
        <Dot at={[x(dims.length), y(now.mamba)]} color="var(--muted)" hollow />
        {showCross && (
          <PlotLabel
            at={[x(cross), yRange[1]]}
            // Left of the line near the right edge, where it would be cut off.
            dx={x(cross) > 0.6 * x(max) ? -82 : 5}
            dy={32}
          >
            {`L = ${whole(cross)}`}
          </PlotLabel>
        )}
      </Plot>
      <p className="text-sm">
        {cross === null
          ? 'Under these assumptions the Transformer count is never the larger one.'
          : cross === 1
            ? 'Under these assumptions the Transformer count is the larger one at every length.'
            : `Under these assumptions the Transformer count is the larger one from L = ${whole(cross)}; at L = ${whole(cross - 1)} and below it is not.`}
      </p>
    </figure>
  );
}

function Lab({ config: c, set }: LabProps<Config>) {
  const splitError = headSplitError(Number(c.dModel), Number(c.heads));
  const [active] = useActiveOp();
  const r = useMemo(() => {
    const dims: Dimensions = {
      length: c.length,
      batch: c.batch,
      dModel: Number(c.dModel),
      heads: Number(c.heads),
      dFF: 4 * Number(c.dModel),
      dState: Number(c.dState),
      expand: Number(c.expand),
      dConv: DCONV,
      dtRank: autoDtRank(Number(c.dModel)),
      mambaBlocks: Number(c.blocks),
      bytesPerNumber: BYTES_PER_NUMBER[c.precision],
    };
    if (headSplitError(dims.dModel, dims.heads)) return null;
    const held =
      c.mode === 'inference' ? keptAtInference(dims) : heldInTraining(dims, c.keepRecomputable);
    return {
      dims,
      held,
      transformer: transformerWork(dims, c.mode),
      mamba: mambaWork(dims),
      last: lastTokenWork(dims),
      parameters: parameterCounts(dims),
      cross: {
        work: crossoverLength(dims, c.mode, 'work', c.keepRecomputable),
        memory: crossoverLength(dims, c.mode, 'memory', c.keepRecomputable),
      },
    };
  }, [c]);

  usePublish(
    useMemo(
      () =>
        r
          ? {
              symbols: {
                L: whole(r.dims.length),
                d: String(r.dims.dModel),
                f: String(r.dims.dFF),
                D: String(r.dims.expand * r.dims.dModel),
                N: String(r.dims.dState),
                n: String(r.dims.mambaBlocks),
                T: whole(r.transformer.total),
                M: whole(r.mamba.total),
                cache: whole(keptAtInference(r.dims).transformer.numbers),
                state: whole(keptAtInference(r.dims).mamba.numbers),
              },
            }
          : {},
      [r],
    ),
  );

  const rows = r
    ? [
        {
          label: c.mode === 'inference' ? 'Multiply-adds for all L tokens' : 'Multiply-adds',
          t: r.transformer.total,
          m: r.mamba.total,
          ops: ['transformer', 'mamba'],
        },
        ...(c.mode === 'inference'
          ? [
              {
                label: 'Multiply-adds for token L alone, one sequence',
                t: r.last.transformer,
                m: r.last.mamba,
                ops: [],
              },
            ]
          : []),
        {
          label: c.mode === 'inference' ? 'Numbers kept between tokens' : 'Numbers held',
          t: r.held.transformer.numbers,
          m: r.held.mamba.numbers,
          ops: ['cache', 'state'],
        },
        {
          label: `Bytes at ${c.precision}`,
          t: r.held.transformer.bytes,
          m: r.held.mamba.bytes,
          ops: ['cache', 'state'],
        },
        { label: 'Parameters', t: r.parameters.transformer, m: r.parameters.mamba, ops: [] },
      ]
    : [];

  const select = <K extends 'dModel' | 'heads' | 'dState'>(
    key: K,
    label: string,
    values: readonly Config[K][],
  ) => (
    <Select
      label={label}
      value={c[key]}
      options={options(values)}
      onChange={(v) => set({ [key]: v })}
    />
  );

  return (
    <LabLayout
      controls={
        <div className="space-y-4">
          <Segmented
            label="View"
            value={c.mode}
            options={[
              { value: 'inference', label: 'Inference' },
              { value: 'training', label: 'Training' },
            ]}
            onChange={(mode) => set({ mode })}
          />
          <ParameterSlider
            label="Sequence length L"
            value={c.length}
            min={1}
            max={MAX_LENGTH}
            log
            digits={0}
            role="input"
            onChange={(v) => set({ length: Math.round(v) })}
          />
          <ParameterSlider
            label="Batch size"
            value={c.batch}
            min={1}
            max={64}
            step={1}
            digits={0}
            role="input"
            onChange={(batch) => set({ batch })}
          />
          <div className="grid grid-cols-2 gap-3">
            {select('dModel', 'Width d', WIDTHS)}
            {select('heads', 'Heads', HEAD_COUNTS)}
            {select('dState', 'State size N', STATES)}
            <Select
              label="Expansion E"
              value={c.expand}
              options={options(['1', '2', '4'] as const)}
              onChange={(expand) => set({ expand })}
            />
          </div>
          <Segmented
            label="Mamba blocks"
            value={c.blocks}
            options={options(['1', '2'] as const)}
            onChange={(blocks) => set({ blocks })}
          />
          <Select
            label="Number format"
            value={c.precision}
            options={options(Object.keys(BYTES_PER_NUMBER) as Precision[])}
            onChange={(precision) => set({ precision })}
          />
          <Segmented
            label="Axes"
            value={c.axes}
            options={[
              { value: 'log', label: 'Log' },
              { value: 'linear', label: 'Linear' },
            ]}
            onChange={(axes) => set({ axes })}
          />
          {c.mode === 'training' && (
            <Toggle
              label="Store what kernels recompute"
              hint="Score matrices and expanded scan states"
              checked={c.keepRecomputable}
              onChange={(keepRecomputable) => set({ keepRecomputable })}
            />
          )}
        </div>
      }
      footer={
        r && (
          <>
            <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Exact counts">
              <table className="w-full text-sm">
                <caption className="mb-1 text-left font-semibold">
                  {`Exact counts at L = ${whole(c.length)}, batch ${c.batch}`}
                </caption>
                <thead>
                  <tr className="text-right">
                    <th scope="col" className="py-1 pr-3 text-left font-medium text-muted">
                      Quantity
                    </th>
                    <th scope="col" className="px-2 py-1">
                      Transformer
                    </th>
                    <th scope="col" className="py-1 pl-2">
                      Mamba
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr
                      key={row.label}
                      className={cx(
                        'border-t border-line text-right',
                        row.ops.includes(active ?? '') && 'bg-raised',
                      )}
                    >
                      <th scope="row" className="py-1 pr-3 text-left font-normal">
                        {row.label}
                      </th>
                      <td className="px-2 py-1 font-mono tabular-nums">{whole(row.t)}</td>
                      <td className="py-1 pl-2 font-mono tabular-nums">{whole(row.m)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="grid gap-6 text-sm @2xl:grid-cols-2">
              {(['transformer', 'mamba'] as const).map((who) => {
                const title = who === 'transformer' ? 'Transformer' : 'Mamba';
                return (
                  <section key={who} aria-label={`${title} parts`}>
                    <p className="font-semibold">{`${title}: where the counts come from`}</p>
                    <ul className="mt-1">
                      {[
                        ...r[who].parts.map((p) => ({ ...p, unit: 'multiply-adds' })),
                        ...r.held[who].items.map((p) => ({ ...p, unit: 'numbers held' })),
                      ].map((p) => (
                        <li
                          key={p.label + p.unit}
                          className="flex flex-wrap justify-between gap-x-3 border-t border-line py-1"
                        >
                          <span>
                            {p.label} <span className="text-muted">({p.formula})</span>
                          </span>
                          <span className="ml-auto font-mono tabular-nums">
                            {whole(p.count)} {p.unit === 'numbers held' ? 'held' : ''}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </section>
                );
              })}
            </div>
            <p className="max-w-[68ch] text-sm">
              In the Mamba formulas, per block and per token: D = E × d, r = dt_rank = ⌈d / 16⌉.
              Totals multiply by the number of blocks, L and the batch size.
            </p>
            <Caveat
              topic="the counts"
              assumptions={assumptions(r.dims, c.mode, c.keepRecomputable)}
            />
          </>
        )
      }
    >
      {splitError && (
        <Callout tone="error" title="These sizes do not fit together">
          <p>{splitError}</p>
          <p className="mt-1">Choose another number of heads or another width.</p>
        </Callout>
      )}
      {r && (
        <>
          <Legend
            items={[
              { label: 'Transformer layer', color: 'var(--text)' },
              {
                label: `${c.blocks} Mamba ${c.blocks === '1' ? 'block' : 'blocks'}`,
                color: 'var(--muted)',
                style: 'dashed',
              },
            ]}
          />
          <Curve dims={r.dims} c={c} metric="work" cross={r.cross.work} />
          <Curve dims={r.dims} c={c} metric="memory" cross={r.cross.memory} />
          {c.mode === 'training' && !c.keepRecomputable && (
            <p className="text-sm">
              The score matrix need not be stored: FlashAttention computes the same result without
              it. The work stays quadratic; the memory does not have to.
            </p>
          )}
          <p className="text-sm">
            At short lengths the terms that are linear in L dominate. At L = {whole(c.length)} the
            attention scores are{' '}
            {fmt((100 * (r.transformer.parts[1]?.count ?? 0)) / r.transformer.total, 1)}% of the
            Transformer layer’s multiply-adds.
          </p>
        </>
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'architecture-scaling',
  title: 'Work and memory as sequences grow',
  summary: 'Multiply-adds and memory of a Transformer layer and of Mamba blocks, with every count.',
  config,
  Component: Lab,
  presets: [
    { id: 'default', label: 'Width 256', config: {} },
    { id: 'short', label: 'Short sequence', config: { length: 16 } },
    { id: 'long', label: 'Long sequence', config: { length: 32768 } },
    { id: 'large', label: 'Large model', config: { dModel: '2048', heads: '16' } },
    {
      id: 'training',
      label: 'Training, nothing recomputed',
      config: { mode: 'training', keepRecomputable: true },
    },
  ],
  equations: scalingEquations,
  code: [
    {
      language: 'numpy',
      note: 'Inference counts for one layer against two blocks, at the default sizes.',
      code: `
import numpy as np

L, B, d, h, d_ff = 1024, 1, 256, 8, 1024
N, E, d_conv, blocks = 16, 2, 4, 2
D, r = E * d, int(np.ceil(d / 16))

t = np.arange(1, L + 1)
# Transformer, one token at a time: projections, causal scores and sums, feed-forward
transformer = int(B * np.sum(4 * d * d + 2 * t * d + 2 * d * d_ff))  #@transformer
# Mamba: the same work at every position
per_block = (2 * d * D + D * d_conv + D * (r + 2 * N) + r * D
             + 5 * D * N + 2 * D + D * d)  #@mamba
mamba = B * blocks * L * per_block

cache = B * 2 * L * d  #@cache
state = B * blocks * D * (N + d_conv)  #@state

print(transformer, mamba, cache, state)
assert (transformer, mamba, cache, state) == (1074003968, 962592768, 524288, 20480)`,
    },
  ],
  simplifications: [
    'Counts of arithmetic and of stored numbers, not measurements of time or of a real program’s memory.',
    'One layer only. A real model has many, plus embeddings and an output layer.',
    'The feed-forward width is 4d, d_conv is 4 and dt_rank is ⌈d / 16⌉.',
  ],
});
