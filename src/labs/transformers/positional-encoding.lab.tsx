import { useId, useMemo } from 'react';
import { ParameterSlider, Segmented, Toggle } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Arrow, ChartData, Dot, Legend, Line, Plot, PlotLabel } from '@/components/plot/Plot';
import { Button } from '@/components/ui/Button';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import {
  learnedPositionEquation,
  ropeEquation,
  sinusoidalEquation,
} from '@/content/equations/positional';
import {
  addLearnedPositions,
  applyRope,
  learnedPositionError,
  permutationTrace,
  ropePair,
  ropeThetas,
  sinusoidalEncoding,
  sinusoidalValue,
  sinusoidFrequency,
} from '@/engine/attention';
import { createRng, linspace, range } from '@/engine/core';
import { addMatrices } from '@/engine/linear-algebra';
import { bool, choice, defineConfig, mat, num, seed, vec } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { useWidth } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { cellText } from './attention/cell';
import { embedWord } from './attention/toy';

type Mode = 'sinusoidal' | 'learned' | 'rope';
const WIDTHS = ['4', '8', '16'] as const;

interface Config {
  mode: Mode;
  length: number;
  dModel: (typeof WIDTHS)[number];
  pair: number;
  position: number;
  table: number[][];
  tokens: number;
  q: number[];
  k: number[];
  m: number;
  n: number;
  ropePairIndex: number;
  withPositions: boolean;
  shuffle: number;
}

const LONGEST = 8;
const DEFAULT_TABLE = [
  [0.5, 0, 0, 0],
  [0, 0.5, 0, 0],
  [0, 0, 0.5, 0],
  [0, 0, 0, 0.5],
  [-0.5, 0, 0, 0],
  [0, -0.5, 0, 0],
];
/** A repeated word, so that without positions two rows are identical. */
const SENTENCE = ['the', 'cat', 'saw', 'the', 'dog', 'sat', 'down', 'the'];
const ORDER_TOKENS = SENTENCE.slice(0, 4);
/** RoPE pairs are taken from a vector of this width, giving theta = 1, 0.1, 0.01 and 0.001. */
const ROPE_WIDTH = 8;
const MAX_ROPE_POSITION = 40;

const config = defineConfig<Config>({
  mode: choice(['sinusoidal', 'learned', 'rope'], 'sinusoidal'),
  length: num(32, { min: 4, max: 64, integer: true }),
  dModel: choice(WIDTHS, '8'),
  pair: num(0, { min: 0, max: 7, integer: true }),
  position: num(3, { min: 0, max: 63, integer: true }),
  table: mat(DEFAULT_TABLE, { min: -3, max: 3 }),
  tokens: num(4, { min: 1, max: LONGEST, integer: true }),
  q: vec([2, 0.5], { min: -3, max: 3 }),
  k: vec([1, 1.5], { min: -3, max: 3 }),
  m: num(2, { min: 0, max: MAX_ROPE_POSITION, integer: true }),
  n: num(4, { min: 0, max: MAX_ROPE_POSITION, integer: true }),
  ropePairIndex: num(1, { min: 1, max: ROPE_WIDTH / 2, integer: true }),
  withPositions: bool(false),
  shuffle: seed(3),
});

const features = (n: number) => range(n).map((i) => `${i}`);
const sentence = (n: number, width: number) =>
  SENTENCE.slice(0, n).map((t) => embedWord(t, {}, width));
const positionNames = (n: number) => range(n).map((i) => `${i}: ${SENTENCE[i]}`);

/** Positions down, dimensions across. Stronger fill is a larger size; hatching marks a negative. */
function Heatmap({
  data,
  position,
  pair,
  onPick,
}: {
  data: number[][];
  position: number;
  pair: number;
  onPick: (position: number, dim: number) => void;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(480);
  const hatch = useId();
  const rows = data.length;
  const cols = data[0]?.length ?? 0;
  const left = 36;
  const top = 22;
  // At least 2 px, so a container measured before layout never gives negative widths.
  const w = Math.max(2, Math.min(56, (width - left) / cols));
  const h = Math.max(5, Math.min(22, 320 / rows));
  return (
    <div ref={ref} className="w-full min-w-0">
      <svg
        width={left + w * cols}
        height={top + h * rows + 20}
        role="img"
        aria-label={`Heatmap of the sinusoidal encoding for ${rows} positions and ${cols} dimensions. The same numbers are in the table below.`}
        className="block max-w-full"
      >
        <pattern
          id={hatch}
          width={6}
          height={6}
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(45)"
        >
          <rect width={2} height={6} fill="var(--surface)" />
        </pattern>
        {data.map((row, p) =>
          row.map((v, d) => (
            <g
              key={`${p},${d}`}
              transform={`translate(${left + d * w},${top + p * h})`}
              onClick={() => onPick(p, d)}
              className="cursor-pointer"
            >
              <rect width={w - 1} height={h - 1} fill="var(--input)" fillOpacity={Math.abs(v)} />
              {v < 0 && <rect width={w - 1} height={h - 1} fill={`url(#${hatch})`} />}
            </g>
          )),
        )}
        <rect
          x={left + 2 * pair * w - 1}
          y={top - 1}
          width={2 * w + 1}
          height={h * rows + 1}
          fill="none"
          stroke="var(--text)"
          strokeWidth={2}
        />
        <rect
          x={left - 1}
          y={top + position * h - 1}
          width={w * cols + 1}
          height={h + 1}
          fill="none"
          stroke="var(--text)"
          strokeWidth={2}
          strokeDasharray="4 3"
        />
        <g fill="var(--muted)" fontSize={14} className="font-mono">
          {range(cols).map((d) =>
            w >= 20 || d % 2 === 0 ? (
              <text key={d} x={left + d * w + w / 2} y={15} textAnchor="middle">
                {d}
              </text>
            ) : null,
          )}
          <text x={left - 6} y={top + 11} textAnchor="end">
            0
          </text>
          <text x={left - 6} y={top + h * rows} textAnchor="end">
            {rows - 1}
          </text>
          <text x={left} y={top + h * rows + 16} className="font-sans">
            dimensions across, positions down
          </text>
        </g>
      </svg>
    </div>
  );
}

const Matrix = ({
  title,
  label,
  ...grid
}: { title: string; label: string } & Omit<Parameters<typeof MatrixGrid>[0], 'label'>) => (
  <div className="max-w-full min-w-0">
    <p className="mb-1 text-sm font-semibold">{title}</p>
    <MatrixGrid label={label} format={cellText} {...grid} />
  </div>
);

/** Shuffle the tokens, run self-attention again and compare each token with itself. */
function OrderCheck({ config: c, set }: LabProps<Config>) {
  const r = useMemo(() => {
    const x = sentence(ORDER_TOKENS.length, 4);
    const ids = range(x.length);
    let order = createRng(c.shuffle).shuffle(ids);
    // An unchanged order would show nothing, so move everything along by one instead.
    if (order.every((v, i) => v === i)) order = ids.map((i) => (i + 1) % ids.length);
    const positions = c.withPositions ? sinusoidalEncoding(x.length, 4) : undefined;
    return { order, trace: permutationTrace(x, order, { positions }) };
  }, [c.shuffle, c.withPositions]);
  const { trace, order } = r;
  const same = trace.maxDifference < 1e-9;
  return (
    <div className="space-y-3">
      <p className="text-base font-semibold">Does self-attention notice word order?</p>
      <p className="max-w-[68ch] text-sm">
        The words <em>{ORDER_TOKENS.join(' ')}</em> go through one head of self-attention with no
        mask and random weights. Then they are shuffled to{' '}
        <em>{order.map((i) => ORDER_TOKENS[i]).join(' ')}</em> and run again. Each row compares the
        same word before and after.
      </p>
      <div className="flex flex-wrap items-center gap-4">
        <Button onClick={() => set({ shuffle: (c.shuffle + 1) % 1_000_000 })}>Shuffle again</Button>
        <Toggle
          label="Add sinusoidal positions first"
          checked={c.withPositions}
          onChange={(v) => set({ withPositions: v })}
        />
      </div>
      <div className="flex flex-wrap gap-x-8 gap-y-3">
        <Matrix
          title="Output, original order"
          label="Output in the original order"
          data={trace.original}
          role="output"
          rowLabels={ORDER_TOKENS}
        />
        <Matrix
          title="Output after shuffling, rows put back"
          label="Output after shuffling, rows put back"
          data={trace.restored}
          role="output"
          rowLabels={ORDER_TOKENS}
        />
      </div>
      <p className="max-w-[68ch] text-sm" aria-live="polite">
        <strong>Largest difference: {same ? '0' : fmt(trace.maxDifference, 3)}.</strong>{' '}
        {same
          ? 'Every word gets the same output wherever it stands (up to rounding), and the two copies of “the” are identical. Attention alone is permutation equivariant: shuffling the input only shuffles the output.'
          : 'With positions added, a word’s vector depends on where it stands, so the outputs change and the two copies of “the” differ.'}
      </p>
    </div>
  );
}

function Positional(props: LabProps<Config>) {
  const { config: c, set } = props;
  const d = Number(c.dModel);
  const pair = Math.min(c.pair, d / 2 - 1);
  const position = Math.min(c.position, c.length - 1);
  const [activeOp] = useActiveOp();
  const thetas = ropeThetas(ROPE_WIDTH);
  const theta = thetas[c.ropePairIndex - 1]!;
  const q: [number, number] = [c.q[0]!, c.q[1]!];
  const k: [number, number] = [c.k[0]!, c.k[1]!];
  const rotated = ropePair(q, k, c.m, c.n, theta);

  const sin = useMemo(() => {
    const pe = sinusoidalEncoding(c.length, d);
    const x = sentence(4, d);
    const head = sinusoidalEncoding(4, d);
    return { pe, x, head, sum: addMatrices(x, head) };
  }, [c.length, d]);
  const learned = useMemo(() => {
    const error = learnedPositionError(c.tokens, c.table.length);
    const x = sentence(Math.min(c.tokens, c.table.length), 4);
    return { error, x, sum: addLearnedPositions(x, c.table) };
  }, [c.tokens, c.table]);

  usePublish(
    useMemo((): Parameters<typeof usePublish>[0] => {
      const t = (
        id: string,
        data: number[][],
        role: NamedTensor['role'],
        operationId: string,
        axes: [string, string] = ['position', 'feature'],
      ): NamedTensor => ({
        id,
        name: id,
        shape: [data.length, data[0]?.length ?? 0],
        axes,
        data: data.flat(),
        role,
        operationId,
      });
      if (c.mode === 'sinusoidal')
        return {
          symbols: {
            pe: `shape [${c.length}, ${d}]`,
            pos: String(position),
            i: String(pair),
            d: String(d),
          },
          tensors: [t('PE', sin.pe, 'input', 'encode')],
        };
      if (c.mode === 'learned')
        return {
          symbols: { L: String(c.table.length), p: `shape [${c.table.length}, 4]` },
          tensors: [
            t('X', learned.x, 'input', 'add'),
            t('P', c.table, 'param', 'encode'),
            t('H', learned.sum, 'hidden', 'add'),
          ],
        };
      return {
        symbols: {
          q: fmtVec(c.q),
          k: fmtVec(c.k),
          m: String(c.m),
          n: String(c.n),
          theta: fmt(theta, 3),
          dot: fmt(rotated.dot, 3),
        },
        tensors: [
          t('Rotated q and k', [rotated.q, rotated.k], 'param', 'rotate', ['vector', 'axis']),
        ],
      };
    }, [c, d, pair, position, sin, learned, theta, rotated]),
  );

  const curve = (dim: number) =>
    linspace(0, c.length - 1, 400).map((p) => [p, sinusoidalValue(p, dim, d)] as const);

  const sinusoidal = () => (
    <>
      <Heatmap
        data={sin.pe}
        position={position}
        pair={pair}
        onPick={(p, dim) => set({ position: p, pair: Math.floor(dim / 2) })}
      />
      <p className="text-sm">
        Position {position} is{' '}
        <span className="font-mono break-words">
          [{(sin.pe[position] ?? []).map(cellText).join(', ')}]
        </span>
        . Hatched cells are negative.
      </p>
      <div className={cx('rounded-md', activeOp === 'encode' && 'bg-raised')}>
        <Plot
          title={`Dimensions ${2 * pair} and ${2 * pair + 1} of the encoding against position`}
          x={[0, c.length - 1]}
          y={[-1.15, 1.15]}
          height={240}
          xLabel="position"
          origin
        >
          <Line points={curve(2 * pair)} role="input" />
          <Line points={curve(2 * pair + 1)} role="hidden" style="dashed" />
          <Line
            points={[
              [position, -1.15],
              [position, 1.15],
            ]}
            color="var(--muted)"
            style="dotted"
          />
          <Dot at={[position, sinusoidalValue(position, 2 * pair, d)]} role="input" />
          <Dot at={[position, sinusoidalValue(position, 2 * pair + 1, d)]} role="hidden" hollow />
        </Plot>
      </div>
      <Legend
        items={[
          { label: `dimension ${2 * pair}: sine`, role: 'input' },
          { label: `dimension ${2 * pair + 1}: cosine`, role: 'hidden', style: 'dashed' },
        ]}
      />
      <ChartData
        caption="Sinusoidal encoding, one row per position."
        columns={['pos', ...features(d)]}
        rows={sin.pe.map((row, p) => [String(p), ...row.map((v) => fmt(v, 3))])}
        maxRows={64}
      />
    </>
  );

  const learnedView = () => (
    <>
      {learned.error && (
        <Callout tone="error" title="The table is too short for this sequence">
          <p>{learned.error}</p>
          <p className="mt-1">
            Real systems truncate the input, or need a model trained with a longer table. Only the
            first {c.table.length} tokens are shown below.
          </p>
        </Callout>
      )}
      <Matrix
        title={`Position table P, [${c.table.length}, 4], editable`}
        label="Learned position table"
        data={c.table}
        role="param"
        rowLabels={range(c.table.length).map((i) => `position ${i}`)}
        min={-3}
        max={3}
        onEdit={(i, j, v) =>
          set({
            table: c.table.map((row, a) => row.map((old, b) => (a === i && b === j ? v : old))),
          })
        }
      />
      <div className="flex flex-wrap gap-x-8 gap-y-4">
        <Matrix
          title={`Token embeddings X, [${learned.x.length}, 4]`}
          label="Token embeddings X"
          data={learned.x}
          role="input"
          format={(v) => fmt(v, 1)}
          rowLabels={positionNames(learned.x.length)}
        />
        <Matrix
          title="X plus position vectors"
          label="X plus learned positions"
          data={learned.sum}
          format={(v) => fmt(v, 1)}
          rowLabels={positionNames(learned.x.length)}
        />
      </div>
    </>
  );

  const reach = Math.hypot(...q) * Math.hypot(...k) * 1.2 || 1;
  const offset = c.n - c.m;
  const ropeView = () => (
    <>
      <p className="max-w-[68ch] text-sm">
        This is one two-dimensional pair, number {c.ropePairIndex} of {ROPE_WIDTH / 2}, out of a
        query and a key of width {ROPE_WIDTH}. A real model rotates every pair, each with its own
        angle, inside every head.
      </p>
      <div className={cx('rounded-md', activeOp === 'rotate' && 'bg-raised')}>
        <Plot
          title="A query pair and a key pair before and after rotation"
          x={[-3.6, 3.6]}
          y={[-3.6, 3.6]}
          height={320}
          square
          origin
        >
          <Arrow from={[0, 0]} to={q} role="param" style="dashed" opacity={0.6} />
          <Arrow from={[0, 0]} to={k} role="input" style="dotted" opacity={0.6} />
          <Arrow from={[0, 0]} to={rotated.q} role="param" />
          <Arrow from={[0, 0]} to={rotated.k} role="input" width={5} />
          <PlotLabel at={rotated.q} role="param">
            q at {c.m}
          </PlotLabel>
          <PlotLabel at={rotated.k} role="input" dy={18}>
            k at {c.n}
          </PlotLabel>
        </Plot>
      </div>
      <Legend
        items={[
          { label: 'q before rotation', role: 'param', style: 'dashed' },
          { label: 'k before rotation', role: 'input', style: 'dotted' },
          { label: 'q rotated, thin solid', role: 'param' },
          { label: 'k rotated, thick solid', role: 'input' },
        ]}
      />
      <Readouts>
        <Readout label="Query angle mθ, radians" value={fmt(rotated.angleQ, 3)} />
        <Readout label="Key angle nθ, radians" value={fmt(rotated.angleK, 3)} />
        <Readout label="Offset n − m" value={fmt(offset, 0)} />
        <Readout label="Rotated q · k" value={fmt(rotated.dot, 3)} />
      </Readouts>
      <Button
        disabled={Math.max(c.m, c.n) + 5 > MAX_ROPE_POSITION}
        onClick={() => set({ m: c.m + 5, n: c.n + 5 })}
      >
        Shift both positions by 5
      </Button>
      <p className="text-sm">
        Shifting both leaves the offset, and so the dot product, unchanged. The curve shows the dot
        product for every offset.
      </p>
      <div className={cx('rounded-md', activeOp === 'dot' && 'bg-raised')}>
        <Plot
          title="Rotated dot product against the offset between key and query positions"
          x={[-MAX_ROPE_POSITION, MAX_ROPE_POSITION]}
          y={[-reach, reach]}
          height={220}
          xLabel="offset n − m"
          origin
        >
          <Line
            points={linspace(-MAX_ROPE_POSITION, MAX_ROPE_POSITION, 801).map(
              (o) => [o, ropePair(q, k, 0, o, theta).dot] as const,
            )}
            role="output"
          />
          <Dot at={[offset, rotated.dot]} role="output" r={7} />
        </Plot>
      </div>
      <ChartData
        caption="Dot product for each offset."
        columns={['offset', 'dot product']}
        rows={range(21).map((i) => [fmt(i - 10, 0), fmt(ropePair(q, k, 0, i - 10, theta).dot, 3)])}
      />
      <Matrix
        title={`All ${ROPE_WIDTH / 2} pairs of a width-${ROPE_WIDTH} vector of ones, rotated by position`}
        label="RoPE applied to a vector of ones"
        data={applyRope(range(4).map(() => range(ROPE_WIDTH).map(() => 1)))}
        role="param"
        rowLabels={range(4).map((i) => `position ${i}`)}
      />
    </>
  );

  const slider = (
    label: string,
    value: number,
    min: number,
    max: number,
    onChange: (v: number) => void,
    step = 1,
    digits = 0,
  ) => (
    <ParameterSlider
      label={label}
      value={value}
      min={min}
      max={max}
      step={step}
      digits={digits}
      role="input"
      onChange={onChange}
    />
  );
  const setAt = (key: 'q' | 'k', i: number) => (v: number) =>
    set({ [key]: c[key].map((old, j) => (j === i ? v : old)) });

  return (
    <LabLayout
      controls={
        <div className="space-y-4">
          <Segmented<Mode>
            label="Method"
            value={c.mode}
            options={[
              { value: 'sinusoidal', label: 'Sinusoidal' },
              { value: 'learned', label: 'Learned' },
              { value: 'rope', label: 'RoPE, advanced' },
            ]}
            onChange={(v) => set({ mode: v })}
          />
          {c.mode === 'sinusoidal' && (
            <>
              <Segmented
                label="Width d_model"
                value={c.dModel}
                options={WIDTHS.map((v) => ({ value: v, label: v }))}
                onChange={(v) => set({ dModel: v })}
              />
              {slider('Sequence length', c.length, 4, 64, (v) => set({ length: v }))}
              {slider('Position to inspect', position, 0, c.length - 1, (v) =>
                set({ position: v }),
              )}
              {slider('Sine and cosine pair i', pair, 0, d / 2 - 1, (v) => set({ pair: v }))}
              <p className="text-sm text-muted">
                Pair {pair} turns {fmt(sinusoidFrequency(pair, d), 3)} radians per position.
              </p>
            </>
          )}
          {c.mode === 'learned' &&
            slider('Tokens in the sequence', c.tokens, 1, LONGEST, (v) => set({ tokens: v }))}
          {c.mode === 'rope' && (
            <>
              {slider('Query position m', c.m, 0, MAX_ROPE_POSITION, (v) => set({ m: v }))}
              {slider('Key position n', c.n, 0, MAX_ROPE_POSITION, (v) => set({ n: v }))}
              {slider('Pair number', c.ropePairIndex, 1, ROPE_WIDTH / 2, (v) =>
                set({ ropePairIndex: v }),
              )}
              <p className="text-sm text-muted">
                θ = {fmt(theta, 3)} radians per position for this pair.
              </p>
              {slider('Query first component', q[0], -3, 3, setAt('q', 0), 0.1, 1)}
              {slider('Query second component', q[1], -3, 3, setAt('q', 1), 0.1, 1)}
              {slider('Key first component', k[0], -3, 3, setAt('k', 0), 0.1, 1)}
              {slider('Key second component', k[1], -3, 3, setAt('k', 1), 0.1, 1)}
            </>
          )}
        </div>
      }
      footer={
        <>
          {c.mode === 'sinusoidal' && (
            <div className="space-y-2">
              <p className="text-base font-semibold">Before and after adding positions</p>
              <div className="flex flex-wrap gap-x-8 gap-y-4">
                {(
                  [
                    ['Token embeddings X', sin.x, 'input'],
                    ['Positions PE', sin.head, 'param'],
                    ['X + PE', sin.sum, 'hidden'],
                  ] as const
                ).map(([name, data, role]) => (
                  <Matrix
                    key={name}
                    title={`${name}, [4, ${d}]`}
                    label={name}
                    data={data}
                    role={role}
                    rowLabels={positionNames(4)}
                  />
                ))}
              </div>
            </div>
          )}
          <OrderCheck {...props} />
        </>
      }
    >
      {c.mode === 'sinusoidal' ? sinusoidal() : c.mode === 'learned' ? learnedView() : ropeView()}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'positional-encoding',
  title: 'Positional information',
  summary: 'Compare sinusoidal, learned and rotary positions, and see what happens with none.',
  config,
  Component: Positional,
  presets: [
    { id: 'sinusoidal', label: 'Sinusoidal', config: {} },
    { id: 'long', label: '64 positions, width 16', config: { length: 64, dModel: '16' } },
    { id: 'too-long', label: 'Past the learned table', config: { mode: 'learned', tokens: 8 } },
    { id: 'rope', label: 'RoPE pair', config: { mode: 'rope' } },
  ],
  equations: [sinusoidalEquation, learnedPositionEquation, ropeEquation],
  code: [
    {
      language: 'steps',
      code: `
Build a vector for each position: fixed sines and cosines, or a learned table  #@encode
Add it to the token embedding before the first layer  #@add
RoPE instead rotates each query and key pair by position times theta  #@rotate
The query-key score then depends on the offset between positions  #@dot`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def sinusoidal(length, d_model):
    pos = np.arange(length)[:, None]
    rate = 10000.0 ** (-np.arange(0, d_model, 2) / d_model)
    pe = np.zeros((length, d_model))
    pe[:, 0::2] = np.sin(pos * rate)  #@encode
    pe[:, 1::2] = np.cos(pos * rate)  #@encode
    return pe

X = np.zeros((4, 8))
H = X + sinusoidal(4, 8)  #@add

def rotate(v, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])  #@rotate

q, k, theta = np.array([2.0, 0.5]), np.array([1.0, 1.5]), 1.0
a = rotate(q, 2 * theta) @ rotate(k, 4 * theta)  #@dot
b = rotate(q, 7 * theta) @ rotate(k, 9 * theta)  # same offset  #@dot
assert np.isclose(a, b)`,
    },
    {
      language: 'pytorch',
      code: `
import torch

table = torch.nn.Embedding(num_embeddings=512, embedding_dim=8)  # learned  #@encode
x = torch.zeros(4, 8)
h = x + table(torch.arange(4))  # indices past 511 raise an error  #@add`,
    },
  ],
  simplifications: [
    'Token vectors and the learned table are invented numbers. A real table is trained with the model.',
    'The RoPE picture shows one two-dimensional pair. Real queries and keys have many, and some libraries group the components into pairs differently.',
    'The word-order check uses one attention head with random weights and no mask.',
  ],
});
