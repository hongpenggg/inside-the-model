import { useMemo, useState } from 'react';
import { ControlGroup, ParameterSlider, PlaybackControls } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { ssdEquations } from '@/content/equations/ssm';
import { causalSoftmaxAttention, entryBreakdown, ssdMatrix, ssdRecurrence } from '@/engine/ssm';
import { defineConfig, mat, vec } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

const T = 5;
const N = 2;
interface Config {
  a: number[];
  x: number[];
  B: number[][];
  C: number[][];
}
const bounds = { min: -3, max: 3, maxRows: T, maxCols: N };
const shaped = (field: ReturnType<typeof mat>) => ({
  ...field,
  parse: (v: unknown) => {
    const m = field.parse(v);
    return m?.length === T && m[0]?.length === N ? m : undefined;
  },
});
const config = defineConfig<Config>({
  a: vec([0.9, 0.5, 0.8, 0.5, 0.9], { min: 0, max: 1 }),
  x: vec([1, 2, -1, 0, 1], { min: -3, max: 3 }),
  B: shaped(
    mat(
      [
        [1, 0],
        [0, 1],
        [1, 1],
        [1, -1],
        [0, 1],
      ],
      bounds,
    ),
  ),
  C: shaped(
    mat(
      [
        [1, 0],
        [1, 1],
        [0, 1],
        [1, 0],
        [1, 1],
      ],
      bounds,
    ),
  ),
});

const POSITIONS = Array.from({ length: T }, (_, i) => String(i + 1));
const COMPONENTS = Array.from({ length: N }, (_, i) => `n${i + 1}`);
const vector = (v: readonly number[]) => `(${v.map((n) => fmt(n, 3)).join(', ')})`;
/** The two parts of the update are dropped when the lab is narrow, so h_t and y_t stay visible. */
const WIDE = 'hidden @lg:table-cell';
const factor = (v: number) => (v < 0 ? `(${fmt(v, 2)})` : fmt(v, 2));

function Duality({ config: { a, x, B, C }, set }: LabProps<Config>) {
  const r = useMemo(() => {
    const input = { a, B, C, x };
    const linear = ssdRecurrence(input);
    const dense = ssdMatrix(input);
    return {
      input,
      linear,
      dense,
      gap: Math.max(...linear.y.map((v, i) => Math.abs(v - (dense.y[i] ?? 0)))),
      attention: causalSoftmaxAttention(input),
    };
  }, [a, x, B, C]);
  const playback = usePlayback(T, { stepMs: 1600, initial: 3 });
  const i = playback.index;
  const [j, setPicked] = useState(0);
  const entry = useMemo(() => entryBreakdown(r.input, i, j), [r, i, j]);
  const [activeOp] = useActiveOp();
  const step = r.linear.steps[i];

  usePublish(
    useMemo(() => {
      const square = (
        id: string,
        name: string,
        data: number[][],
        role: 'param' | 'hidden',
        operationId: string,
      ) => ({
        id,
        name,
        shape: [T, T],
        axes: ['output i', 'input j'],
        data: data.flat(),
        role,
        operationId,
      });
      return {
        symbols: {
          h: vector(step?.after ?? []),
          a: fmt(a[i] ?? 0, 2),
          B: vector(B[i] ?? []),
          C: vector(C[i] ?? []),
          x: vector(x),
          y: vector(r.linear.y),
          L: `${T}×${T}`,
          CB: `${T}×${T}`,
          prod: fmt(entry.decay, 4),
        },
        tensors: [
          square('L', 'L', r.dense.L, 'param', 'decay'),
          square('CB', 'C B^T', r.dense.scores, 'hidden', 'score'),
          square('M', 'M = L ∘ C B^T', r.dense.M, 'hidden', 'matvec'),
          {
            id: 'y',
            name: 'y',
            shape: [T],
            axes: ['position'],
            data: r.dense.y,
            role: 'output' as const,
            operationId: 'matvec',
          },
        ],
      };
    }, [r, entry, step, a, x, B, C, i]),
  );

  const edit = (key: 'B' | 'C') => (row: number, col: number, value: number) =>
    set({
      [key]: (key === 'B' ? B : C).map((line, p) =>
        line.map((old, q) => (p === row && q === col ? value : old)),
      ),
    });
  const panel = (on: boolean) => cx('min-w-0 rounded-md', on && 'bg-raised p-2');
  const select = (row: number, col: number) => {
    playback.seek(row);
    setPicked(col);
  };
  const above = (row: number, col: number) => col > row;

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Decay a">
            {a.map((v, t) => (
              <ParameterSlider
                key={t}
                label={`a${t + 1}${t === 0 ? ' (multiplies the zero state)' : ''}`}
                value={v}
                min={0}
                max={1}
                step={0.05}
                onChange={(next) =>
                  set({ a: a.map((old, k) => (k === t ? Number(next.toFixed(2)) : old)) })
                }
              />
            ))}
          </ControlGroup>
          <div>
            <p className="mb-1 text-sm font-semibold text-input">Input x</p>
            <MatrixGrid
              label="Input sequence x"
              data={x.map((v) => [v])}
              role="input"
              rowLabels={POSITIONS}
              colLabels={['x']}
              min={-3}
              max={3}
              onEdit={(row, _, value) => set({ x: x.map((old, k) => (k === row ? value : old)) })}
            />
          </div>
        </>
      }
      footer={
        <>
          <div className="flex flex-wrap items-start gap-x-8 gap-y-4">
            {(['B', 'C'] as const).map((key) => (
              <div key={key} className="min-w-0">
                <p className="mb-1 text-sm font-semibold text-param">
                  {key === 'B' ? 'B, what each position writes' : 'C, how each position reads'}
                </p>
                <MatrixGrid
                  label={`Matrix ${key}`}
                  data={key === 'B' ? B : C}
                  role="param"
                  rowLabels={POSITIONS}
                  colLabels={COMPONENTS}
                  min={-3}
                  max={3}
                  onEdit={edit(key)}
                />
              </div>
            ))}
          </div>
          <div className={panel(activeOp === 'attention')}>
            <p className="text-base font-semibold">Beside causal softmax attention</p>
            <p className="max-w-[68ch] text-sm text-muted">
              Both matrices start from the same scores, C times B transposed. Attention divides them
              by √{N}, removes later positions and applies softmax along each row.
            </p>
            <div className="mt-3 flex flex-wrap items-start gap-x-8 gap-y-4">
              <div className="min-w-0">
                <p className="mb-1 text-sm font-semibold">This model: M</p>
                <MatrixGrid
                  label="State space duality matrix M"
                  data={r.dense.M}
                  rowLabels={POSITIONS}
                  colLabels={POSITIONS}
                  removed={above}
                />
              </div>
              <div className="min-w-0">
                <p className="mb-1 text-sm font-semibold">Softmax attention weights</p>
                <MatrixGrid
                  label="Causal softmax attention weights"
                  data={r.attention.weights}
                  rowLabels={POSITIONS}
                  colLabels={POSITIONS}
                  removed={above}
                />
              </div>
              <div className="min-w-0">
                <p className="mb-1 text-sm font-semibold">Row sums</p>
                <MatrixGrid
                  label="Row sums of M and of the attention weights"
                  data={r.dense.M.map((row, k) => [
                    row.reduce((s, v) => s + v, 0),
                    (r.attention.weights[k] ?? []).reduce((s, v) => s + v, 0),
                  ])}
                  rowLabels={POSITIONS}
                  colLabels={['M', 'softmax']}
                  shade={false}
                />
              </div>
            </div>
            <div className="mt-3 grid max-w-3xl gap-4 text-sm @xl:grid-cols-2">
              <div>
                <p className="font-semibold">The same</p>
                <ul className="list-disc pl-5">
                  <li>A lower-triangular matrix mixes positions.</li>
                  <li>Entry (i, j) starts from a query–key score C_i · B_j.</li>
                  <li>Later inputs cannot reach earlier outputs.</li>
                </ul>
              </div>
              <div>
                <p className="font-semibold">Not the same</p>
                <ul className="list-disc pl-5">
                  <li>No softmax: entries can be negative and rows need not sum to 1.</li>
                  <li>Each score is multiplied by a product of decays between j and i.</li>
                  <li>The decay structure allows the one-pass recurrence with a fixed state.</li>
                </ul>
              </div>
            </div>
          </div>
        </>
      }
    >
      <PlaybackControls
        playback={playback}
        unit="Position"
        describe={() => `Position ${i + 1}: both forms give y = ${fmt(r.linear.y[i] ?? 0, 4)}.`}
      />
      <div className={panel(activeOp === 'recur' || activeOp === 'readout')}>
        <p className="mb-1 text-sm font-semibold">Recurrence: one state, updated in order</p>
        <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Recurrence steps">
          <table className="w-full font-mono text-sm tabular-nums">
            <caption className="sr-only">State and output at every position</caption>
            <thead className="font-sans text-muted">
              <tr>
                {['t', 'a_t', 'a_t h', 'B_t x_t', 'h_t', 'y_t'].map((h, k) => (
                  <th
                    key={h}
                    scope="col"
                    className={cx('px-2 py-1 text-right font-medium', (k === 2 || k === 3) && WIDE)}
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {r.linear.steps.map((s) => (
                <tr
                  key={s.index}
                  className={cx(
                    'border-t border-line text-right whitespace-nowrap',
                    s.index === i && 'bg-raised font-semibold',
                  )}
                >
                  <td className="px-2 py-1">{s.index + 1}</td>
                  <td className="px-2 py-1 text-param">{fmt(s.a, 2)}</td>
                  <td className={cx('px-2 py-1', WIDE)}>{vector(s.kept)}</td>
                  <td className={cx('px-2 py-1', WIDE)}>{vector(s.written)}</td>
                  <td className="px-2 py-1 text-hidden">{vector(s.after)}</td>
                  <td className="px-2 py-1 text-output">{fmt(s.y, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div className={panel(activeOp === 'matvec' || activeOp === 'decay' || activeOp === 'score')}>
        <p className="mb-1 text-sm font-semibold">Matrix: y = M x, all positions at once</p>
        <div className="flex flex-wrap items-start gap-x-6 gap-y-3">
          <div className="min-w-0">
            <p className="mb-1 text-sm">M = L ∘ C Bᵀ. Select an entry.</p>
            <MatrixGrid
              label="Matrix M"
              data={r.dense.M}
              rowLabels={POSITIONS}
              colLabels={POSITIONS}
              rowTitle="i"
              colTitle="j"
              removed={above}
              selected={[i, j]}
              onSelect={select}
              highlight={(row) => row === i}
            />
          </div>
          <div className="min-w-0">
            <p className="mb-1 text-sm">Outputs</p>
            <MatrixGrid
              label="Outputs from the recurrence and from the matrix"
              data={r.linear.y.map((v, k) => [v, r.dense.y[k] ?? 0])}
              role="output"
              digits={3}
              rowLabels={POSITIONS}
              colLabels={['recurrence', 'matrix']}
              highlight={(row) => row === i}
            />
          </div>
        </div>
        <p className="mt-1 text-sm" data-testid="gap">
          {r.gap === 0
            ? 'The two columns agree exactly.'
            : `The two columns differ by at most ${r.gap.toExponential(1)}, which is rounding error.`}
        </p>
      </div>
      <div className={panel(activeOp === 'decay' || activeOp === 'score')} data-testid="entry">
        <p className="text-sm font-semibold">
          Entry M at row {i + 1}, column {j + 1}
        </p>
        <p className="font-mono text-sm break-words">
          decay ={' '}
          {!entry.causal
            ? `0 (input ${j + 1} comes after output ${i + 1}, so it cannot reach it)`
            : entry.factors.length === 0
              ? '1 (no step between them)'
              : `${entry.factors.map((v, k) => `a${j + 2 + k} ${fmt(v, 2)}`).join(' × ')} = ${fmt(entry.decay, 4)}`}
        </p>
        <p className="font-mono text-sm break-words">
          C{i + 1} · B{j + 1} ={' '}
          {(C[i] ?? []).map((c, n) => `${factor(c)}×${factor(B[j]?.[n] ?? 0)}`).join(' + ')} ={' '}
          {fmt(entry.dot, 3)}
        </p>
        <p className="font-mono text-sm break-words">
          M = {fmt(entry.decay, 4)} × {factor(entry.dot)} = <strong>{fmt(entry.value, 4)}</strong>,
          and it adds M × x{j + 1} = {fmt(entry.contribution, 4)} to y{i + 1}.
        </p>
      </div>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'state-space-duality',
  title: 'State space duality',
  summary: 'The same short sequence computed as a recurrence and as a lower-triangular matrix.',
  config,
  Component: Duality,
  presets: [
    { id: 'varying', label: 'Varying a', config: {} },
    { id: 'constant', label: 'Constant a = 0.5', config: { a: [0.5, 0.5, 0.5, 0.5, 0.5] } },
    { id: 'linear-attention', label: 'a = 1: linear attention', config: { a: [1, 1, 1, 1, 1] } },
    { id: 'no-memory', label: 'a = 0: no memory', config: { a: [0, 0, 0, 0, 0] } },
    { id: 'reset', label: 'Forget at position 4', config: { a: [1, 1, 1, 0, 1] } },
  ],
  equations: ssdEquations,
  code: [
    {
      language: 'steps',
      code: `
Recurrent form: h = a_t h + B_t x_t  #@recur
Read y_t = C_t . h  #@readout
Matrix form: score every pair with C B^T  #@score
Build L from the products of a between j and i  #@decay
Multiply entry by entry and apply to x  #@matvec
For comparison, causal softmax attention on the same scores  #@attention`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

a = np.array([0.9, 0.5, 0.8, 0.5, 0.9])
x = np.array([1.0, 2.0, -1.0, 0.0, 1.0])
B = np.array([[1, 0], [0, 1], [1, 1], [1, -1], [0, 1]], float)
C = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [1, 1]], float)
T, N = B.shape

h, y_recurrent = np.zeros(N), []
for t in range(T):
    h = a[t] * h + B[t] * x[t]  #@recur
    y_recurrent.append(C[t] @ h)  #@readout

L = np.array([[np.prod(a[j + 1 : i + 1]) if i >= j else 0.0 for j in range(T)] for i in range(T)])  #@decay
M = L * (C @ B.T)  #@score
y_matrix = M @ x  #@matvec
assert np.allclose(y_recurrent, y_matrix)

scores = np.where(np.tri(T, dtype=bool), C @ B.T / np.sqrt(N), -np.inf)  #@attention
weights = np.exp(scores - scores.max(1, keepdims=True))  #@attention
weights /= weights.sum(1, keepdims=True)  #@attention`,
    },
  ],
  simplifications: [
    'One head with a scalar a_t shared by the whole state, and one input channel.',
    'No gate, no normalization layer, no direct term and no convolution.',
    'a, B and C are typed in by hand. In Mamba-2 they are computed from the input by trained projections.',
    'The block algorithm Mamba-2 uses to compute this on hardware is not shown.',
  ],
});
