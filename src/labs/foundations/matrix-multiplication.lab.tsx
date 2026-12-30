import { useMemo } from 'react';
import { PlaybackControls, Select } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Callout } from '@/components/ui/misc';
import { matrixMultiplicationEquations } from '@/content/equations/matrices';
import {
  matmul,
  multiplyShapeError,
  resizeMatrix,
  shapeOf,
  traceMatmul,
  type Matrix,
} from '@/engine/linear-algebra';
import { defineConfig, mat } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

const LIMIT = 20;
interface Config {
  a: number[][];
  b: number[][];
}
const bounds = { min: -LIMIT, max: LIMIT, maxRows: 4, maxCols: 4 };
const DEFAULT_A = [
  [1, 2, 3],
  [4, 5, 6],
];
const DEFAULT_B = [
  [7, 8],
  [9, 10],
  [11, 12],
];
const config = defineConfig<Config>({ a: mat(DEFAULT_A, bounds), b: mat(DEFAULT_B, bounds) });

const SIZES = ['1', '2', '3', '4'].map((n) => ({ value: n, label: n }));
const digitsFor = (m: Matrix) => (m.every((r) => r.every(Number.isInteger)) ? 0 : 2);
/** Negative numbers are bracketed so a product reads unambiguously. */
const term = (x: number) => {
  const s = fmt(x, Number.isInteger(x) ? 0 : 2);
  return x < 0 ? `(${s})` : s;
};
const num = (x: number) => fmt(x, Number.isInteger(x) ? 0 : 2);
const names = (prefix: string, n: number) =>
  Array.from({ length: n }, (_, i) => `${prefix}${i + 1}`);

function Operand({
  name,
  data,
  role,
  highlight,
  onEdit,
}: {
  name: string;
  data: number[][];
  role: 'input' | 'param';
  highlight?: (row: number, col: number) => boolean;
  onEdit: (row: number, col: number, value: number) => void;
}) {
  const [rows, cols] = shapeOf(data);
  return (
    <div className="max-w-full min-w-0">
      <p
        className={cx('mb-1 text-sm font-semibold', role === 'input' ? 'text-input' : 'text-param')}
      >
        {name}, {rows}×{cols}
      </p>
      <MatrixGrid
        label={`Matrix ${name}`}
        data={data}
        role={role}
        highlight={highlight}
        onEdit={onEdit}
        min={-LIMIT}
        max={LIMIT}
      />
    </div>
  );
}

function MatrixMultiplication({ config: { a, b }, set }: LabProps<Config>) {
  const [aRows, aCols] = shapeOf(a);
  const [bRows, bCols] = shapeOf(b);
  const r = useMemo(() => {
    const shapeA = shapeOf(a);
    const shapeB = shapeOf(b);
    const error = multiplyShapeError(shapeA, shapeB);
    const reverseError = multiplyShapeError(shapeB, shapeA);
    return {
      error,
      trace: error ? null : traceMatmul(a, b),
      reverse: reverseError ? null : matmul(b, a),
      reverseError,
    };
  }, [a, b]);
  const playback = usePlayback(r.trace?.cells.length ?? 0, { stepMs: 1400 });
  const cell = r.trace?.cells[playback.index];
  const [activeOp] = useActiveOp();

  usePublish(
    useMemo(() => {
      const tensor = (
        id: string,
        data: Matrix,
        role: NamedTensor['role'],
        operationId?: string,
        note?: string,
      ): NamedTensor => ({
        id,
        name: id,
        shape: shapeOf(data),
        axes: ['row', 'column'],
        data: data.flat(),
        role,
        operationId,
        note,
      });
      const symbols: Record<string, string> = {
        A: shapeOf(a).join('×'),
        B: shapeOf(b).join('×'),
      };
      const tensors = [tensor('A', a, 'input', 'product'), tensor('B', b, 'param', 'product')];
      if (r.trace && cell) {
        Object.assign(symbols, {
          C: r.trace.shape.join('×'),
          c: num(cell.value),
          n: String(r.trace.inner),
          k: `1 to ${r.trace.inner}`,
          a: cell.terms.map((t) => num(t.a)).join(', '),
          b: cell.terms.map((t) => num(t.b)).join(', '),
        });
        tensors.push(tensor('AB', r.trace.result, 'output', 'sum'));
      }
      return { symbols, tensors };
    }, [a, b, r, cell]),
  );

  const resize = (key: 'a' | 'b', rows: number, cols: number) =>
    set({ [key]: resizeMatrix(key === 'a' ? a : b, rows, cols) });
  const edit = (key: 'a' | 'b') => (i: number, j: number, value: number) =>
    set({
      [key]: (key === 'a' ? a : b).map((row, x) =>
        row.map((n, y) => (x === i && y === j ? value : n)),
      ),
    });
  const sizeSelect = (label: string, value: number, onChange: (n: number) => void) => (
    <Select
      label={label}
      value={String(value)}
      options={SIZES}
      onChange={(s) => onChange(Number(s))}
    />
  );

  return (
    <LabLayout
      controls={
        <div className="grid grid-cols-2 gap-3">
          {sizeSelect('Rows of A', aRows, (n) => resize('a', n, aCols))}
          {sizeSelect('Columns of A', aCols, (n) => resize('a', aRows, n))}
          {sizeSelect('Rows of B', bRows, (n) => resize('b', n, bCols))}
          {sizeSelect('Columns of B', bCols, (n) => resize('b', bRows, n))}
        </div>
      }
      footer={
        r.trace && (
          <div className="space-y-2">
            <p className="text-sm font-semibold">The other order, BA</p>
            {r.reverse ? (
              <>
                <MatrixGrid
                  label="Product BA"
                  data={r.reverse}
                  role="output"
                  digits={digitsFor(r.reverse)}
                />
                <p className="max-w-[68ch] text-sm">
                  {JSON.stringify(r.reverse) === JSON.stringify(r.trace.result)
                    ? 'BA equals AB for these particular matrices. That is unusual.'
                    : `BA is ${shapeOf(r.reverse).join('×')} and differs from AB, which is ${r.trace.shape.join('×')}. Order matters.`}
                </p>
              </>
            ) : (
              <p className="max-w-[68ch] text-sm">BA is not defined. {r.reverseError}</p>
            )}
          </div>
        )
      }
    >
      <p className="text-sm" aria-live="polite">
        ({aRows}×<strong>{aCols}</strong>) times (<strong>{bRows}</strong>×{bCols}):{' '}
        {r.trace
          ? `the inner dimensions match, so AB is ${r.trace.shape.join('×')}.`
          : 'the inner dimensions do not match.'}
      </p>
      <div className="flex flex-wrap items-start gap-x-6 gap-y-4">
        <Operand
          name="A"
          data={a}
          role="input"
          highlight={cell && ((i) => i === cell.row)}
          onEdit={edit('a')}
        />
        <Operand
          name="B"
          data={b}
          role="param"
          highlight={cell && ((_, j) => j === cell.col)}
          onEdit={edit('b')}
        />
        {r.trace && cell && (
          <div className="max-w-full min-w-0">
            <p className="mb-1 text-sm font-semibold text-output">AB, {r.trace.shape.join('×')}</p>
            <MatrixGrid
              label="Product AB"
              data={r.trace.result}
              role="output"
              digits={digitsFor(r.trace.result)}
              selected={[cell.row, cell.col]}
              onSelect={(i, j) => playback.seek(i * (r.trace?.shape[1] ?? 0) + j)}
              rowLabels={names('', r.trace.shape[0])}
              colLabels={names('', r.trace.shape[1])}
            />
          </div>
        )}
      </div>
      {r.error && (
        <Callout tone="error" title="These shapes cannot be multiplied">
          <p>{r.error}</p>
          <p className="mt-1">Change the columns of A or the rows of B until they agree.</p>
        </Callout>
      )}
      {r.trace && cell && (
        <>
          <PlaybackControls
            playback={playback}
            unit="Cell"
            describe={() =>
              `Row ${cell.row + 1} of A with column ${cell.col + 1} of B gives row ${cell.row + 1}, column ${cell.col + 1} of AB.`
            }
          />
          <p
            className={cx(
              'rounded-md px-3 py-2 font-mono text-sm break-words',
              (activeOp === 'product' || activeOp === 'sum') && 'bg-raised',
            )}
          >
            {cell.terms.map((t) => `${term(t.a)}×${term(t.b)}`).join(' + ')} ={' '}
            {cell.terms.map((t) => term(t.product)).join(' + ')} ={' '}
            <strong className="text-output">{num(cell.value)}</strong>
          </p>
          <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Scalar products">
            <table className="w-full max-w-md font-mono text-sm tabular-nums">
              <caption className="sr-only">Scalar products and running sum for this cell</caption>
              <thead className="font-sans text-muted">
                <tr>
                  {['k', 'from A', 'from B', 'product', 'sum so far'].map((h) => (
                    <th key={h} scope="col" className="px-2 py-1 text-right font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cell.terms.map((t) => (
                  <tr key={t.k} className="border-t border-line text-right">
                    <td className="px-2 py-1">{t.k + 1}</td>
                    <td className="px-2 py-1 text-input">{num(t.a)}</td>
                    <td className="px-2 py-1 text-param">{num(t.b)}</td>
                    <td className="px-2 py-1">{num(t.product)}</td>
                    <td className="px-2 py-1">{num(t.runningSum)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'matrix-multiplication',
  title: 'Matrix multiplication',
  summary: 'Step through a matrix product, one row and column at a time.',
  config,
  Component: MatrixMultiplication,
  presets: [
    { id: 'rectangular', label: '2×3 by 3×2', config: { a: DEFAULT_A, b: DEFAULT_B } },
    {
      id: 'square',
      label: '2×2',
      config: {
        a: [
          [1, 2],
          [3, 4],
        ],
        b: [
          [0, 1],
          [1, 0],
        ],
      },
    },
    {
      id: 'vector',
      label: 'Matrix times vector',
      config: {
        a: [
          [2, 1, 0],
          [0, 1, -1],
        ],
        b: [[1], [2], [3]],
      },
    },
    {
      id: 'batch',
      label: 'Batch of rows',
      config: {
        a: [
          [1, 2],
          [0, 1],
          [1, 1],
        ],
        b: [
          [2, 0],
          [1, 1],
        ],
      },
    },
    {
      id: 'incompatible',
      label: 'Incompatible shapes',
      config: {
        a: DEFAULT_A,
        b: [
          [1, 0],
          [0, 1],
        ],
      },
    },
  ],
  equations: matrixMultiplicationEquations,
  code: [
    {
      language: 'steps',
      code: `
Check that the columns of A equal the rows of B
Pick a row of A and a column of B
Multiply matching entries  #@product
Add the products to get one entry of AB  #@sum
Repeat for every row and column`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
B = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
m, n = A.shape
assert n == B.shape[0], "inner dimensions must match"
p = B.shape[1]

C = np.zeros((m, p))
for i in range(m):
    for j in range(p):
        products = A[i, :] * B[:, j]  #@product
        C[i, j] = products.sum()  #@sum

assert np.allclose(C, A @ B)`,
    },
    {
      language: 'pytorch',
      code: `
import torch

A = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
B = torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])

C = A @ B  # every row-by-column dot product at once  #@sum`,
    },
  ],
  simplifications: [
    'Matrices are limited to 4 rows and 4 columns.',
    'Libraries compute the same result with blocked and parallel routines, not one cell at a time.',
  ],
});
