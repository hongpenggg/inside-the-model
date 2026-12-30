import { useState } from 'react';
import { flatIndex, formatShape, range, sizeOf, unravel } from '@/engine/core';
import { cx, fmt } from '@/lib/format';
import { MatrixGrid } from '../plot/MatrixGrid';
import { roleColor } from '../ui/misc';
import { useInspector, type NamedTensor } from './store';

const RANK = ['Scalar', 'Vector', 'Matrix'];
const MAX = 12;

/** One tensor: its shape with axis meanings, and one 2-D slice of its values. */
export function TensorView({ tensor: t }: { tensor: NamedTensor }) {
  const rank = t.shape.length;
  const lead = t.shape.slice(0, Math.max(0, rank - 2));
  const [slice, setSlice] = useState<number[]>([]);
  const [cell, setCell] = useState<[number, number] | null>(null);
  const rows = rank >= 2 ? (t.shape[rank - 2] ?? 1) : 1;
  const cols = t.shape[rank - 1] ?? 1;
  const index = lead.map((d, i) => Math.min(slice[i] ?? 0, d - 1));
  const start = rank > 2 ? flatIndex(t.shape, [...index, 0, 0]) : 0;
  const grid = range(Math.min(rows, MAX)).map((i) =>
    range(Math.min(cols, MAX)).map((j) => t.data[start + i * cols + j] ?? NaN),
  );
  const flat = cell && start + cell[0] * cols + cell[1];
  const value = flat === null ? undefined : t.data[flat];
  const truncated = rows > MAX || cols > MAX;
  return (
    <div className="min-w-0 space-y-3">
      <div>
        <p className="font-semibold" style={{ color: roleColor(t.role) }}>
          {t.name}
        </p>
        <p className="text-sm">
          {RANK[rank] ?? `Rank-${rank} tensor`}
          {rank > 0 && (
            <>
              {' with shape '}
              <span className="font-mono">{formatShape(t.shape)}</span>
            </>
          )}
        </p>
        <ul className="mt-1 text-sm text-muted">
          {t.shape.map((d, i) => (
            <li key={i}>
              axis {i}: {t.axes[i]} ({d})
            </li>
          ))}
        </ul>
        {t.note && <p className="mt-2 max-w-[60ch] text-sm">{t.note}</p>}
      </div>
      {lead.map((d, axis) => (
        <label key={axis} className="flex items-center gap-2 text-sm">
          {t.axes[axis]}
          <select
            className="min-h-9 rounded-md border border-line-strong bg-bg px-2"
            value={index[axis]}
            onChange={(e) =>
              setSlice(index.map((v, i) => (i === axis ? Number(e.target.value) : v)))
            }
          >
            {range(d).map((i) => (
              <option key={i} value={i}>
                {i}
              </option>
            ))}
          </select>
        </label>
      ))}
      {sizeOf(t.shape) > 0 && (
        <MatrixGrid
          label={`Values of ${t.name}`}
          data={grid}
          role={t.role}
          rowLabels={t.rowLabels}
          colLabels={t.colLabels}
          selected={cell}
          onSelect={(i, j) => setCell([i, j])}
        />
      )}
      {truncated && (
        <p className="text-sm text-muted">
          Showing the first {Math.min(rows, MAX)} × {Math.min(cols, MAX)} of {rows} × {cols} values.
        </p>
      )}
      {flat !== null && value !== undefined && (
        <p className="font-mono text-sm" aria-live="polite">
          {t.name}
          {formatShape(unravel(t.shape, flat))} = {fmt(value, 6)}
        </p>
      )}
    </div>
  );
}

export function TensorPanel() {
  const tensors = useInspector((s) => s.tensors);
  const activeOp = useInspector((s) => s.activeOp);
  const setActiveOp = useInspector((s) => s.setActiveOp);
  const [chosen, setChosen] = useState<string | null>(null);
  // An operation selected in another view takes precedence over an earlier choice made here.
  const current =
    tensors.find(
      (t) => t.operationId !== undefined && t.operationId === activeOp && t.id === chosen,
    ) ??
    tensors.find((t) => t.operationId !== undefined && t.operationId === activeOp) ??
    tensors.find((t) => t.id === chosen) ??
    tensors[0];
  if (!current)
    return <p className="text-sm text-muted">This section has no tensors to inspect.</p>;
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-1" role="group" aria-label="Tensors">
        {tensors.map((t) => (
          <button
            key={t.id}
            type="button"
            aria-pressed={t.id === current.id}
            onClick={() => {
              setChosen(t.id);
              setActiveOp(t.operationId ?? null);
            }}
            className={cx(
              'min-h-9 rounded-md border px-2.5 text-sm',
              t.id === current.id
                ? 'border-text bg-raised'
                : 'border-line hover:border-line-strong',
            )}
            style={{ color: roleColor(t.role) }}
          >
            {t.name}
          </button>
        ))}
      </div>
      <TensorView key={current.id} tensor={current} />
    </div>
  );
}
