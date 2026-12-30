import { formatShape, range, sizeOf, unravel, type Tensor } from '@/engine/core';
import type { Role } from '@/content/types';
import { roleColor } from '@/components/ui/misc';
import { cx, fmt } from '@/lib/format';

/**
 * A tensor of any rank drawn as its 2-D slices, with every value a cell. Used by the shape and
 * broadcasting labs. Cells are addressed by their flat (stored) position.
 */
export function TensorSlices({
  label,
  tensor: t,
  axes,
  role,
  selected,
  marked,
  repeated,
  onSelect,
}: {
  /** Accessible name, e.g. "Input". */
  label: string;
  tensor: Tensor;
  /** Name of each axis. */
  axes: readonly string[];
  role: Role;
  selected?: number | null;
  /** Cells to outline, e.g. those that supplied the selected value. */
  marked?: (flat: number) => boolean;
  /** Cells that are stretched copies rather than stored values. */
  repeated?: (flat: number) => boolean;
  onSelect?: (flat: number) => void;
}) {
  const rank = t.shape.length;
  const size = sizeOf(t.shape);
  if (size === 0)
    return (
      <p className="text-sm text-muted">Shape {formatShape(t.shape)} holds no values at all.</p>
    );

  const cell = (flat: number) => {
    const index = unravel(t.shape, flat);
    const where = index.map((i, k) => `${axes[k] ?? `axis ${k}`} ${i}`).join(', ');
    const value = fmt(t.data[flat] ?? NaN, 0);
    const isSelected = selected === flat;
    const isMarked = marked?.(flat) ?? false;
    const copy = repeated?.(flat) ?? false;
    const className = cx(
      'grid h-9 min-w-10 place-items-center rounded-sm border px-1.5 font-mono text-sm tabular-nums',
      copy ? 'border-dashed border-line-strong text-muted' : 'border-solid border-transparent',
      isMarked && 'outline-2 outline-text',
      isSelected && 'font-bold',
    );
    const style = isSelected
      ? { background: 'var(--text)', color: 'var(--bg)' }
      : {
          background: `color-mix(in srgb, ${roleColor(role)} ${copy ? 6 : 18}%, var(--surface))`,
        };
    const name = `${label}${where ? `, ${where}` : ''}: ${value}${copy ? ' (copy)' : ''}`;
    return onSelect ? (
      <button
        key={flat}
        type="button"
        aria-pressed={isSelected}
        aria-label={name}
        className={className}
        style={style}
        onClick={() => onSelect(flat)}
      >
        {value}
      </button>
    ) : (
      <span key={flat} className={className} style={style} title={name}>
        {value}
      </span>
    );
  };

  const cols = rank === 0 ? 1 : (t.shape[rank - 1] ?? 1);
  const rows = rank < 2 ? 1 : (t.shape[rank - 2] ?? 1);
  const count = size / (rows * cols);
  const lead = t.shape.slice(0, Math.max(0, rank - 2));
  return (
    <div role="group" aria-label={`${label} values`} className="flex flex-wrap items-start gap-4">
      {range(count).map((k) => {
        const start = k * rows * cols;
        const title = unravel(lead, k)
          .map((i, a) => `${axes[a]} = ${i}`)
          .join(', ');
        return (
          <div key={k} className="max-w-full">
            {title && <p className="mb-1 text-sm text-muted">{title}</p>}
            {rank < 2 ? (
              <div className="flex flex-wrap gap-1">{range(cols).map((j) => cell(j))}</div>
            ) : (
              <div className="max-w-full overflow-x-auto p-0.5">
                <div
                  className="grid w-max gap-1"
                  style={{ gridTemplateColumns: `repeat(${cols}, minmax(2.5rem, auto))` }}
                >
                  {range(rows * cols).map((i) => cell(start + i))}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

/** "Rows are sequence, columns are feature", for the last one or two axes. */
export function axisNote(axes: readonly string[]): string {
  if (axes.length === 0) return 'A scalar has no axes.';
  if (axes.length === 1) return `The row runs along ${axes[0]}.`;
  return `Rows run along ${axes.at(-2)}, columns along ${axes.at(-1)}.`;
}
