import type { ReactNode } from 'react';
import { ScrollX } from '@/components/ui/ScrollX';
import { cx, fmt } from '@/lib/format';

export interface Row {
  id: string;
  label: ReactNode;
  cells: ReactNode[];
  /** Operations of which this row is the result. */
  ops?: string[];
  tone?: string;
}

/** A small table of numbers. The row of the active operation is shaded. */
export function NumberTable({
  label,
  head,
  rows,
  activeOp,
  column,
}: {
  label: string;
  head: ReactNode[];
  rows: Row[];
  activeOp?: string | null;
  /** Column to shade, counted from 0 among the value columns. */
  column?: number;
}) {
  return (
    <ScrollX label={label} className="relative">
      <table className="border-collapse text-sm tabular-nums">
        <caption className="sr-only">{label}</caption>
        <thead>
          <tr>
            {head.map((h, j) => (
              <th
                key={j}
                scope="col"
                className={cx(
                  'px-2 py-1 font-medium text-muted',
                  j === 0 ? 'text-left' : 'text-right',
                  column === j - 1 && 'bg-raised text-text',
                )}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.id}
              className={cx(
                'border-t border-line',
                activeOp && r.ops?.includes(activeOp) && 'bg-raised font-semibold',
              )}
            >
              <th scope="row" className="py-1 pr-3 pl-2 text-left font-normal whitespace-nowrap">
                {r.label}
              </th>
              {r.cells.map((c, j) => (
                <td
                  key={j}
                  className={cx(
                    'px-2 py-1 text-right font-mono whitespace-nowrap',
                    r.tone,
                    column === j && 'bg-raised',
                  )}
                >
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </ScrollX>
  );
}

/**
 * A signed bar from a centre line. Negative values point left and are striped, so direction does not
 * depend on colour.
 */
export function SignedBar({
  label,
  value,
  scale,
  color,
  emphasis,
}: {
  label: string;
  value: number;
  scale: number;
  color: string;
  emphasis?: boolean;
}) {
  const width = Math.min(50, (Math.abs(value) / scale) * 50);
  return (
    <div
      className={cx(
        'grid grid-cols-[6.5rem_minmax(0,1fr)_4.5rem] items-center gap-2 rounded-sm px-1',
        emphasis && 'bg-raised font-semibold',
      )}
    >
      <span className="text-sm">{label}</span>
      <span aria-hidden className="relative h-3.5">
        <span className="absolute inset-y-0 left-1/2 w-px bg-line-strong" />
        <span
          className="absolute inset-y-0.5 rounded-xs"
          style={{
            width: `${width}%`,
            left: value < 0 ? `${50 - width}%` : '50%',
            background:
              value < 0
                ? `repeating-linear-gradient(135deg, ${color} 0 3px, transparent 3px 6px)`
                : color,
          }}
        />
      </span>
      <span className="text-right font-mono text-sm tabular-nums">{fmt(value, 3)}</span>
    </div>
  );
}
