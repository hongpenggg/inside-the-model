import type { Role } from '@/content/types';
import { cx, fmt } from '@/lib/format';
import { NumberInput } from '../controls';
import { roleColor } from '../ui/misc';

/**
 * A matrix as a table: heatmap, inspectable values, or editable input. Shading encodes magnitude and
 * the printed number carries the exact value and sign; negative cells are also striped, so nothing
 * depends on colour alone.
 */
export function MatrixGrid({
  label,
  data,
  role = 'hidden',
  rowLabels,
  colLabels,
  rowTitle,
  colTitle,
  digits = 2,
  shade = true,
  domain,
  selected,
  onSelect,
  highlight,
  onEdit,
  min = -10,
  max = 10,
}: {
  /** Accessible name, e.g. "Attention weights". */
  label: string;
  data: readonly (readonly number[])[];
  role?: Role;
  rowLabels?: readonly string[];
  colLabels?: readonly string[];
  /** What rows and columns stand for, e.g. "query" and "key". */
  rowTitle?: string;
  colTitle?: string;
  digits?: number;
  shade?: boolean;
  /** Largest magnitude for shading. Defaults to the largest finite value in the data. */
  domain?: number;
  selected?: readonly [number, number] | null;
  onSelect?: (row: number, col: number) => void;
  /** Cells to outline, e.g. the row and column in use. */
  highlight?: (row: number, col: number) => boolean;
  /** Makes cells editable. */
  onEdit?: (row: number, col: number, value: number) => void;
  min?: number;
  max?: number;
}) {
  const peak = domain ?? Math.max(1e-9, ...data.flat().filter(Number.isFinite).map(Math.abs));
  const color = roleColor(role);
  const background = (v: number) => {
    if (!shade || !Number.isFinite(v)) return undefined;
    const pct = Math.min(1, Math.abs(v) / peak) * 44;
    const tint = `color-mix(in srgb, ${color} ${pct.toFixed(1)}%, var(--surface))`;
    return v < 0
      ? `repeating-linear-gradient(135deg, ${tint} 0 4px, var(--surface) 4px 8px)`
      : tint;
  };
  const corner = rowTitle || colTitle;
  return (
    <div className="max-w-full overflow-x-auto" tabIndex={0} role="group" aria-label={label}>
      <table className="border-separate border-spacing-0.5 font-mono text-sm tabular-nums">
        <caption className="sr-only">{label}</caption>
        {(colLabels || corner) && (
          <thead>
            <tr>
              {(rowLabels || corner) && (
                <td className="pr-2 text-left font-sans text-muted">
                  {rowTitle}
                  {rowTitle && colTitle ? ' \\ ' : ''}
                  {colTitle}
                </td>
              )}
              {(data[0] ?? []).map((_, j) => (
                <th key={j} scope="col" className="px-1 pb-0.5 font-sans font-medium text-muted">
                  {colLabels?.[j] ?? j}
                </th>
              ))}
            </tr>
          </thead>
        )}
        <tbody>
          {data.map((row, i) => (
            <tr key={i}>
              {(rowLabels || corner) && (
                <th scope="row" className="pr-2 text-left font-sans font-medium text-muted">
                  {rowLabels?.[i] ?? i}
                </th>
              )}
              {row.map((v, j) => {
                const isSelected = selected?.[0] === i && selected[1] === j;
                const cell = cx(
                  'h-9 min-w-14 rounded-sm px-1.5 text-center',
                  highlight?.(i, j) && 'outline-2 -outline-offset-2 outline-line-strong',
                  isSelected && 'outline-2 -outline-offset-2 outline-text',
                );
                const name = `row ${rowLabels?.[i] ?? i + 1}, column ${colLabels?.[j] ?? j + 1}`;
                return (
                  <td key={j} className="p-0">
                    {onEdit ? (
                      <NumberInput
                        label={`${label}, ${name}`}
                        hideLabel
                        value={v}
                        min={min}
                        max={max}
                        onChange={(x) => onEdit(i, j, x)}
                        // The input sets the height; a highlighted cell gets a solid frame around it.
                        className={cx(
                          'w-16 rounded-lg p-0.5',
                          (highlight?.(i, j) || isSelected) && 'bg-line-strong',
                        )}
                      />
                    ) : onSelect ? (
                      <button
                        type="button"
                        aria-pressed={isSelected}
                        aria-label={`${name}: ${fmt(v, digits)}`}
                        onClick={() => onSelect(i, j)}
                        className={cx(cell, 'w-full')}
                        style={{ background: background(v) }}
                      >
                        {fmt(v, digits)}
                      </button>
                    ) : (
                      <div
                        className={cx(cell, 'grid place-items-center')}
                        style={{ background: background(v) }}
                      >
                        {fmt(v, digits)}
                      </div>
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
