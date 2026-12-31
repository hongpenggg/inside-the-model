import type { Role } from '@/content/types';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { cx } from '@/lib/format';

export const names = (prefix: string, n: number) =>
  Array.from({ length: n }, (_, i) => `${prefix}${i + 1}`);

/** A labelled matrix with its shape written next to the name. */
export function NamedMatrix({
  name,
  data,
  role,
  rowLabels,
  colLabels,
  highlightRow,
  text,
}: {
  name: string;
  data: readonly (readonly number[])[];
  role?: Role;
  rowLabels?: readonly string[];
  colLabels?: readonly string[];
  highlightRow?: number;
  /** Extra sentence under the name. */
  text?: string;
}) {
  return (
    <div className="max-w-full min-w-0">
      <p className="text-sm font-semibold">
        {name}, [{data.length}, {data[0]?.length ?? 0}]
      </p>
      {text && <p className={cx('max-w-[60ch] text-sm text-muted')}>{text}</p>}
      <MatrixGrid
        label={name}
        data={data}
        role={role}
        rowLabels={rowLabels}
        colLabels={colLabels}
        highlight={highlightRow === undefined ? undefined : (i) => i === highlightRow}
      />
    </div>
  );
}
