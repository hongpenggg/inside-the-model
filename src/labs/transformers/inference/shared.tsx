import type { ReactNode } from 'react';
import { cx } from '@/lib/format';

/** Outline a part of the picture while its operation is selected in an equation, tensor or code. */
export const opRing = (active: string | null, ...ids: string[]) =>
  active !== null && ids.includes(active) && 'ring-2 ring-text ring-offset-2 ring-offset-surface';

const UNITS = ['bytes', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];

/** Index of the largest binary unit that keeps the number at least 1. */
export const unitOf = (bytes: number) =>
  Math.max(0, Math.min(UNITS.length - 1, Math.floor(Math.log2(Math.max(1, bytes)) / 10)));
export const unitName = (i: number) => UNITS[i] ?? 'bytes';

export function fmtBytes(bytes: number): string {
  const i = unitOf(bytes);
  const x = bytes / 1024 ** i;
  return `${Number(x.toFixed(x >= 100 ? 0 : x >= 10 ? 1 : 2))} ${unitName(i)}`;
}

/** 1234567 as "1.23 million", small numbers in full. */
export function fmtCount(x: number): string {
  const names: [number, string][] = [
    [1e15, 'quadrillion'],
    [1e12, 'trillion'],
    [1e9, 'billion'],
    [1e6, 'million'],
  ];
  const found = names.find(([size]) => x >= size);
  return found ? `${(x / found[0]).toFixed(2)} ${found[1]}` : x.toLocaleString('en-US');
}

const compact = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumSignificantDigits: 4,
});
/** 268435456 as "268.4M", for narrow readouts. */
export const fmtShort = (x: number) => compact.format(x);

/** A token in a sequence, with the words that say what kind it is. */
export function TokenBox({
  token,
  note,
  tone = 'plain',
}: {
  token: ReactNode;
  note?: string;
  tone?: 'plain' | 'new' | 'outside' | 'slot';
}) {
  return (
    <li className="text-center">
      <span
        className={cx(
          'grid min-h-10 min-w-12 place-items-center rounded-md border px-2 font-mono text-base',
          tone === 'plain' && 'border-input',
          tone === 'new' && 'border-2 border-output',
          tone === 'outside' && 'border-dashed border-line-strong text-muted',
          tone === 'slot' && 'border-2 border-dotted border-output',
        )}
      >
        {token}
      </span>
      {note && <span className="block text-sm text-muted">{note}</span>}
    </li>
  );
}
