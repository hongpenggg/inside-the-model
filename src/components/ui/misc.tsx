import { Check, Copy, TriangleAlert } from 'lucide-react';
import { useEffect, useState, type ReactNode } from 'react';
import type { Difficulty, Role } from '@/content/types';
import { cx } from '@/lib/format';
import { notify } from '@/lib/storage';
import { Button } from './Button';

export function CopyButton({
  text,
  label = 'Copy',
}: {
  text: string | (() => string);
  label?: string;
}) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(false), 1800);
    return () => clearTimeout(t);
  }, [copied]);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(typeof text === 'function' ? text() : text);
      setCopied(true);
    } catch {
      notify('The browser blocked copying. Select the text and copy it manually.');
    }
  };
  return (
    <Button variant="ghost" onClick={() => void copy()}>
      {copied ? <Check size={16} aria-hidden /> : <Copy size={16} aria-hidden />}
      <span aria-live="polite" className="whitespace-nowrap">
        {copied ? 'Copied' : label}
      </span>
    </Button>
  );
}

/** A caveat or error next to the thing it concerns. */
export function Callout({
  tone = 'note',
  title,
  children,
}: {
  tone?: 'note' | 'warning' | 'error';
  title?: string;
  children: ReactNode;
}) {
  return (
    <div
      role={tone === 'error' ? 'alert' : undefined}
      className={cx(
        'rounded-md border-l-4 bg-raised px-4 py-3 text-sm',
        tone === 'note' && 'border-line-strong',
        tone === 'warning' && 'border-grad',
        tone === 'error' && 'border-loss',
      )}
    >
      {title && (
        <p className="mb-1 flex items-center gap-2 font-semibold">
          {tone !== 'note' && <TriangleAlert size={16} aria-hidden />}
          {title}
        </p>
      )}
      <div className="max-w-[75ch]">{children}</div>
    </div>
  );
}

const DIFFICULTY: Record<Difficulty, [string, number]> = {
  foundation: ['Foundations', 1],
  intermediate: ['Intermediate', 2],
  advanced: ['Advanced', 3],
};
export function DifficultyLabel({ level }: { level: Difficulty }) {
  const [label, filled] = DIFFICULTY[level];
  return (
    <span className="inline-flex items-center gap-2 text-sm text-muted">
      <span aria-hidden className="flex items-end gap-0.5">
        {[1, 2, 3].map((n) => (
          <span
            key={n}
            style={{ height: 4 + n * 3 }}
            className={cx('w-1 rounded-sm', n <= filled ? 'bg-muted' : 'bg-line')}
          />
        ))}
      </span>
      {label}
    </span>
  );
}

export const ROLE_LABEL: Record<Role, string> = {
  input: 'Input',
  param: 'Parameter',
  hidden: 'Hidden state',
  grad: 'Gradient',
  loss: 'Loss',
  output: 'Output',
};
export const roleColor = (role?: Role) => (role ? `var(--${role})` : 'var(--muted)');

/** Names a quantity in its role colour. The text label carries the meaning without the colour. */
export function RoleTag({ role, children }: { role: Role; children?: ReactNode }) {
  return (
    <span
      className="inline-flex items-center gap-1.5 text-sm font-medium"
      style={{ color: roleColor(role) }}
    >
      <span aria-hidden className="size-2 rounded-full bg-current" />
      {children ?? ROLE_LABEL[role]}
    </span>
  );
}

/** A labelled number. Use for a lab's headline results. */
export function Readout({
  label,
  value,
  role,
  hint,
}: {
  label: ReactNode;
  value: ReactNode;
  role?: Role;
  hint?: string;
}) {
  return (
    <div className="min-w-0">
      <dt className="text-sm text-muted">{label}</dt>
      <dd
        className="truncate font-mono text-lg tabular-nums"
        style={role && { color: roleColor(role) }}
      >
        {value}
      </dd>
      {hint && <dd className="text-sm text-muted">{hint}</dd>}
    </div>
  );
}
export const Readouts = ({ children }: { children: ReactNode }) => (
  <dl className="grid grid-cols-[repeat(auto-fit,minmax(8.5rem,1fr))] gap-x-6 gap-y-3">
    {children}
  </dl>
);
