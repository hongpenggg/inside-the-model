import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Link } from 'react-router';
import { cx } from '@/lib/format';

const base =
  'inline-flex items-center justify-center gap-2 rounded-md font-medium disabled:cursor-not-allowed disabled:opacity-45';
const variants = {
  primary: 'bg-text text-bg hover:bg-muted',
  secondary: 'border border-line-strong text-text hover:bg-raised',
  ghost: 'text-muted hover:bg-raised hover:text-text',
};
const sizes = { sm: 'min-h-9 px-3 text-sm', md: 'min-h-11 px-5 text-base' };

type Style = { variant?: keyof typeof variants; size?: keyof typeof sizes };

export function Button({
  variant = 'secondary',
  size = 'sm',
  className,
  ...props
}: Style & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      className={cx(base, variants[variant], sizes[size], className)}
      {...props}
    />
  );
}

/** Icon-only button. The label is required: it names the button and shows as a tooltip. */
export function IconButton({
  label,
  className,
  children,
  ...props
}: { label: string; children: ReactNode } & ButtonHTMLAttributes<HTMLButtonElement>) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={cx(base, variants.ghost, 'size-10 shrink-0', className)}
      {...props}
    >
      {children}
    </button>
  );
}

export function ButtonLink({
  to,
  variant = 'secondary',
  size = 'sm',
  className,
  children,
}: Style & { to: string; className?: string; children: ReactNode }) {
  return (
    <Link to={to} className={cx(base, variants[variant], sizes[size], className)}>
      {children}
    </Link>
  );
}
