import { useEffect, type ReactNode } from 'react';
import { cx } from '@/lib/format';

export function useTitle(title?: string) {
  useEffect(() => {
    document.title = title ? `${title} | Inside the Model` : 'Inside the Model';
  }, [title]);
}

export const Page = ({ children, className }: { children: ReactNode; className?: string }) => (
  <div className={cx('mx-auto w-full max-w-[90rem] px-4 py-10 sm:px-8 lg:py-14', className)}>
    {children}
  </div>
);

export const PageHeader = ({ title, children }: { title: string; children?: ReactNode }) => (
  <header className="mb-10 max-w-3xl space-y-3">
    <h1 className="text-2xl">{title}</h1>
    {children && <div className="text-lg text-muted">{children}</div>}
  </header>
);

/** `tall` holds a screen of space, so the footer does not jump when a whole lab or lesson arrives. */
export const Loading = ({ label = 'Loading', tall }: { label?: string; tall?: boolean }) => (
  <p role="status" className={cx('py-16 text-center text-muted', tall && 'min-h-dvh')}>
    {label}
  </p>
);
