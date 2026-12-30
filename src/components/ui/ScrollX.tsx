import { useEffect, useRef, useState, type ReactNode } from 'react';
import { cx } from '@/lib/format';

/** Scrolls sideways when its content is too wide, and joins the tab order only while it does. */
export function ScrollX({
  label,
  className,
  children,
}: {
  label: string;
  className?: string;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [overflows, setOverflows] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const measure = () => setOverflows(el.scrollWidth > el.clientWidth + 1);
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);
    void document.fonts?.ready.then(measure);
    return () => ro.disconnect();
  }, []);
  return (
    <div
      ref={ref}
      className={cx('overflow-x-auto overflow-y-hidden', className)}
      {...(overflows && { tabIndex: 0, role: 'region', 'aria-label': label })}
    >
      {children}
    </div>
  );
}
