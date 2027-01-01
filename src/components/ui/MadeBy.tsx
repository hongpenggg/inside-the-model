import { ArrowUpRight } from 'lucide-react';
import { cx } from '@/lib/format';

const MAKER = { name: 'hongpenggg', href: 'https://hongpenggg.github.io' };

/** Says whose project this is, and links to them. `badge` is the outlined form used on the homepage. */
export function MadeBy({ badge = false }: { badge?: boolean }) {
  return (
    <a
      href={MAKER.href}
      rel="me"
      className={cx(
        'group inline-flex items-center gap-1.5 text-sm text-muted hover:text-text',
        badge && 'min-h-11 rounded-full border border-line-strong px-4 hover:border-text',
      )}
    >
      <span>
        A personal project by{' '}
        <span className="font-semibold text-text group-hover:underline group-hover:underline-offset-4">
          {MAKER.name}
        </span>
      </span>
      <ArrowUpRight size={16} aria-hidden />
    </a>
  );
}
