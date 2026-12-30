import { Fragment, type ReactNode } from 'react';
import { Link } from 'react-router';
import { cx } from '@/lib/format';
import { Tex } from './Math';
import { ScrollX } from './ScrollX';

const INLINE = /(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g;

function inline(text: string): ReactNode {
  return text.split(INLINE).map((part, i) => {
    if (part.startsWith('$') && part.length > 2) return <Tex key={i}>{part.slice(1, -1)}</Tex>;
    if (part.startsWith('**')) return <strong key={i}>{inline(part.slice(2, -2))}</strong>;
    if (part.startsWith('*') && part.length > 2) return <em key={i}>{part.slice(1, -1)}</em>;
    if (part.startsWith('`') && part.length > 2)
      return (
        <code key={i} className="rounded bg-raised px-1 py-0.5 font-mono text-[0.9em]">
          {part.slice(1, -1)}
        </code>
      );
    const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(part);
    if (link?.[1] && link[2]) {
      const cls = 'underline decoration-line-strong underline-offset-4 hover:decoration-text';
      return link[2].startsWith('/') ? (
        <Link key={i} to={link[2]} className={cls}>
          {link[1]}
        </Link>
      ) : (
        <a key={i} href={link[2]} className={cls} target="_blank" rel="noreferrer">
          {link[1]}
        </a>
      );
    }
    return <Fragment key={i}>{part}</Fragment>;
  });
}

/**
 * Minimal markup for curated lesson text. Blocks are separated by blank lines: paragraphs, "- " and
 * "1. " lists, "### " headings and $$display math$$. Inline: **bold**, *italic*, `code`, $math$, [text](url).
 */
export function Prose({ children, className }: { children: string; className?: string }) {
  const blocks = children.trim().split(/\n\s*\n/);
  return (
    <div className={cx('max-w-[68ch] space-y-4', className)}>
      {blocks.map((raw, i) => {
        const block = raw.trim();
        const lines = block.split('\n').map((l) => l.trim());
        if (block.startsWith('$$'))
          return (
            <ScrollX key={i} label="Equation" className="py-1">
              <Tex display>{block.replace(/^\$\$|\$\$$/g, '').trim()}</Tex>
            </ScrollX>
          );
        if (block.startsWith('### '))
          return (
            <h3 key={i} className="pt-2 text-lg">
              {inline(block.slice(4))}
            </h3>
          );
        const ordered = lines.every((l) => /^\d+\. /.test(l));
        if (ordered || lines.every((l) => l.startsWith('- '))) {
          const List = ordered ? 'ol' : 'ul';
          return (
            <List
              key={i}
              className={cx('space-y-1.5 pl-5', ordered ? 'list-decimal' : 'list-disc')}
            >
              {lines.map((l, j) => (
                <li key={j} className="marker:text-muted">
                  {inline(l.replace(/^(- |\d+\. )/, ''))}
                </li>
              ))}
            </List>
          );
        }
        return <p key={i}>{inline(lines.join(' '))}</p>;
      })}
    </div>
  );
}
