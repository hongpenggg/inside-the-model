import { useEffect, useMemo, useRef } from 'react';
import type { EquationDefinition } from '@/content/types';
import { cx } from '@/lib/format';
import { expandSyms, stackClauses, stripSyms } from '@/lib/latex';
import { Tex } from '../ui/Math';
import { CopyButton, roleColor } from '../ui/misc';
import { Prose } from '../ui/Prose';
import { ScrollX } from '../ui/ScrollX';
import { useInspector } from './store';

/**
 * An equation whose symbols can be selected, by clicking them or from the list of buttons below it.
 * Selecting one explains it and highlights its operation in the other views.
 */
export function EquationBlock({ equation: eq }: { equation: EquationDefinition }) {
  const symbolId = useInspector((s) => s.symbolId);
  const activeOp = useInspector((s) => s.activeOp);
  const values = useInspector((s) => s.symbols);
  const select = useInspector((s) => s.selectSymbol);
  const box = useRef<HTMLDivElement>(null);
  const html = useMemo(() => {
    const roles = new Map(eq.symbols.map((s) => [s.id, s.role]));
    return expandSyms(stackClauses(eq.latex), (id) => roles.get(id));
  }, [eq]);
  const selected = eq.symbols.find((s) => s.id === symbolId);

  // KaTeX produces static HTML, so selection is reflected onto it after render.
  useEffect(() => {
    box.current?.querySelectorAll<HTMLElement>('[data-symbol]').forEach((el) => {
      const s = eq.symbols.find((x) => x.id === el.dataset.symbol);
      el.toggleAttribute(
        'data-on',
        s !== undefined &&
          (s.id === symbolId || (s.operationId !== undefined && s.operationId === activeOp)),
      );
    });
  }, [symbolId, activeOp, eq, html]);

  const choose = (id: string | undefined) => {
    const s = eq.symbols.find((x) => x.id === id);
    if (s) select(s.id === symbolId ? null : s.id, s.operationId);
  };

  return (
    <figure className="min-w-0 space-y-2">
      <figcaption className="flex items-center justify-between gap-2">
        <span className="font-semibold">{eq.title}</span>
        <CopyButton text={stripSyms(eq.latex)} label="Copy LaTeX" />
      </figcaption>
      {/* Mouse shortcut only: the buttons below offer the same selection to the keyboard. */}
      <div
        ref={box}
        className="eq"
        onClick={(e) =>
          choose((e.target as HTMLElement).closest<HTMLElement>('[data-symbol]')?.dataset.symbol)
        }
      >
        <ScrollX label={eq.title}>
          <Tex display>{html}</Tex>
        </ScrollX>
      </div>
      <Prose className="text-sm text-muted">{eq.explanation}</Prose>
      <div className="flex flex-wrap gap-1" role="group" aria-label={`Symbols in ${eq.title}`}>
        {eq.symbols.map((s) => (
          <button
            key={s.id}
            type="button"
            aria-pressed={s.id === symbolId}
            onClick={() => choose(s.id)}
            className={cx(
              'flex min-h-9 items-center gap-2 rounded-md border px-2.5 text-sm',
              s.id === symbolId ? 'border-text bg-raised' : 'border-line hover:border-line-strong',
            )}
            style={{ color: s.role && roleColor(s.role) }}
          >
            <span aria-hidden>
              <Tex>{s.latex}</Tex>
            </span>
            <span className="text-muted">{s.label}</span>
          </button>
        ))}
      </div>
      <div aria-live="polite">
        {selected && (
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 rounded-md bg-raised p-3 text-sm">
            <dt className="col-span-2 text-base font-semibold">{selected.label}</dt>
            <dd className="col-span-2 mb-1">
              <Prose>{selected.meaning}</Prose>
            </dd>
            {selected.shape && (
              <>
                <dt className="text-muted">Shape</dt>
                <dd className="font-mono">{selected.shape}</dd>
              </>
            )}
            {values[selected.id] !== undefined && (
              <>
                <dt className="text-muted">Now</dt>
                <dd
                  className="font-mono break-words tabular-nums"
                  style={{ color: roleColor(selected.role) }}
                >
                  {values[selected.id]}
                </dd>
              </>
            )}
          </dl>
        )}
      </div>
      {eq.steps && (
        <details className="text-sm">
          <summary className="py-1 text-muted hover:text-text">Show the derivation</summary>
          <ol className="mt-2 space-y-3 border-l-2 border-line pl-4">
            {eq.steps.map((s, i) => (
              <li key={i}>
                <ScrollX label="Derivation step">
                  <Tex display>{s.latex}</Tex>
                </ScrollX>
                <Prose className="text-muted">{s.note}</Prose>
              </li>
            ))}
          </ol>
        </details>
      )}
    </figure>
  );
}
