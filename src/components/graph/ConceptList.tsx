import { Link } from 'react-router';
import type { Concept } from '@/content/types';
import { groups, links } from './views';

/** The graph as text: every concept by category, with what it needs. */
export function ConceptList({
  concepts,
  graphHref,
}: {
  concepts: Concept[];
  graphHref: (slug: string) => string;
}) {
  return (
    <div className="space-y-10">
      {groups.map((g) => {
        const list = concepts.filter((c) => c.group === g);
        if (list.length === 0) return null;
        return (
          <section key={g} aria-label={g}>
            <h2 className="mb-2 text-xl">{g}</h2>
            <ul>
              {list.map((c) => {
                const { prerequisites } = links(c.slug);
                return (
                  <li
                    key={c.slug}
                    className="grid gap-x-8 border-t border-line py-3 md:grid-cols-[16rem_minmax(0,1fr)_auto] md:items-baseline"
                  >
                    <Link
                      to={`/concepts/${c.slug}`}
                      className="py-1 font-semibold hover:underline hover:underline-offset-4"
                    >
                      {c.title}
                    </Link>
                    <p className="text-sm text-muted">
                      {prerequisites.length === 0 ? (
                        'A starting point.'
                      ) : (
                        <>
                          Needs{' '}
                          {prerequisites.map((p, i) => (
                            <span key={p.slug}>
                              {i > 0 && ', '}
                              <Link
                                to={`/concepts/${p.slug}`}
                                className="inline-block py-1 text-text underline decoration-line-strong underline-offset-4"
                              >
                                {p.title}
                              </Link>
                            </span>
                          ))}
                        </>
                      )}
                    </p>
                    <Link
                      to={graphHref(c.slug)}
                      aria-label={`Show in graph: ${c.title}`}
                      className="justify-self-start py-1 text-sm text-muted underline decoration-line underline-offset-4 hover:text-text"
                    >
                      Show in graph
                    </Link>
                  </li>
                );
              })}
            </ul>
          </section>
        );
      })}
    </div>
  );
}
