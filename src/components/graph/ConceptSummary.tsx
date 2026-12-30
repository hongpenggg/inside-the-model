import { Link } from 'react-router';
import { ButtonLink } from '@/components/ui/Button';
import { Prose } from '@/components/ui/Prose';
import { getTopic, isPresent, playgroundHref } from '@/content';
import type { Concept } from '@/content/types';
import { links } from './views';

const linkClass = 'underline decoration-line-strong underline-offset-4 hover:decoration-text';

/** The selected concept, beside the graph. `href` gives the link that selects another one. */
export function ConceptSummary({
  concept,
  href,
}: {
  concept: Concept;
  href: (slug: string) => string;
}) {
  const { prerequisites, unlocks, related } = links(concept.slug);
  const topics = concept.topics.map(getTopic).filter(isPresent);
  const lists = [
    { title: 'Know this first', list: prerequisites, empty: 'Nothing: a starting point.' },
    { title: 'Unlocks', list: unlocks, empty: 'Nothing further yet.' },
    { title: 'Related', list: related, empty: '' },
  ];
  return (
    <section aria-label="Selected concept" className="min-w-0 space-y-5">
      <div aria-live="polite">
        <h2 className="text-xl">{concept.title}</h2>
        <p className="text-sm text-muted">{concept.group}</p>
      </div>
      <Prose>{concept.definition}</Prose>
      <ButtonLink to={`/concepts/${concept.slug}`} variant="primary" size="md">
        Open concept page
      </ButtonLink>
      {lists.map(
        ({ title, list, empty }) =>
          (list.length > 0 || empty) && (
            <div key={title}>
              <h3 className="text-base font-semibold">{title}</h3>
              {list.length === 0 && <p className="text-sm text-muted">{empty}</p>}
              <ul className="flex flex-wrap gap-x-4">
                {list.map((c) => (
                  <li key={c.slug}>
                    <Link to={href(c.slug)} className={`inline-block py-1 ${linkClass}`}>
                      {c.title}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ),
      )}
      {topics.length > 0 && (
        <div>
          <h3 className="text-base font-semibold">Lessons and labs</h3>
          <ul>
            {topics.map((t) => (
              <li key={t.slug} className="flex flex-wrap gap-x-4 py-1">
                <span>{t.title}</span>
                {t.minutes !== undefined && (
                  <Link
                    to={`/learn/${t.slug}`}
                    className={linkClass}
                    aria-label={`Lesson: ${t.title}`}
                  >
                    Lesson
                  </Link>
                )}
                {t.playground && (
                  <Link
                    to={playgroundHref(t.playground)}
                    className={linkClass}
                    aria-label={`Lab: ${t.title}`}
                  >
                    Lab
                  </Link>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
