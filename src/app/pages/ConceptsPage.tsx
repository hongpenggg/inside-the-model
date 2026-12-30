import { Link } from 'react-router';
import { concepts } from '@/content';
import { Page, PageHeader, useTitle } from '../page';

export function ConceptsPage() {
  useTitle('Concepts');
  const groups = [...new Set(concepts.map((c) => c.group))];
  return (
    <Page>
      <PageHeader title="Concepts">
        <p>Short definitions, with what to know first and where each idea leads.</p>
      </PageHeader>
      <div className="grid gap-x-12 gap-y-10 md:grid-cols-2 lg:grid-cols-3">
        {groups.map((g) => (
          <section key={g}>
            <h2 className="mb-2 text-lg">{g}</h2>
            <ul>
              {concepts
                .filter((c) => c.group === g)
                .map((c) => (
                  <li key={c.slug} className="border-t border-line">
                    <Link
                      to={`/concepts/${c.slug}`}
                      className="flex min-h-11 items-center hover:underline"
                    >
                      {c.title}
                    </Link>
                  </li>
                ))}
            </ul>
          </section>
        ))}
      </div>
    </Page>
  );
}
