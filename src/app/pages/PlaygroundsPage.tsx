import { Link } from 'react-router';
import { playgrounds } from '@/content';
import { Page, PageHeader, useTitle } from '../page';

export function PlaygroundsPage() {
  useTitle('Playgrounds');
  return (
    <Page>
      <PageHeader title="Playgrounds">
        <p>Go straight to the instruments. Each one computes real results from whatever you set.</p>
      </PageHeader>
      <ul className="grid gap-x-12 lg:grid-cols-2">
        {playgrounds.map((p) => (
          <li key={p.path} className="border-t border-line py-6">
            <h2 className="text-xl">
              <Link to={p.path} className="hover:underline hover:underline-offset-4">
                {p.title}
              </Link>
            </h2>
            <p className="mt-1 max-w-[56ch] text-muted">{p.summary}</p>
            {p.labs.length > 1 && (
              <ul className="mt-3 flex flex-wrap gap-2 text-sm">
                {p.labs.map((l) => (
                  <li key={l.id}>
                    <Link
                      to={`${p.path}?lab=${l.id}`}
                      className="flex min-h-9 items-center rounded-full border border-line px-3 hover:border-line-strong"
                    >
                      {l.label}
                    </Link>
                  </li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ul>
    </Page>
  );
}
