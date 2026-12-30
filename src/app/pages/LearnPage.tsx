import { Link } from 'react-router';
import { getTopic, isPresent, learningPaths } from '@/content';
import { progressStore } from '@/lib/progress';
import { useStored } from '@/lib/storage';
import { Page, PageHeader, useTitle } from '../page';

export function LearnPage() {
  useTitle('Learning paths');
  const { completed } = useStored(progressStore);
  return (
    <Page>
      <PageHeader title="Learning paths">
        <p>
          Ordered routes through the material. Nothing is locked, so skip whatever you already know.
        </p>
      </PageHeader>
      <ul className="grid gap-x-12 lg:grid-cols-2">
        {learningPaths.map((p) => {
          const list = p.topics.map(getTopic).filter(isPresent);
          const minutes = list.reduce((n, t) => n + (t.minutes ?? 0), 0);
          const done = list.filter((t) => completed.includes(t.slug)).length;
          return (
            <li key={p.slug} className="border-t border-line py-7">
              <h2 className="text-xl">
                <Link
                  to={`/learning-paths/${p.slug}`}
                  className="hover:underline hover:underline-offset-4"
                >
                  {p.title}
                </Link>
              </h2>
              <p className="mt-1 max-w-[56ch] text-muted">{p.summary}</p>
              <p className="mt-3 text-sm">
                {list.length} lessons, about {minutes} minutes
                {done > 0 && `. ${done} completed`}
              </p>
              <p className="text-sm text-muted">Assumes {p.assumes}</p>
            </li>
          );
        })}
      </ul>
    </Page>
  );
}
