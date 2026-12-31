import { Link } from 'react-router';
import { learningPaths } from '@/content';
import { progressStore } from '@/lib/progress';
import { useStored } from '@/lib/storage';
import { Page, PageHeader, useTitle } from '../page';
import { duration, ProgressBar, pathProgress } from './PathProgress';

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
          const { list, done, minutes } = pathProgress(p, completed);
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
                {list.length === 1 ? '1 lesson' : `${list.length} lessons`}, about{' '}
                {duration(minutes)}
                {done > 0 && `. ${done} completed`}
              </p>
              {done > 0 && (
                <div className="my-1 max-w-xs">
                  <ProgressBar
                    label={`${p.title}: lessons completed`}
                    value={done}
                    max={list.length}
                  />
                </div>
              )}
              <p className="text-sm text-muted">Assumes {p.assumes}</p>
            </li>
          );
        })}
      </ul>
    </Page>
  );
}
