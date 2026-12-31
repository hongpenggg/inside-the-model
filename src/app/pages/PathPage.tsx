import { Link, useParams } from 'react-router';
import { TopicRow } from '@/components/lesson/TopicList';
import { ButtonLink } from '@/components/ui/Button';
import { getPath, getTopic, isPresent, learningPaths, topicHref } from '@/content';
import { progressStore } from '@/lib/progress';
import { useStored } from '@/lib/storage';
import { Page, PageHeader, useTitle } from '../page';
import { NotFoundPage } from './ErrorPages';
import { duration, ProgressBar, pathProgress } from './PathProgress';

export function PathPage() {
  const path = getPath(useParams().pathSlug ?? '');
  const { completed } = useStored(progressStore);
  useTitle(path?.title);
  if (!path) return <NotFoundPage />;
  const { list, done, next, minutes, remaining } = pathProgress(path, completed);
  const assumed = (path.assumesTopics ?? []).map(getTopic).filter(isPresent);
  const following = learningPaths[learningPaths.indexOf(path) + 1];
  return (
    <Page>
      <PageHeader title={path.title}>
        <p>{path.summary}</p>
      </PageHeader>
      <dl className="mb-8 max-w-[68ch] space-y-2">
        <div>
          <dt className="inline font-semibold">Where it takes you: </dt>
          <dd className="inline">{path.outcome}</dd>
        </div>
        <div>
          <dt className="inline font-semibold">What it assumes: </dt>
          <dd className="inline">{path.assumes}</dd>
        </div>
        {assumed.length > 0 && (
          <div>
            <dt className="inline font-semibold">Catch up with: </dt>
            <dd className="inline">
              {assumed.map((t, i) => (
                <span key={t.slug}>
                  {i > 0 && ', '}
                  <Link
                    to={topicHref(t)}
                    className="underline decoration-line-strong underline-offset-4"
                  >
                    {t.title}
                  </Link>
                </span>
              ))}
            </dd>
          </div>
        )}
      </dl>
      <div className="mb-6 max-w-[68ch] space-y-2">
        <p>
          {done} of {list.length} lessons completed. About {duration(minutes)} in all
          {done > 0 && remaining > 0 && `, ${duration(remaining)} left`}.
        </p>
        <ProgressBar label="Lessons completed in this path" value={done} max={list.length} />
      </div>
      {next ? (
        <ButtonLink to={topicHref(next)} variant="primary" size="md">
          {done > 0 ? 'Continue with' : 'Start with'} {next.title}
        </ButtonLink>
      ) : (
        <div className="space-y-3">
          <p className="font-semibold">You have completed every lesson in this path.</p>
          {following && (
            <ButtonLink to={`/learning-paths/${following.slug}`} size="md">
              Go on to {following.title}
            </ButtonLink>
          )}
        </div>
      )}
      <h2 className="mt-12 mb-4 text-xl">Lessons in order</h2>
      <ol>
        {list.map((t, i) => (
          <TopicRow key={t.slug} topic={t} position={i + 1} />
        ))}
      </ol>
    </Page>
  );
}
