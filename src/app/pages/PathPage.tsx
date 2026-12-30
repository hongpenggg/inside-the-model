import { useParams } from 'react-router';
import { TopicRow } from '@/components/lesson/TopicList';
import { ButtonLink } from '@/components/ui/Button';
import { getPath, getTopic, isPresent, topicHref } from '@/content';
import { progressStore } from '@/lib/progress';
import { useStored } from '@/lib/storage';
import { Page, PageHeader, useTitle } from '../page';
import { NotFoundPage } from './ErrorPages';

export function PathPage() {
  const path = getPath(useParams().pathSlug ?? '');
  const { completed } = useStored(progressStore);
  useTitle(path?.title);
  if (!path) return <NotFoundPage />;
  const list = path.topics.map(getTopic).filter(isPresent);
  const next = list.find((t) => !completed.includes(t.slug));
  const started = list.some((t) => completed.includes(t.slug));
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
      </dl>
      {next ? (
        <ButtonLink to={topicHref(next)} variant="primary" size="md">
          {started ? 'Continue with' : 'Start with'} {next.title}
        </ButtonLink>
      ) : (
        <p className="font-semibold">You have completed every lesson in this path.</p>
      )}
      <ol className="mt-10">
        {list.map((t, i) => (
          <TopicRow key={t.slug} topic={t} position={i + 1} />
        ))}
      </ol>
    </Page>
  );
}
