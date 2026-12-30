import { Check } from 'lucide-react';
import { Link } from 'react-router';
import { DifficultyLabel } from '@/components/ui/misc';
import { getTopic, isPresent, playgroundHref, topicHref } from '@/content';
import type { Topic } from '@/content/types';
import { progressStore } from '@/lib/progress';
import { useStored } from '@/lib/storage';

const linkClass = 'underline decoration-line-strong underline-offset-4 hover:decoration-text';

/** One topic as a row: what it is, how hard, how long, and what to know first. */
export function TopicRow({ topic: t, position }: { topic: Topic; position?: number }) {
  const done = useStored(progressStore).completed.includes(t.slug);
  const prerequisites = t.prerequisites.map(getTopic).filter(isPresent);
  return (
    <li className="grid gap-x-8 gap-y-2 border-t border-line py-5 md:grid-cols-[minmax(0,1fr)_15rem]">
      <div className="flex min-w-0 gap-4">
        {position !== undefined && (
          <span className="w-6 shrink-0 text-lg text-muted tabular-nums">{position}</span>
        )}
        <div className="min-w-0">
          <h3 className="text-lg">
            <Link to={topicHref(t)} className="hover:underline hover:underline-offset-4">
              {t.title}
            </Link>
            {done && (
              <span className="ml-3 inline-flex items-center gap-1 text-sm font-medium text-muted">
                <Check size={16} aria-hidden /> Completed
              </span>
            )}
          </h3>
          <p className="max-w-[62ch] text-muted">{t.summary}</p>
          {prerequisites.length > 0 && (
            <p className="mt-1 text-sm text-muted">
              Builds on{' '}
              {prerequisites.map((p, i) => (
                <span key={p.slug}>
                  {i > 0 && ', '}
                  <Link to={topicHref(p)} className={linkClass}>
                    {p.title}
                  </Link>
                </span>
              ))}
            </p>
          )}
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-sm md:flex-col md:items-start">
        <DifficultyLabel level={t.difficulty} />
        {t.minutes !== undefined && (
          <Link to={`/learn/${t.slug}`} className={linkClass}>
            Lesson, {t.minutes} min
          </Link>
        )}
        {t.playground && (
          <Link to={playgroundHref(t.playground)} className={linkClass}>
            Playground
          </Link>
        )}
      </div>
    </li>
  );
}
