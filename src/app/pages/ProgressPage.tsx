import { Trash2 } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router';
import { Button, ButtonLink, IconButton } from '@/components/ui/Button';
import { getTopic, isPresent, learningPaths, playgrounds, topicHref, topics } from '@/content';
import {
  clearProgress,
  experimentStore,
  progressStore,
  type SavedExperiment,
} from '@/lib/progress';
import { useStored } from '@/lib/storage';
import { Page, PageHeader, useTitle } from '../page';
import { duration, ProgressBar, pathProgress } from './PathProgress';

export function experimentHref(e: SavedExperiment): string | null {
  const page = playgrounds.find((p) => p.labs.some((l) => l.id === e.labId));
  if (!page) return null;
  const q = new URLSearchParams({ lab: e.labId, c: JSON.stringify(e.config) });
  return `${page.path}?${q}`;
}

export function ProgressPage() {
  useTitle('Your progress');
  const { recent, completed } = useStored(progressStore);
  const experiments = useStored(experimentStore);
  const [confirming, setConfirming] = useState(false);
  const [cleared, setCleared] = useState(false);
  const lessons = topics.filter((t) => t.minutes !== undefined);
  const done = lessons.filter((t) => completed.includes(t.slug));
  const empty = recent.length === 0 && completed.length === 0 && experiments.length === 0;
  return (
    <Page>
      <PageHeader title="Your progress">
        <p>
          Stored only in this browser. There is no account, and nothing is sent anywhere, so it does
          not follow you to another device, and clearing the browser’s site data removes it.
        </p>
      </PageHeader>
      <p role="status" className={cleared ? 'mb-6 font-semibold' : 'sr-only'}>
        {cleared ? 'Progress and saved experiments were cleared.' : ''}
      </p>
      <section aria-labelledby="paths-heading" className="mb-12">
        <h2 id="paths-heading" className="mb-3 text-xl">
          Learning paths
        </h2>
        <ul className="grid gap-x-12 lg:grid-cols-2">
          {learningPaths.map((p) => {
            const { list, done, next, remaining } = pathProgress(p, completed);
            return (
              <li key={p.slug} className="space-y-1.5 border-t border-line py-4">
                <h3 className="text-base font-semibold">
                  <Link to={`/learning-paths/${p.slug}`} className="hover:underline">
                    {p.title}
                  </Link>
                </h3>
                <ProgressBar
                  label={`${p.title}: lessons completed`}
                  value={done}
                  max={list.length}
                />
                <p className="text-sm text-muted">
                  {done} of {list.length} completed
                  {next ? (
                    <>
                      , about {duration(remaining)} left. Next:{' '}
                      <Link
                        to={topicHref(next)}
                        className="text-text underline decoration-line-strong underline-offset-4"
                      >
                        {next.title}
                      </Link>
                    </>
                  ) : (
                    '. Path finished.'
                  )}
                </p>
              </li>
            );
          })}
        </ul>
      </section>
      {empty ? (
        <div className="space-y-4 border-t border-line pt-8">
          <p className="max-w-[60ch]">
            Nothing here yet. Lessons you open and complete, and experiments you save from a lab,
            will be listed on this page.
          </p>
          <ButtonLink to="/learn" variant="primary" size="md">
            Choose a learning path
          </ButtonLink>
        </div>
      ) : (
        <div className="grid gap-12 lg:grid-cols-2">
          <section>
            <h2 className="text-xl">Lessons</h2>
            <p className="mt-1 mb-3">
              {done.length} of {lessons.length} completed
            </p>
            <div className="mb-6">
              <ProgressBar label="Lessons completed" value={done.length} max={lessons.length} />
            </div>
            {recent.length > 0 && <h3 className="mb-2 text-lg">Recently viewed</h3>}
            <ul>
              {recent
                .map(getTopic)
                .filter(isPresent)
                .map((t) => (
                  <li key={t.slug} className="border-t border-line">
                    <Link
                      to={topicHref(t)}
                      className="flex min-h-12 items-center justify-between gap-4 hover:underline"
                    >
                      {t.title}
                      {completed.includes(t.slug) && (
                        <span className="text-sm text-muted">Completed</span>
                      )}
                    </Link>
                  </li>
                ))}
            </ul>
          </section>
          <section>
            <h2 className="mb-3 text-xl">Saved experiments</h2>
            {experiments.length === 0 && (
              <p className="max-w-[50ch] text-muted">
                None yet. Use Save at the top of any lab to keep its current settings.
              </p>
            )}
            <ul>
              {experiments.map((e) => {
                const href = experimentHref(e);
                return (
                  <li key={e.id} className="flex min-h-14 items-center gap-3 border-t border-line">
                    <div className="mr-auto min-w-0">
                      {href ? (
                        <Link to={href} className="block truncate hover:underline">
                          {e.name}
                        </Link>
                      ) : (
                        <span className="block truncate">
                          {e.name} (this lab is no longer available)
                        </span>
                      )}
                      <time dateTime={e.savedAt} className="text-sm text-muted">
                        {new Date(e.savedAt).toLocaleDateString(undefined, { dateStyle: 'medium' })}
                      </time>
                    </div>
                    <IconButton
                      label={`Delete ${e.name}`}
                      onClick={() => experimentStore.set((all) => all.filter((x) => x.id !== e.id))}
                    >
                      <Trash2 size={18} aria-hidden />
                    </IconButton>
                  </li>
                );
              })}
            </ul>
          </section>
          <section className="lg:col-span-2">
            {confirming ? (
              <div className="flex flex-wrap items-center gap-3">
                <p>Delete all progress and saved experiments from this browser?</p>
                <Button
                  variant="primary"
                  onClick={() => {
                    clearProgress();
                    setConfirming(false);
                    setCleared(true);
                  }}
                >
                  Clear everything
                </Button>
                <Button autoFocus onClick={() => setConfirming(false)}>
                  Keep it
                </Button>
              </div>
            ) : (
              <Button
                onClick={() => {
                  setConfirming(true);
                  setCleared(false);
                }}
              >
                Clear progress
              </Button>
            )}
          </section>
        </div>
      )}
    </Page>
  );
}
