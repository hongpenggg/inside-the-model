import { Trash2 } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router';
import { Button, ButtonLink, IconButton } from '@/components/ui/Button';
import { getTopic, isPresent, playgrounds, topicHref, topics } from '@/content';
import {
  clearProgress,
  experimentStore,
  progressStore,
  type SavedExperiment,
} from '@/lib/progress';
import { useStored } from '@/lib/storage';
import { Page, PageHeader, useTitle } from '../page';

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
  const lessons = topics.filter((t) => t.minutes !== undefined);
  const done = lessons.filter((t) => completed.includes(t.slug));
  const empty = recent.length === 0 && completed.length === 0 && experiments.length === 0;
  return (
    <Page>
      <PageHeader title="Your progress">
        <p>Stored only in this browser. There is no account, and nothing is sent anywhere.</p>
      </PageHeader>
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
            <progress
              aria-label="Lessons completed"
              value={done.length}
              max={lessons.length}
              className="mb-6 h-2 w-full overflow-hidden rounded-full [&::-moz-progress-bar]:bg-text [&::-webkit-progress-bar]:bg-line [&::-webkit-progress-value]:bg-text"
            />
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
                  }}
                >
                  Clear everything
                </Button>
                <Button onClick={() => setConfirming(false)}>Keep it</Button>
              </div>
            ) : (
              <Button onClick={() => setConfirming(true)}>Clear progress</Button>
            )}
          </section>
        </div>
      )}
    </Page>
  );
}
