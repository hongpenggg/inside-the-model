import { Suspense, use, useCallback, useEffect, useRef, useState } from 'react';
import { Link, useLocation, useSearchParams } from 'react-router';
import { Inspector } from '@/components/inspector/Inspector';
import { createInspectorStore, InspectorContext } from '@/components/inspector/store';
import { playgrounds, topics } from '@/content';
import type { Playground } from '@/content/types';
import { loadLab } from '@/labs';
import { LabHost } from '@/labs/LabHost';
import { parseConfigParam } from '@/lib/config';
import { cx } from '@/lib/format';
import { Loading, Page, PageHeader, useTitle } from '../page';
import { NotFoundPage } from './ErrorPages';

export function PlaygroundPage() {
  const { pathname } = useLocation();
  const playground = playgrounds.find((p) => p.path === pathname.replace(/\/$/, ''));
  return playground ? (
    <PlaygroundView key={playground.path} playground={playground} />
  ) : (
    <NotFoundPage />
  );
}

function PlaygroundView({ playground: p }: { playground: Playground }) {
  const [params] = useSearchParams();
  const active = p.labs.find((l) => l.id === params.get('lab')) ?? p.labs[0];
  useTitle(p.title);
  if (!active) return <NotFoundPage />;
  const lessons = topics.filter(
    (t) => t.minutes !== undefined && t.playground?.labId === active.id,
  );
  return (
    <Page className="lg:py-10">
      <PageHeader title={p.title}>
        <p>{p.summary}</p>
      </PageHeader>
      {p.labs.length > 1 && (
        <nav
          aria-label={`${p.title} labs`}
          className="mb-6 flex gap-1 overflow-x-auto border-b border-line"
        >
          {p.labs.map((l) => (
            <Link
              key={l.id}
              to={`${p.path}?lab=${l.id}`}
              preventScrollReset
              aria-current={l.id === active.id ? 'page' : undefined}
              className={cx(
                '-mb-px flex min-h-11 shrink-0 items-center border-b-2 px-3 font-medium',
                l.id === active.id
                  ? 'border-text'
                  : 'border-transparent text-muted hover:text-text',
              )}
            >
              {l.label}
            </Link>
          ))}
        </nav>
      )}
      <LabWithInspector key={active.id} labId={active.id} initialParam={params.get('c')} />
      {lessons.length > 0 && (
        <p className="mt-8 text-muted">
          Explained step by step in{' '}
          {lessons.map((t, i) => (
            <span key={t.slug}>
              {i > 0 && ', '}
              <Link
                to={`/learn/${t.slug}`}
                className="text-text underline decoration-line-strong underline-offset-4 hover:decoration-text"
              >
                {t.title}
              </Link>
            </span>
          ))}
          .
        </p>
      )}
    </Page>
  );
}

function LabWithInspector({ labId, initialParam }: { labId: string; initialParam: string | null }) {
  const [store] = useState(createInspectorStore);
  // Read once: later URL changes are written by this page, not navigations to follow.
  const [initial] = useState(() => parseConfigParam(initialParam));
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  useEffect(() => () => clearTimeout(timer.current), []);

  // The configuration lives in the URL, so refreshing or sharing the page restores it. Written with
  // history.replaceState, after a pause, to avoid re-rendering the route on every slider movement.
  const writeUrl = useCallback((diff: Record<string, unknown>) => {
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      const url = new URL(window.location.href);
      if (Object.keys(diff).length > 0) url.searchParams.set('c', JSON.stringify(diff));
      else url.searchParams.delete('c');
      window.history.replaceState(window.history.state, '', url);
    }, 300);
  }, []);

  return (
    <InspectorContext value={store}>
      <Suspense fallback={<Loading label="Loading the lab" />}>
        <div className="grid items-start gap-8 xl:grid-cols-[minmax(0,1fr)_25rem]">
          <LabHost labId={labId} initial={initial} shareable onConfigChange={writeUrl} />
          <aside
            aria-label="Inspector"
            className="min-w-0 xl:sticky xl:top-20 xl:max-h-[calc(100dvh-6rem)] xl:overflow-y-auto xl:pr-1"
          >
            <LabInspector labId={labId} />
          </aside>
        </div>
      </Suspense>
    </InspectorContext>
  );
}

const LabInspector = ({ labId }: { labId: string }) => <Inspector lab={use(loadLab(labId))} />;
