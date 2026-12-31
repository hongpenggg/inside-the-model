import { Check, FlaskConical } from 'lucide-react';
import { Suspense, use, useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { Link, useParams } from 'react-router';
import { EquationBlock } from '@/components/inspector/EquationPanel';
import { Inspector } from '@/components/inspector/Inspector';
import {
  createInspectorStore,
  InspectorContext,
  type InspectorStore,
} from '@/components/inspector/store';
import { KnowledgeCheck } from '@/components/lesson/KnowledgeCheck';
import { Button } from '@/components/ui/Button';
import { DifficultyLabel } from '@/components/ui/misc';
import { Prose } from '@/components/ui/Prose';
import { getTopic, isPresent, loadLesson, topicHref, topics } from '@/content';
import type { LessonDefinition, LessonSection, Topic } from '@/content/types';
import { loadLab } from '@/labs';
import { LabHost } from '@/labs/LabHost';
import { useMediaQuery } from '@/lib/hooks';
import { markViewed, progressStore, setCompleted } from '@/lib/progress';
import { useStored } from '@/lib/storage';
import { Loading, Page, useTitle } from '../page';
import { NotFoundPage } from './ErrorPages';

const linkClass = 'underline decoration-line-strong underline-offset-4 hover:decoration-text';

export function LessonPage() {
  const { topicSlug = '' } = useParams();
  const topic = getTopic(topicSlug);
  const lesson = loadLesson(topicSlug);
  if (!topic || !lesson) return <NotFoundPage />;
  return (
    <Suspense fallback={<Loading tall label="Loading the lesson" />}>
      <Lesson key={topicSlug} topic={topic} promise={lesson} />
    </Suspense>
  );
}

function SectionInspector({ section, store }: { section: LessonSection; store: InspectorStore }) {
  const lab = use(loadLab(section.labId ?? ''));
  return (
    <InspectorContext value={store}>
      <Inspector key={section.id} lab={lab} extra={section.equations} />
    </InspectorContext>
  );
}

function Lesson({ topic, promise }: { topic: Topic; promise: Promise<LessonDefinition> }) {
  const lesson = use(promise);
  const wide = useMediaQuery('(min-width: 80rem)');
  useTitle(topic.title);
  useEffect(() => markViewed(topic.slug), [topic.slug]);
  // The section in a link does not exist until the lesson has loaded, so the browser cannot scroll to it.
  useEffect(() => {
    document.getElementById(decodeURIComponent(window.location.hash.slice(1)))?.scrollIntoView();
  }, []);

  // Each section has its own store, so its prose, equations and lab share one selection.
  const [stores] = useState(
    () => new Map(lesson.sections.map((s) => [s.id, createInspectorStore()])),
  );
  const storeOf = (id: string) => stores.get(id) as InspectorStore;
  const labSections = lesson.sections.filter((s) => s.labId);
  const [current, setCurrent] = useState(lesson.sections[0]?.id);
  const [labFocus, setLabFocus] = useState(labSections[0]?.id);
  const inspected = labSections.find((s) => s.id === labFocus) ?? labSections[0];
  const inspectedStore = inspected && storeOf(inspected.id);

  const onSectionVisible = useCallback((s: LessonSection) => {
    setCurrent(s.id);
    if (s.labId) setLabFocus(s.id);
  }, []);

  const lessons = topics.filter((t) => t.minutes !== undefined);
  const position = lessons.findIndex((t) => t.slug === topic.slug);
  const previous = lessons[position - 1];
  const next = lessons[position + 1];
  const prerequisites = topic.prerequisites.map(getTopic).filter(isPresent);
  const related = topic.related.map(getTopic).filter(isPresent);

  return (
    <Page className="grid gap-x-10 lg:grid-cols-[13rem_minmax(0,1fr)] xl:grid-cols-[13rem_minmax(0,1fr)_23rem] lg:py-10">
      <aside className="hidden lg:block">
        <nav
          aria-label="In this lesson"
          className="sticky top-24 max-h-[calc(100dvh-7rem)] space-y-6 overflow-y-auto pb-6 text-sm"
        >
          <ul className="border-l border-line">
            {[...lesson.sections, { id: 'check', title: 'Check your understanding' }].map((s) => (
              <li key={s.id}>
                <a
                  href={`#${s.id}`}
                  aria-current={s.id === current ? 'location' : undefined}
                  className="-ml-px block border-l-2 border-transparent py-1.5 pl-4 text-muted hover:text-text aria-[current]:border-text aria-[current]:font-semibold aria-[current]:text-text"
                >
                  {s.title}
                </a>
              </li>
            ))}
          </ul>
          <TopicLinks title="Know this first" topics={prerequisites} />
          <TopicLinks title="Related" topics={related} />
        </nav>
      </aside>

      <article className="min-w-0">
        <header className="mb-10 space-y-4">
          <h1 className="text-2xl">{topic.title}</h1>
          <p className="max-w-[60ch] text-lg text-muted">{topic.summary}</p>
          <div className="flex flex-wrap gap-x-6 gap-y-1 text-sm text-muted">
            <DifficultyLabel level={topic.difficulty} />
            <span>{topic.minutes} minutes</span>
            {lesson.lastReviewed && (
              <span>
                Last reviewed <time dateTime={lesson.lastReviewed}>{lesson.lastReviewed}</time>
              </span>
            )}
          </div>
          <div>
            <h2 className="mb-2 text-base">After this lesson you can</h2>
            <ul className="max-w-[68ch] list-disc space-y-1 pl-5">
              {lesson.objectives.map((o) => (
                <li key={o}>{o}</li>
              ))}
            </ul>
          </div>
          {prerequisites.length > 0 && (
            <p className="text-sm text-muted lg:hidden">
              Know this first:{' '}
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
        </header>

        {lesson.sections.map((s, i) => (
          <InspectorContext key={s.id} value={storeOf(s.id)}>
            <Section
              section={s}
              repeated={lesson.sections.slice(0, i).some((x) => x.labId === s.labId)}
              onVisible={onSectionVisible}
            >
              {s.labId && !wide && (
                <details className="rounded-xl border border-line px-4 py-2">
                  <summary className="min-h-9 py-1.5 font-semibold">
                    Inspect the math, tensors and code
                  </summary>
                  <div className="pb-3">
                    <Suspense fallback={<Loading />}>
                      <SectionInspector section={s} store={storeOf(s.id)} />
                    </Suspense>
                  </div>
                </details>
              )}
            </Section>
          </InspectorContext>
        ))}

        <section id="check" aria-labelledby="check-title" className="mt-16">
          <h2 id="check-title" className="mb-4 text-xl">
            Check your understanding
          </h2>
          {lesson.checks.map((c) => (
            <KnowledgeCheck key={c.id} check={c} />
          ))}
        </section>

        {lesson.references && (
          <section aria-labelledby="refs-title" className="mt-10">
            <h2 id="refs-title" className="mb-3 text-lg">
              Sources
            </h2>
            <ul className="max-w-[68ch] space-y-3">
              {lesson.references.map((r) => (
                <li key={r.url + r.note}>
                  <a href={r.url} target="_blank" rel="noreferrer" className={linkClass}>
                    {r.title}
                  </a>
                  <p className="text-sm text-muted">{r.note}</p>
                </li>
              ))}
            </ul>
          </section>
        )}

        <CompletionToggle slug={topic.slug} />
        <nav
          aria-label="Lessons"
          className="mt-10 grid gap-4 border-t border-line pt-6 sm:grid-cols-2"
        >
          {previous ? (
            <Link to={`/learn/${previous.slug}`} className="group rounded-md py-2">
              <span className="block text-sm text-muted">Previous lesson</span>
              <span className="text-lg font-semibold group-hover:underline">{previous.title}</span>
            </Link>
          ) : (
            <span />
          )}
          {next && (
            <Link to={`/learn/${next.slug}`} className="group rounded-md py-2 sm:text-right">
              <span className="block text-sm text-muted">Next lesson</span>
              <span className="text-lg font-semibold group-hover:underline">{next.title}</span>
            </Link>
          )}
        </nav>
      </article>

      {wide && inspected && inspectedStore && (
        <aside aria-label="Inspector">
          <div className="sticky top-20 max-h-[calc(100dvh-6rem)] overflow-y-auto pr-1 pb-6">
            <Suspense fallback={<Loading />}>
              <SectionInspector section={inspected} store={inspectedStore} />
            </Suspense>
          </div>
        </aside>
      )}
    </Page>
  );
}

const TopicLinks = ({ title, topics: list }: { title: string; topics: Topic[] }) =>
  list.length > 0 && (
    <div>
      <p className="mb-1 font-semibold">{title}</p>
      <ul>
        {list.map((t) => (
          <li key={t.slug}>
            <Link to={topicHref(t)} className="block py-1 text-muted hover:text-text">
              {t.title}
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );

function Section({
  section: s,
  repeated,
  onVisible,
  children,
}: {
  section: LessonSection;
  /** The lab already appeared earlier in the lesson, so it starts closed to keep the page readable. */
  repeated: boolean;
  onVisible: (s: LessonSection) => void;
  children?: ReactNode;
}) {
  const ref = useRef<HTMLElement>(null);
  const [showLab, setShowLab] = useState(!repeated);
  useEffect(() => {
    if (!ref.current || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(([e]) => e?.isIntersecting && onVisible(s), {
      rootMargin: '-30% 0px -60% 0px',
    });
    io.observe(ref.current);
    return () => io.disconnect();
  }, [s, onVisible]);
  return (
    <section ref={ref} id={s.id} aria-labelledby={`${s.id}-title`} className="mt-14 space-y-6">
      <h2 id={`${s.id}-title`} className="text-xl">
        {s.title}
      </h2>
      <Prose>{s.body}</Prose>
      {s.equations?.map((e) => (
        <div key={e.id} className="border-l-2 border-line pl-5">
          <EquationBlock equation={e} />
        </div>
      ))}
      {s.labId && !showLab && (
        <Button size="md" onClick={() => setShowLab(true)}>
          Open the lab set up for this step
        </Button>
      )}
      {s.labId && showLab && (
        <Suspense fallback={<Loading tall label="Loading the lab" />}>
          <LabHost labId={s.labId} initial={s.labConfig} />
        </Suspense>
      )}
      {s.tryThis && (
        <div className="flex max-w-[68ch] gap-3 rounded-md bg-raised p-4">
          <FlaskConical size={20} className="mt-1 shrink-0 text-muted" aria-hidden />
          <div>
            <p className="font-semibold">Try this</p>
            <Prose>{s.tryThis}</Prose>
          </div>
        </div>
      )}
      {children}
      {s.advanced && (
        <details className="max-w-[72ch] rounded-md border border-line px-4 py-2">
          <summary className="min-h-9 py-1.5 font-semibold">Go deeper</summary>
          <div className="py-3">
            <Prose>{s.advanced}</Prose>
          </div>
        </details>
      )}
    </section>
  );
}

function CompletionToggle({ slug }: { slug: string }) {
  const done = useStored(progressStore).completed.includes(slug);
  return (
    <Button
      className="mt-10"
      size="md"
      variant={done ? 'secondary' : 'primary'}
      aria-pressed={done}
      onClick={() => setCompleted(slug, !done)}
    >
      {done && <Check size={18} aria-hidden />}
      {done ? 'Completed' : 'Mark as complete'}
    </Button>
  );
}
