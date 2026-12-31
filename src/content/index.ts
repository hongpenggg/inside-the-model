import { playgrounds } from './playgrounds';
import type { Concept, LearningPath, LessonDefinition, Topic } from './types';

const topicModules = import.meta.glob<{ topics: Topic[] }>('./catalog/*.ts', { eager: true });
const conceptModules = import.meta.glob<{ concepts: Concept[] }>('./concepts/*.ts', {
  eager: true,
});
const pathModules = import.meta.glob<{ paths: LearningPath[] }>('./paths.ts', { eager: true });
const lessonModules = import.meta.glob<{ lesson: LessonDefinition }>('./lessons/**/*.ts');

/** File names are number-prefixed (01-foundations.ts), so this is curriculum order. */
export const topics: Topic[] = Object.keys(topicModules)
  .sort()
  .flatMap((k) => topicModules[k]?.topics ?? []);
export const concepts: Concept[] = Object.keys(conceptModules)
  .sort()
  .flatMap((k) => conceptModules[k]?.concepts ?? []);
export const learningPaths: LearningPath[] = Object.values(pathModules).flatMap((m) => m.paths);

const topicBySlug = new Map(topics.map((t) => [t.slug, t]));
const conceptBySlug = new Map(concepts.map((c) => [c.slug, c]));
export const getTopic = (slug: string) => topicBySlug.get(slug);
export const getConcept = (slug: string) => conceptBySlug.get(slug);
export const getPath = (slug: string) => learningPaths.find((p) => p.slug === slug);

export const isPresent = <T>(x: T | undefined): x is T => x !== undefined;

export { playgrounds };
export const playgroundHref = (p: { path: string; labId?: string }) => {
  const labs = playgrounds.find((x) => x.path === p.path)?.labs ?? [];
  return p.labId && labs[0]?.id !== p.labId ? `${p.path}?lab=${p.labId}` : p.path;
};

/** Where a topic should link: its lesson when there is one, otherwise its playground. */
export const topicHref = (t: Topic) =>
  t.minutes === undefined && t.playground ? playgroundHref(t.playground) : `/learn/${t.slug}`;

const baseName = (path: string) => path.split('/').pop()?.replace(/\.ts$/, '') ?? '';
const lessonLoaders = new Map(
  Object.entries(lessonModules).map(([path, load]) => [baseName(path), load]),
);
export const lessonSlugs = [...lessonLoaders.keys()];

const lessonCache = new Map<string, Promise<LessonDefinition>>();
/** Cached so the promise is stable across renders and safe to pass to React's use(). */
export function loadLesson(slug: string): Promise<LessonDefinition> | undefined {
  const cached = lessonCache.get(slug);
  if (cached) return cached;
  const load = lessonLoaders.get(slug);
  if (!load) return undefined;
  const promise = load().then((m) => m.lesson);
  lessonCache.set(slug, promise);
  return promise;
}
