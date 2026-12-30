import { createStored } from './storage';

export type Theme = 'dark' | 'light';
export const themeStore = createStored<Theme>({
  key: 'theme',
  version: 1,
  fallback: 'dark',
  parse: (d) => (d === 'dark' || d === 'light' ? d : undefined),
});

const isRecord = (d: unknown): d is Record<string, unknown> => typeof d === 'object' && d !== null;
const strings = (d: unknown): string[] | undefined =>
  Array.isArray(d) && d.every((x) => typeof x === 'string') ? d : undefined;

export interface Progress {
  /** Topic slugs, most recent first. */
  recent: string[];
  completed: string[];
}
const emptyProgress: Progress = { recent: [], completed: [] };

export const progressStore = createStored<Progress>({
  key: 'progress',
  version: 1,
  fallback: emptyProgress,
  parse: (d) => {
    if (!isRecord(d)) return undefined;
    const recent = strings(d.recent);
    const completed = strings(d.completed);
    return recent && completed ? { recent, completed } : undefined;
  },
});

export const markViewed = (slug: string) =>
  progressStore.set((p) =>
    p.recent[0] === slug
      ? p
      : { ...p, recent: [slug, ...p.recent.filter((s) => s !== slug)].slice(0, 8) },
  );
export const setCompleted = (slug: string, done: boolean) =>
  progressStore.set((p) => ({
    ...p,
    completed: done ? [...new Set([...p.completed, slug])] : p.completed.filter((s) => s !== slug),
  }));

export interface SavedExperiment {
  id: string;
  labId: string;
  name: string;
  savedAt: string;
  config: Record<string, unknown>;
}

export const experimentStore = createStored<SavedExperiment[]>({
  key: 'experiments',
  version: 1,
  fallback: [],
  parse: (d) =>
    Array.isArray(d)
      ? d.filter(
          (e): e is SavedExperiment =>
            isRecord(e) &&
            typeof e.id === 'string' &&
            typeof e.labId === 'string' &&
            typeof e.name === 'string' &&
            typeof e.savedAt === 'string' &&
            isRecord(e.config),
        )
      : undefined,
});

export function clearProgress() {
  progressStore.set(emptyProgress);
  experimentStore.set([]);
}
