import type { AnyLab } from './types';

const modules = import.meta.glob<{ lab: AnyLab }>('./**/*.lab.tsx');
const loaders = new Map(
  Object.entries(modules).map(([path, load]) => [
    path.split('/').pop()?.replace('.lab.tsx', '') ?? '',
    load,
  ]),
);
export const labIds = [...loaders.keys()];

const cache = new Map<string, Promise<AnyLab>>();
/** Cached so the promise is stable across renders and safe to pass to React's use(). */
export function loadLab(id: string): Promise<AnyLab> {
  const cached = cache.get(id);
  if (cached) return cached;
  const load = loaders.get(id);
  const promise = load
    ? load().then((m) => m.lab)
    : Promise.reject(new Error(`There is no lab with the id "${id}".`));
  cache.set(id, promise);
  return promise;
}
