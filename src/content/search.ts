import type { Category, Difficulty, Topic } from './types';

export interface TopicFilter {
  query?: string;
  category?: Category | '';
  difficulty?: Difficulty | '';
  kind?: 'lesson' | 'playground' | '';
}

const normalize = (s: string) =>
  s
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();

/**
 * Filters and ranks topics. Every word of the query must appear in the title, an alias or the summary.
 * Title matches come first; otherwise curriculum order is kept.
 */
export function searchTopics(topics: readonly Topic[], f: TopicFilter): Topic[] {
  const words = normalize(f.query ?? '')
    .split(' ')
    .filter(Boolean);
  return topics
    .filter(
      (t) =>
        (!f.category || t.category === f.category) &&
        (!f.difficulty || t.difficulty === f.difficulty) &&
        (f.kind !== 'lesson' || t.minutes !== undefined) &&
        (f.kind !== 'playground' || t.playground !== undefined),
    )
    .map((t) => {
      const title = normalize(t.title);
      const all = `${title} ${normalize(t.aliases.join(' '))} ${normalize(t.summary)}`;
      if (!words.every((w) => all.includes(w))) return { t, score: 0 };
      return { t, score: words.every((w) => title.includes(w)) ? 2 : 1 };
    })
    .filter((x) => x.score > 0)
    .sort((a, b) => b.score - a.score)
    .map((x) => x.t);
}
