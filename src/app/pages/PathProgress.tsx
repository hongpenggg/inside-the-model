import { getTopic, isPresent } from '@/content';
import type { LearningPath } from '@/content/types';

/** A path's lessons with what is done, what is next and how long it takes, from the lessons' minutes. */
export function pathProgress(path: LearningPath, completed: readonly string[]) {
  const list = path.topics.map(getTopic).filter(isPresent);
  const done = list.filter((t) => completed.includes(t.slug));
  const sum = (ts: typeof list) => ts.reduce((n, t) => n + (t.minutes ?? 0), 0);
  return {
    list,
    done: done.length,
    next: list.find((t) => !completed.includes(t.slug)),
    minutes: sum(list),
    remaining: sum(list) - sum(done),
  };
}

export const duration = (minutes: number) => {
  if (minutes < 60) return `${minutes} min`;
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  return m === 0 ? `${h} h` : `${h} h ${m} min`;
};

export const ProgressBar = ({
  label,
  value,
  max,
}: {
  label: string;
  value: number;
  max: number;
}) => (
  <progress
    aria-label={label}
    value={value}
    max={max}
    className="h-2 w-full overflow-hidden rounded-full [&::-moz-progress-bar]:bg-text [&::-webkit-progress-bar]:bg-line [&::-webkit-progress-value]:bg-text"
  />
);
