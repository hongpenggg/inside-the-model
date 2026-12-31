import { describe, expect, it } from 'vitest';
import { getTopic, learningPaths } from '.';

describe('learning paths', () => {
  it('has the six paths of the brief, with unique slugs', () => {
    expect(learningPaths).toHaveLength(6);
    expect(new Set(learningPaths.map((p) => p.slug)).size).toBe(6);
  });
  it.each(learningPaths.map((p) => [p.slug, p] as const))(
    '%s teaches lessons in prerequisite order',
    (_, path) => {
      expect(new Set(path.topics).size).toBe(path.topics.length);
      const known = new Set(path.assumesTopics);
      for (const slug of known) expect(getTopic(slug), slug).toBeDefined();
      for (const slug of path.topics) {
        const topic = getTopic(slug);
        expect(topic?.minutes, `${slug} is not a lesson`).toBeGreaterThan(0);
        expect(
          topic!.prerequisites.filter((p) => !known.has(p)),
          `${slug} comes before what it needs`,
        ).toEqual([]);
        known.add(slug);
      }
    },
  );
});
