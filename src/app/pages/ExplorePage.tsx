import { useSearchParams } from 'react-router';
import { Segmented, Select, TextInput } from '@/components/controls';
import { TopicRow } from '@/components/lesson/TopicList';
import { Button } from '@/components/ui/Button';
import { topics } from '@/content';
import { searchTopics } from '@/content/search';
import { CATEGORIES, type Category, type Difficulty } from '@/content/types';
import { Page, PageHeader, useTitle } from '../page';

/** Filters are kept in the URL, so a filtered list can be linked to and survives going back. */
export function ExplorePage() {
  useTitle('Explore');
  const [params, setParams] = useSearchParams();
  const get = (k: string) => params.get(k) ?? '';
  const update = (k: string, v: string) =>
    setParams(
      (p) => {
        if (v) p.set(k, v);
        else p.delete(k);
        return p;
      },
      // Synchronous, or fast typing overtakes the URL and loses letters.
      { replace: true, preventScrollReset: true, flushSync: true },
    );
  const results = searchTopics(topics, {
    query: get('q'),
    category: get('category') as Category | '',
    difficulty: get('difficulty') as Difficulty | '',
    kind: get('kind') as 'lesson' | 'playground' | '',
  });
  const present = CATEGORIES.filter((c) => topics.some((t) => t.category === c));
  return (
    <Page>
      <PageHeader title="Explore">
        <p>Every topic on the site, with what to know first.</p>
      </PageHeader>
      <form
        role="search"
        onSubmit={(e) => e.preventDefault()}
        className="mb-8 grid items-end gap-4 sm:grid-cols-2 lg:grid-cols-[minmax(0,1.4fr)_15rem_12rem_auto]"
      >
        <TextInput
          label="Search topics"
          value={get('q')}
          onChange={(v) => update('q', v)}
          maxLength={80}
        />
        <Select
          label="Category"
          value={get('category')}
          options={[
            { value: '', label: 'All categories' },
            ...present.map((c) => ({ value: c, label: c })),
          ]}
          onChange={(v) => update('category', v)}
        />
        <Select
          label="Difficulty"
          value={get('difficulty')}
          options={[
            { value: '', label: 'Any difficulty' },
            { value: 'foundation', label: 'Foundations' },
            { value: 'intermediate', label: 'Intermediate' },
            { value: 'advanced', label: 'Advanced' },
          ]}
          onChange={(v) => update('difficulty', v)}
        />
        <Segmented
          label="Type"
          value={get('kind')}
          options={[
            { value: '', label: 'All' },
            { value: 'lesson', label: 'Lessons' },
            { value: 'playground', label: 'Playgrounds' },
          ]}
          onChange={(v) => update('kind', v)}
        />
      </form>
      <p role="status" className="mb-6 text-sm text-muted">
        {results.length === topics.length
          ? `${topics.length} topics`
          : `${results.length} of ${topics.length} topics`}
      </p>
      {results.length === 0 ? (
        <div className="space-y-4 border-t border-line py-10">
          <p className="text-lg">No topics match these filters.</p>
          <Button onClick={() => setParams({}, { replace: true })}>Clear search and filters</Button>
        </div>
      ) : (
        present
          .map((c) => ({ c, list: results.filter((t) => t.category === c) }))
          .filter((g) => g.list.length > 0)
          .map(({ c, list }) => (
            <section key={c} className="mb-14" aria-label={c}>
              <h2 className="mb-4 text-xl">{c}</h2>
              <ul>
                {list.map((t) => (
                  <TopicRow key={t.slug} topic={t} />
                ))}
              </ul>
            </section>
          ))
      )}
    </Page>
  );
}
