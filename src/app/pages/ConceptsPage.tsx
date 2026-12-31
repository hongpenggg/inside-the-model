import { useMemo } from 'react';
import { useSearchParams } from 'react-router';
import { Segmented, Select, TextInput } from '@/components/controls';
import { ConceptList } from '@/components/graph/ConceptList';
import { ConceptSummary } from '@/components/graph/ConceptSummary';
import { GraphCanvas } from '@/components/graph/GraphCanvas';
import { graphView, groups, type Scope } from '@/components/graph/views';
import { Button } from '@/components/ui/Button';
import { concepts, getConcept } from '@/content';
import { useMediaQuery } from '@/lib/hooks';
import { Page, PageHeader, useTitle } from '../page';

const normalize = (s: string) =>
  s
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();
/** Every word must appear in the title; titles that start with the query come first. */
const search = (query: string) => {
  const words = normalize(query).split(' ');
  return concepts
    .filter((c) => words.every((w) => normalize(c.title).includes(w)))
    .sort(
      (a, b) =>
        Number(normalize(b.title).startsWith(words[0]!)) -
        Number(normalize(a.title).startsWith(words[0]!)),
    );
};

const HELP: Record<Scope, string> = {
  near: 'What the selected concept needs, and what it leads to.',
  before: 'Everything you need before the selected concept, earliest on the left.',
  map: 'Every concept, earliest on the left, one band per category.',
};

/** View, selection, scope and filters live in the URL, so any state can be linked to. */
export function ConceptsPage() {
  useTitle('Concepts');
  const [params, setParams] = useSearchParams();
  const narrow = useMediaQuery('(max-width: 767px)');
  const view = params.get('view') === 'list' || (narrow && !params.has('view')) ? 'list' : 'graph';
  const asked = params.get('scope');
  const scope: Scope = asked === 'before' || asked === 'map' ? asked : 'near';
  const selected = getConcept(params.get('focus') ?? '') ?? getConcept('attention') ?? concepts[0]!;
  const group = groups.includes(params.get('group') ?? '') ? params.get('group')! : '';
  const query = params.get('q') ?? '';

  const withParams = (changes: Record<string, string>) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(changes)) {
      if (v) next.set(k, v);
      else next.delete(k);
    }
    return next;
  };
  const update = (changes: Record<string, string>, replace = true) =>
    setParams(withParams(changes), { replace, preventScrollReset: true, flushSync: true });
  const href = (changes: Record<string, string>) => `/concepts?${withParams(changes)}`;

  const graph = useMemo(
    () => graphView(selected.slug, scope, group),
    [selected.slug, scope, group],
  );
  const matches = normalize(query) ? search(query) : undefined;
  const listed = (matches ?? concepts).filter((c) => !group || c.group === group);

  return (
    <Page>
      <PageHeader title="Concepts">
        <p>
          {concepts.length} ideas, what each one needs first and where it leads. Read it as a graph
          or as a list.
        </p>
      </PageHeader>
      <div className="mb-6 flex flex-wrap items-end gap-x-6 gap-y-4">
        <Segmented
          label="View"
          value={view}
          options={[
            { value: 'graph', label: 'Graph' },
            { value: 'list', label: 'List' },
          ]}
          onChange={(v) => update({ view: v })}
        />
        {view === 'graph' && (
          <Segmented
            label="Show"
            value={scope}
            options={[
              { value: 'near', label: 'Neighbours' },
              { value: 'before', label: 'All needed first' },
              { value: 'map', label: 'Whole map' },
            ]}
            onChange={(v) => update({ scope: v === 'near' ? '' : v })}
          />
        )}
        <div className="w-full sm:w-64">
          <TextInput
            label="Search concepts"
            value={query}
            onChange={(v) => update({ q: v })}
            maxLength={60}
          />
        </div>
        {(view === 'list' || scope === 'map') && (
          <div className="w-full sm:w-64">
            <Select
              label="Category"
              value={group}
              options={[
                { value: '', label: 'All categories' },
                ...groups.map((g) => ({ value: g, label: g })),
              ]}
              onChange={(v) => update({ group: v })}
            />
          </div>
        )}
      </div>

      {view === 'graph' && matches && (
        <div className="mb-6">
          <p role="status" className="mb-2 text-sm text-muted">
            {matches.length === 0
              ? 'No concept has that name.'
              : `${matches.length} found. Choose one to show it.`}
          </p>
          <ul className="flex flex-wrap gap-2">
            {matches.slice(0, 12).map((c) => (
              <li key={c.slug}>
                <Button onClick={() => update({ focus: c.slug, q: '' }, false)}>{c.title}</Button>
              </li>
            ))}
          </ul>
        </div>
      )}

      {view === 'list' ? (
        <>
          <p role="status" className="mb-6 text-sm text-muted">
            {listed.length === concepts.length
              ? `${concepts.length} concepts`
              : `${listed.length} of ${concepts.length} concepts`}
          </p>
          {listed.length === 0 ? (
            <Button onClick={() => update({ q: '', group: '' })}>Clear search and category</Button>
          ) : (
            <ConceptList
              concepts={listed}
              graphHref={(slug) => href({ view: 'graph', focus: slug, q: '' })}
            />
          )}
        </>
      ) : (
        <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_20rem]">
          <div className="min-w-0">
            <p className="text-sm text-muted">{HELP[scope]}</p>
            <GraphCanvas
              key={`${scope} ${group}`}
              label={`Concept graph around ${selected.title}`}
              selected={selected.slug}
              onSelect={(slug) => update({ focus: slug }, false)}
              {...graph}
            />
            <p className="mt-3 text-sm text-muted">
              A solid arrow points from a prerequisite to what builds on it. A dashed line joins
              related concepts and is shown for the selection only.
              {scope !== 'near' && ' Arrows already implied by a longer chain are left out.'} Select
              with a click or Space; open with Enter or a double click. Arrow keys move between
              concepts.
            </p>
          </div>
          <ConceptSummary concept={selected} href={(slug) => href({ focus: slug })} />
        </div>
      )}
    </Page>
  );
}
