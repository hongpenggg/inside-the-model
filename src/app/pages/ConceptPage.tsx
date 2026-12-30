import { Link, useParams } from 'react-router';
import { GraphCanvas } from '@/components/graph/GraphCanvas';
import { graphView, links } from '@/components/graph/views';
import { TopicRow } from '@/components/lesson/TopicList';
import { Prose } from '@/components/ui/Prose';
import { getConcept, getTopic, isPresent } from '@/content';
import type { Concept } from '@/content/types';
import { Page, PageHeader, useTitle } from '../page';
import { NotFoundPage } from './ErrorPages';

export function ConceptPage() {
  const concept = getConcept(useParams().conceptSlug ?? '');
  useTitle(concept?.title);
  if (!concept) return <NotFoundPage />;
  const topics = concept.topics.map(getTopic).filter(isPresent);
  const { prerequisites, unlocks, related } = links(concept.slug);
  return (
    <Page>
      <PageHeader title={concept.title} />
      <Prose className="text-lg">{concept.definition}</Prose>
      <div className="mt-12 grid max-w-5xl gap-10 md:grid-cols-3">
        <ConceptLinks
          title="Know this first"
          list={prerequisites}
          empty="Nothing. This is a starting point."
        />
        <ConceptLinks title="Leads to" list={unlocks} empty="Nothing further on this site." />
        <ConceptLinks title="Related" list={related} empty="No related concepts." />
      </div>
      {prerequisites.length + unlocks.length + related.length > 0 && (
        <figure className="mt-12 hidden max-w-5xl md:block">
          <GraphCanvas
            key={concept.slug}
            label={`${concept.title} and its neighbours`}
            selected={concept.slug}
            minInitialScale={0.85}
            {...graphView(concept.slug, 'near')}
          />
          <figcaption className="mt-2 flex flex-wrap justify-between gap-x-6 text-sm text-muted">
            <span>Solid arrows are prerequisites; dashed lines are related concepts.</span>
            <Link to={`/concepts?focus=${concept.slug}`} className="underline underline-offset-4">
              Explore from here
            </Link>
          </figcaption>
        </figure>
      )}
      {topics.length > 0 && (
        <section className="mt-14">
          <h2 className="mb-4 text-xl">Learn it here</h2>
          <ul>
            {topics.map((t) => (
              <TopicRow key={t.slug} topic={t} />
            ))}
          </ul>
        </section>
      )}
    </Page>
  );
}

const ConceptLinks = ({
  title,
  list,
  empty,
}: {
  title: string;
  list: Concept[];
  empty: string;
}) => (
  <section>
    <h2 className="mb-2 text-lg">{title}</h2>
    {list.length === 0 && <p className="border-t border-line py-2.5 text-muted">{empty}</p>}
    <ul>
      {list.map((c) => (
        <li key={c.slug} className="border-t border-line">
          <Link to={`/concepts/${c.slug}`} className="flex min-h-11 items-center hover:underline">
            {c.title}
          </Link>
        </li>
      ))}
    </ul>
  </section>
);
