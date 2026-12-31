import { concepts, getConcept } from '@/content';
import type { Concept } from '@/content/types';
import {
  acyclicPrerequisites,
  layoutAncestry,
  layoutGraph,
  layoutNeighbourhood,
  NODE,
  reducedEdges,
  relatedTo,
  unlockedBy,
  type GraphNode,
} from '@/lib/graph';
import type { CanvasEdge, GraphCanvasProps } from './GraphCanvas';

export type Scope = 'near' | 'before' | 'map';

export const graphNodes: GraphNode[] = concepts.map((c) => ({
  id: c.slug,
  group: c.group,
  prerequisites: c.prerequisites,
  related: c.related,
}));
/** Categories in curriculum order. */
export const groups = [...new Set(concepts.map((c) => c.group))];

export const links = (slug: string) => {
  const prerequisites = acyclicPrerequisites(graphNodes).get(slug) ?? [];
  const list = (ids: string[]) => ids.map(getConcept).filter((c): c is Concept => c !== undefined);
  const unlocks = unlockedBy(graphNodes, slug);
  // A concept already listed as needed or unlocked is not repeated as merely related.
  const listed = new Set([...prerequisites, ...unlocks]);
  return {
    prerequisites: list(prerequisites),
    unlocks: list(unlocks),
    related: list(relatedTo(graphNodes, slug).filter((id) => !listed.has(id))),
  };
};

type View = Pick<
  GraphCanvasProps,
  'nodes' | 'edges' | 'positions' | 'width' | 'height' | 'lanes' | 'headings'
>;

/** Everything the canvas needs for one scope around one concept. */
export function graphView(selected: string, scope: Scope, group = ''): View {
  const direct = acyclicPrerequisites(graphNodes);
  const needs = new Set(direct.get(selected));
  const unlocks = new Set(unlockedBy(graphNodes, selected));
  const related = relatedTo(graphNodes, selected);

  const node = (id: string) => {
    const c = getConcept(id)!;
    const relation = needs.has(id)
      ? 'needed first'
      : unlocks.has(id)
        ? 'builds on the selection'
        : related.includes(id)
          ? 'related'
          : '';
    return {
      id,
      title: c.title,
      description: [c.group, id === selected ? 'selected' : relation].filter(Boolean).join(', '),
      near: relation !== '',
    };
  };
  const prerequisite = (from: string, to: string): CanvasEdge => ({
    from,
    to,
    kind: 'prerequisite',
    strong: from === selected || to === selected,
  });
  const relatedEdges = related.map((to): CanvasEdge => ({
    from: selected,
    to,
    kind: 'related',
    strong: false,
  }));

  if (scope === 'near') {
    const layout = layoutNeighbourhood(graphNodes, selected);
    const column = (i: number) => i * ((layout.width - NODE.width) / 2);
    const headings = [
      { x: column(0), y: 18, text: layout.before.length ? 'Needs first' : 'Needs nothing first' },
      {
        x: column(2),
        y: 18,
        text: layout.after.length ? 'Leads to' : 'Nothing builds on this yet',
      },
    ];
    const firstRelated = layout.positions.get(layout.related[0] ?? '');
    if (firstRelated) headings.push({ x: column(1), y: firstRelated.y - 12, text: 'Related' });
    return {
      nodes: [...layout.positions.keys()].map(node),
      edges: [
        ...layout.before.map((p) => prerequisite(p, selected)),
        ...layout.after.map((a) => prerequisite(selected, a)),
        ...relatedEdges.filter((e) => layout.related.includes(e.to)),
      ],
      positions: layout.positions,
      width: layout.width,
      height: layout.height,
      headings,
    };
  }

  const shown = group ? graphNodes.filter((n) => n.group === group) : graphNodes;
  const layout = scope === 'before' ? layoutAncestry(graphNodes, selected) : layoutGraph(shown);
  const inView = graphNodes.filter((n) => layout.positions.has(n.id));
  // Implied arrows are left out, except those that touch the selection.
  const reduced = reducedEdges(inView).filter((e) => e.from !== selected && e.to !== selected);
  const touching = inView.flatMap((n) =>
    (direct.get(n.id) ?? [])
      .filter((p) => (p === selected || n.id === selected) && layout.positions.has(p))
      .map((p) => ({ from: p, to: n.id })),
  );
  return {
    nodes: inView.map((n) => node(n.id)),
    edges: [
      ...[...reduced, ...touching].map((e) => prerequisite(e.from, e.to)),
      ...relatedEdges.filter((e) => layout.positions.has(selected) && layout.positions.has(e.to)),
    ],
    positions: layout.positions,
    width: layout.width,
    height: layout.height,
    lanes: layout.lanes,
  };
}
