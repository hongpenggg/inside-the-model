/**
 * Layout and queries for a prerequisite graph. Pure and deterministic: the same nodes in the same
 * order always give the same picture.
 */
export interface GraphNode {
  id: string;
  /** Lane in the layout. Lanes appear in the order their first node does. */
  group: string;
  prerequisites: readonly string[];
  related: readonly string[];
}

export interface Edge {
  from: string;
  to: string;
}

export interface Position {
  x: number;
  y: number;
  /** Column: 0 has no prerequisites. */
  layer: number;
}

export interface Lane {
  group: string;
  y: number;
  height: number;
}

export interface Layout {
  positions: Map<string, Position>;
  lanes: Lane[];
  width: number;
  height: number;
}

/**
 * Prerequisites of every node, without unknown ids, repeats, self links or the links that would close
 * a cycle, so that everything downstream can assume an acyclic graph.
 */
export function acyclicPrerequisites(nodes: readonly GraphNode[]): Map<string, string[]> {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const out = new Map<string, string[]>();
  const open = new Set<string>();
  const visit = (id: string) => {
    if (out.has(id) || open.has(id)) return;
    open.add(id);
    const kept: string[] = [];
    for (const p of new Set(byId.get(id)?.prerequisites)) {
      if (!byId.has(p) || open.has(p)) continue;
      visit(p);
      kept.push(p);
    }
    open.delete(id);
    out.set(id, kept);
  };
  nodes.forEach((n) => visit(n.id));
  return out;
}

/** Length of the longest prerequisite chain below each node. */
export function layerNodes(nodes: readonly GraphNode[]): Map<string, number> {
  const prerequisites = acyclicPrerequisites(nodes);
  const layers = new Map<string, number>();
  const depth = (id: string): number => {
    const known = layers.get(id);
    if (known !== undefined) return known;
    const d = Math.max(-1, ...(prerequisites.get(id) ?? []).map(depth)) + 1;
    layers.set(id, d);
    return d;
  };
  nodes.forEach((n) => depth(n.id));
  return layers;
}

/** Everything that has to be understood before `id`, directly or through a chain. */
export function ancestorsOf(nodes: readonly GraphNode[], id: string): Set<string> {
  const prerequisites = acyclicPrerequisites(nodes);
  const seen = new Set<string>();
  const visit = (s: string) => {
    for (const p of prerequisites.get(s) ?? []) {
      if (seen.has(p)) continue;
      seen.add(p);
      visit(p);
    }
  };
  visit(id);
  return seen;
}

/** Nodes that list `id` as a direct prerequisite, in input order. */
export const unlockedBy = (nodes: readonly GraphNode[], id: string): string[] =>
  nodes.filter((n) => n.id !== id && n.prerequisites.includes(id)).map((n) => n.id);

/** Related is undirected: a link declared on either side counts for both. */
export function relatedTo(nodes: readonly GraphNode[], id: string): string[] {
  const own = new Set(nodes.find((n) => n.id === id)?.related);
  return nodes
    .filter((n) => n.id !== id && (own.has(n.id) || n.related.includes(id)))
    .map((n) => n.id);
}

/** Prerequisite edges with those already implied by a longer chain removed. */
export function reducedEdges(nodes: readonly GraphNode[]): Edge[] {
  const prerequisites = acyclicPrerequisites(nodes);
  const memo = new Map<string, Set<string>>();
  const ancestors = (id: string): Set<string> => {
    let set = memo.get(id);
    if (!set) {
      set = new Set();
      memo.set(id, set);
      for (const p of prerequisites.get(id) ?? []) {
        set.add(p);
        for (const a of ancestors(p)) set.add(a);
      }
    }
    return set;
  };
  return nodes.flatMap((n) => {
    const direct = prerequisites.get(n.id) ?? [];
    return direct
      .filter((p) => !direct.some((q) => q !== p && ancestors(q).has(p)))
      .map((p) => ({ from: p, to: n.id }));
  });
}

export interface LayoutOptions {
  nodeWidth?: number;
  nodeHeight?: number;
  gapX?: number;
  gapY?: number;
  /** Extra space above each lane, where its name goes. */
  laneHeader?: number;
  /** Stack nodes of different groups in separate horizontal bands. */
  lanes?: boolean;
  /** Barycentre passes to reduce edge crossings. */
  sweeps?: number;
}

export const NODE = { width: 190, height: 48 };

const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

/**
 * Columns are prerequisite depth and, optionally, rows are grouped into one lane per group. Inside a
 * lane each node takes a slot in its column, so two nodes can never overlap.
 */
export function layoutGraph(nodes: readonly GraphNode[], o: LayoutOptions = {}): Layout {
  const {
    nodeWidth = NODE.width,
    nodeHeight = NODE.height,
    gapX = 56,
    gapY = 12,
    laneHeader = 34,
    lanes: useLanes = true,
    sweeps = 6,
  } = o;
  const layers = layerNodes(nodes);
  const prerequisites = acyclicPrerequisites(nodes);
  const dependents = new Map<string, string[]>(nodes.map((n) => [n.id, []]));
  prerequisites.forEach((list, id) => list.forEach((p) => dependents.get(p)?.push(id)));

  const groupOf = (n: GraphNode) => (useLanes ? n.group : '');
  const groups = [...new Set(nodes.map(groupOf))];
  const columns = Math.max(0, ...layers.values()) + 1;
  /** cells[lane][column] holds node ids, top to bottom. */
  const cells = groups.map((g) =>
    Array.from({ length: columns }, (_, layer) =>
      nodes.filter((n) => groupOf(n) === g && layers.get(n.id) === layer).map((n) => n.id),
    ),
  );

  const row = nodeHeight + gapY;
  const slots = cells.map((lane) => Math.max(1, ...lane.map((c) => c.length)));
  const lanes: Lane[] = [];
  let top = 0;
  groups.forEach((group, i) => {
    const height = (useLanes ? laneHeader : 0) + (slots[i] ?? 1) * row;
    lanes.push({ group, y: top, height });
    top += height;
  });

  const ys = new Map<string, number>();
  const place = (
    lane: number,
    ids: readonly string[],
    slotOf: (id: string, i: number) => number,
  ) => {
    const first = (lanes[lane]?.y ?? 0) + (useLanes ? laneHeader : 0);
    let previous = -1;
    ids.forEach((id, i) => {
      // Keep the order, stay as close to the wanted slot as the remaining nodes allow.
      const max = (slots[lane] ?? 1) - (ids.length - i);
      const slot = Math.min(max, Math.max(previous + 1, Math.round(slotOf(id, i))));
      previous = slot;
      ys.set(id, first + slot * row);
    });
  };
  cells.forEach((lane, l) => lane.forEach((ids) => place(l, ids, (_, i) => i)));

  for (let s = 0; s < sweeps; s++) {
    const forward = s % 2 === 0;
    const links = forward ? prerequisites : dependents;
    for (let k = 0; k < columns; k++) {
      const c = forward ? k : columns - 1 - k;
      cells.forEach((lane, l) => {
        const first = (lanes[l]?.y ?? 0) + (useLanes ? laneHeader : 0);
        const wanted = new Map(
          (lane[c] ?? []).map((id) => {
            const near = (links.get(id) ?? []).map((x) => ys.get(x) ?? 0);
            return [id, near.length > 0 ? mean(near) : (ys.get(id) ?? first)] as const;
          }),
        );
        const sorted = [...(lane[c] ?? [])].sort((a, b) => wanted.get(a)! - wanted.get(b)!);
        lane[c] = sorted;
        place(l, sorted, (id) => (wanted.get(id)! - first) / row);
      });
    }
  }

  const positions = new Map<string, Position>(
    nodes.map((n) => {
      const layer = layers.get(n.id) ?? 0;
      return [n.id, { x: layer * (nodeWidth + gapX), y: ys.get(n.id) ?? 0, layer }];
    }),
  );
  return {
    positions,
    lanes: useLanes ? lanes : [],
    width: nodes.length ? columns * (nodeWidth + gapX) - gapX : 0,
    height: nodes.length ? top : 0,
  };
}

export interface Neighbourhood extends Layout {
  before: string[];
  after: string[];
  related: string[];
}

/** One node in the middle column, direct prerequisites to its left, what it unlocks to its right. */
export function layoutNeighbourhood(
  nodes: readonly GraphNode[],
  id: string,
  { nodeWidth = NODE.width, nodeHeight = NODE.height, gapX = 64, gapY = 12, header = 34 } = {},
): Neighbourhood {
  const before = acyclicPrerequisites(nodes).get(id) ?? [];
  const after = unlockedBy(nodes, id).filter((x) => !before.includes(x));
  const related = relatedTo(nodes, id).filter((x) => !before.includes(x) && !after.includes(x));
  const row = nodeHeight + gapY;
  const column = nodeWidth + gapX;
  const centre = Math.max(0, Math.floor((Math.max(before.length, after.length) - 1) / 2));
  const positions = new Map<string, Position>();
  const put = (x: string, layer: number, slot: number, extra = 0) =>
    positions.set(x, { x: layer * column, y: header + slot * row + extra, layer });
  before.forEach((x, i) => put(x, 0, i));
  after.forEach((x, i) => put(x, 2, i));
  put(id, 1, centre);
  // The gap leaves room for the "Related" heading.
  related.forEach((x, i) => put(x, 1, centre + 1 + i, header));
  const bottom = Math.max(...[...positions.values()].map((p) => p.y + nodeHeight));
  return {
    before,
    after,
    related,
    positions,
    lanes: [],
    width: 3 * column - gapX,
    height: bottom + gapY,
  };
}

/**
 * The node, its whole chain of prerequisites, what it directly unlocks and its related nodes, layered
 * by depth. Related nodes that are not already there go below the node, in its column.
 */
export function layoutAncestry(nodes: readonly GraphNode[], id: string): Layout {
  const keep = new Set([id, ...ancestorsOf(nodes, id), ...unlockedBy(nodes, id)]);
  const core = layoutGraph(
    nodes.filter((n) => keep.has(n.id)),
    { lanes: false, gapX: 64 },
  );
  const self = core.positions.get(id);
  if (!self) return core;
  const extra = relatedTo(nodes, id).filter((x) => !keep.has(x));
  let y = Math.max(
    ...[...core.positions.values()].filter((p) => p.layer === self.layer).map((p) => p.y),
  );
  for (const x of extra) {
    y += NODE.height + 12;
    core.positions.set(x, { x: self.x, y, layer: self.layer });
  }
  return { ...core, height: Math.max(core.height, y + NODE.height + 12) };
}

/** Number of pairs of edges between the same two columns that cross. */
export function countCrossings(edges: readonly Edge[], positions: Map<string, Position>): number {
  const segments = edges.flatMap((e) => {
    const a = positions.get(e.from);
    const b = positions.get(e.to);
    return a && b ? [{ a, b }] : [];
  });
  let n = 0;
  segments.forEach((s, i) =>
    segments.slice(i + 1).forEach((t) => {
      if (s.a.layer === t.a.layer && s.b.layer === t.b.layer) {
        if ((s.a.y - t.a.y) * (s.b.y - t.b.y) < 0) n++;
      }
    }),
  );
  return n;
}

export type Direction = 'left' | 'right' | 'up' | 'down';

/** The node an arrow key should move to: the nearest one that lies in that direction. */
export function neighbourInDirection(
  positions: Map<string, Position>,
  id: string,
  direction: Direction,
): string | undefined {
  const from = positions.get(id);
  if (!from) return undefined;
  const horizontal = direction === 'left' || direction === 'right';
  const sign = direction === 'right' || direction === 'down' ? 1 : -1;
  let best: string | undefined;
  let bestCost = Infinity;
  positions.forEach((p, other) => {
    const along = sign * (horizontal ? p.x - from.x : p.y - from.y);
    const across = Math.abs(horizontal ? p.y - from.y : p.x - from.x);
    if (along <= 0) return;
    // Up and down stay in the column when they can; left and right prefer the next column.
    const cost = horizontal ? along * 4 + across : along + across * 8;
    if (cost < bestCost) {
      best = other;
      bestCost = cost;
    }
  });
  return best;
}

/** At most two lines of at most `max` characters; a longer label ends in an ellipsis. */
export function wrapLabel(text: string, max = 23): string[] {
  const lines: string[] = [];
  for (const word of text.split(' ')) {
    const last = lines[lines.length - 1];
    if (last !== undefined && last.length + 1 + word.length <= max) {
      lines[lines.length - 1] = `${last} ${word}`;
    } else lines.push(word);
  }
  const clip = (s: string) => (s.length > max ? `${s.slice(0, max - 1)}…` : s);
  const [first = '', ...rest] = lines;
  return rest.length === 0 ? [clip(first)] : [clip(first), clip(rest.join(' '))];
}
