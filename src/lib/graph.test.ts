import { describe, expect, it } from 'vitest';
import { concepts } from '@/content';
import {
  acyclicPrerequisites,
  ancestorsOf,
  countCrossings,
  layerNodes,
  layoutAncestry,
  layoutGraph,
  layoutNeighbourhood,
  neighbourInDirection,
  NODE,
  reducedEdges,
  relatedTo,
  unlockedBy,
  wrapLabel,
  type GraphNode,
  type Layout,
} from './graph';

const n = (id: string, prerequisites: string[] = [], group = 'g', related: string[] = []) => ({
  id,
  group,
  prerequisites,
  related,
});
// a -> b -> d, a -> c -> d, a -> d (implied), e related to d.
const diamond = [
  n('a'),
  n('b', ['a']),
  n('c', ['a'], 'h'),
  n('d', ['a', 'b', 'c']),
  n('e', [], 'h', ['d']),
];

const real: GraphNode[] = concepts.map((c) => ({ ...c, id: c.slug }));

function expectNoOverlap(layout: Layout) {
  const boxes = [...layout.positions];
  boxes.forEach(([a, p], i) =>
    boxes.slice(i + 1).forEach(([b, q]) => {
      const overlap = Math.abs(p.x - q.x) < NODE.width && Math.abs(p.y - q.y) < NODE.height;
      expect(overlap, `${a} overlaps ${b}`).toBe(false);
    }),
  );
  for (const p of layout.positions.values()) {
    expect(p.x).toBeGreaterThanOrEqual(0);
    expect(p.y).toBeGreaterThanOrEqual(0);
    expect(p.x + NODE.width).toBeLessThanOrEqual(layout.width);
    expect(p.y + NODE.height).toBeLessThanOrEqual(layout.height);
  }
}

describe('graph queries', () => {
  it('layers by the longest prerequisite chain', () => {
    expect(Object.fromEntries(layerNodes(diamond))).toEqual({ a: 0, b: 1, c: 1, d: 2, e: 0 });
  });
  it('finds ancestors, unlocks and related in both directions', () => {
    expect([...ancestorsOf(diamond, 'd')].sort()).toEqual(['a', 'b', 'c']);
    expect(unlockedBy(diamond, 'a')).toEqual(['b', 'c', 'd']);
    expect(relatedTo(diamond, 'd')).toEqual(['e']);
    expect(relatedTo(diamond, 'e')).toEqual(['d']);
  });
  it('drops edges implied by a longer chain', () => {
    expect(reducedEdges(diamond).map((e) => e.from + e.to)).toEqual(['ab', 'ac', 'bd', 'cd']);
  });
  it('breaks cycles and ignores unknown or self links', () => {
    const cyclic = [n('a', ['c', 'a', 'zz']), n('b', ['a']), n('c', ['b'])];
    const kept = acyclicPrerequisites(cyclic);
    expect([...kept.values()].flat()).toHaveLength(2);
    expect([...layerNodes(cyclic).values()].sort()).toEqual([0, 1, 2]);
    expect(layoutGraph(cyclic).positions.size).toBe(3);
  });
});

describe('layout', () => {
  it('is deterministic, places every node and overlaps none', () => {
    const layout = layoutGraph(real);
    expect(layout.positions.size).toBe(concepts.length);
    expect(layoutGraph(real)).toEqual(layout);
    expectNoOverlap(layout);
  });
  it('puts every prerequisite in an earlier column, and every node inside its lane', () => {
    const layout = layoutGraph(real);
    const prerequisites = acyclicPrerequisites(real);
    for (const node of real) {
      const p = layout.positions.get(node.id)!;
      for (const q of prerequisites.get(node.id)!)
        expect(layout.positions.get(q)!.x).toBeLessThan(p.x);
      const lane = layout.lanes.find((l) => l.group === node.group)!;
      expect(p.y).toBeGreaterThanOrEqual(lane.y);
      expect(p.y + NODE.height).toBeLessThanOrEqual(lane.y + lane.height);
    }
    expect(layout.lanes.map((l) => l.group)).toEqual([...new Set(real.map((c) => c.group))]);
  });
  it('removes crossings between two columns by reordering', () => {
    const crossed = [n('a'), n('b'), n('c', ['b']), n('d', ['a'])];
    const edges = reducedEdges(crossed);
    expect(countCrossings(edges, layoutGraph(crossed, { sweeps: 0 }).positions)).toBe(1);
    expect(countCrossings(edges, layoutGraph(crossed).positions)).toBe(0);
  });
  it('crosses fewer edges on the real graph than the unsorted order', () => {
    const edges = reducedEdges(real);
    const before = countCrossings(edges, layoutGraph(real, { sweeps: 0 }).positions);
    const after = countCrossings(edges, layoutGraph(real).positions);
    expect(after).toBeLessThan(before);
  });
  it('lays out 200 nodes quickly', () => {
    const many = Array.from({ length: 200 }, (_, i) =>
      n(`n${i}`, i > 6 ? [`n${i - 7}`, `n${Math.floor(i / 2)}`] : [], `g${i % 8}`),
    );
    const start = performance.now();
    const layout = layoutGraph(many);
    reducedEdges(many);
    expect(performance.now() - start).toBeLessThan(500);
    expectNoOverlap(layout);
  });
  it('centres a node between what it needs and what it unlocks', () => {
    const layout = layoutNeighbourhood(diamond, 'b');
    expect(layout.before).toEqual(['a']);
    expect(layout.after).toEqual(['d']);
    expect(layout.positions.get('a')!.x).toBeLessThan(layout.positions.get('b')!.x);
    expect(layout.positions.get('d')!.x).toBeGreaterThan(layout.positions.get('b')!.x);
    expectNoOverlap(layoutNeighbourhood(diamond, 'd'));
  });
  it('lays out every real neighbourhood and ancestry without overlaps', () => {
    for (const c of real) {
      expectNoOverlap(layoutNeighbourhood(real, c.id));
      const ancestry = layoutAncestry(real, c.id);
      expectNoOverlap(ancestry);
      for (const a of ancestorsOf(real, c.id)) expect(ancestry.positions.has(a)).toBe(true);
    }
  });
  it('moves to the nearest node in the direction of an arrow key', () => {
    const { positions } = layoutNeighbourhood(diamond, 'd');
    expect(neighbourInDirection(positions, 'd', 'left')).toBeDefined();
    expect(neighbourInDirection(positions, 'b', 'down')).toBe('c');
    expect(neighbourInDirection(positions, 'c', 'up')).toBe('b');
    expect(neighbourInDirection(positions, 'd', 'down')).toBe('e');
    expect(neighbourInDirection(positions, 'd', 'right')).toBeUndefined();
  });
  it('wraps long labels onto two lines', () => {
    expect(wrapLabel('Softmax')).toEqual(['Softmax']);
    expect(wrapLabel('Rotary position embedding (RoPE)')).toEqual([
      'Rotary position',
      'embedding (RoPE)',
    ]);
    expect(wrapLabel('x'.repeat(30))[0]).toHaveLength(23);
  });
});
