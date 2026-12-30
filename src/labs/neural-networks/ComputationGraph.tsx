import { useId } from 'react';
import type { GraphKind } from '@/engine/autodiff';
import { fmt } from '@/lib/format';
import { useWidth } from '@/lib/hooks';

export interface GraphNodeView {
  id: string;
  /** Operation or name, e.g. "w" or "tanh". */
  caption: string;
  value: number | null;
  grad: number | null;
  role: 'input' | 'param' | 'hidden' | 'loss';
  parents: string[];
  active: boolean;
}

/** [depth, lane]: depth grows from the inputs to the loss; lanes 0 to 2 sit side by side. */
const LAYOUT: Record<GraphKind, Record<string, [number, number]>> = {
  neuron: {
    w: [0, 0],
    x: [0, 2],
    u: [1, 1],
    b: [1, 2],
    z: [2, 1],
    a: [3, 1],
    y: [3, 2],
    e: [4, 1],
    s: [5, 1],
    L: [6, 1],
  },
  shared: {
    w: [0, 0],
    x: [0, 2],
    h: [1, 1],
    u: [2, 0.4],
    b: [2, 2],
    z: [3, 1],
    a: [4, 1],
    y: [4, 2],
    e: [5, 1],
    s: [6, 1],
    L: [7, 1],
  },
};

const BOX_H = 64;
const short = (v: number) => fmt(v, Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2);

/**
 * The computation graph as boxes and arrows. It runs left to right when there is room and top to
 * bottom otherwise. Each box shows the value and, once the backward pass reaches it, the gradient.
 */
export function ComputationGraph({
  kind,
  nodes,
  activeEdge,
  title,
}: {
  kind: GraphKind;
  nodes: GraphNodeView[];
  /** [from parent, to child] currently being used. */
  activeEdge: [string, string] | null;
  title: string;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const marker = useId();
  const layout = LAYOUT[kind];
  const depth = Math.max(...Object.values(layout).map((p) => p[0])) + 1;
  const across = width / depth >= 88;
  const boxW = Math.max(
    0,
    across ? Math.min(92, width / depth - 14) : Math.min(108, width / 3 - 8),
  );
  const rowGap = across ? 96 : 90;
  const height = across ? 3 * rowGap : depth * rowGap;
  const centre = (id: string): [number, number] => {
    const [d, lane] = layout[id] ?? [0, 0];
    return across
      ? [(width / depth) * (d + 0.5), rowGap * (lane + 0.5)]
      : [(width / 3) * (lane + 0.5), rowGap * (d + 0.5)];
  };
  // Where the line from a box centre towards (tx, ty) leaves the box.
  const edge = ([x, y]: [number, number], [tx, ty]: [number, number]): [number, number] => {
    const [dx, dy] = [tx - x, ty - y];
    const t = Math.min(
      dx === 0 ? Infinity : (boxW / 2 + 2) / Math.abs(dx),
      dy === 0 ? Infinity : (BOX_H / 2 + 2) / Math.abs(dy),
    );
    return [x + dx * t, y + dy * t];
  };
  const edges = nodes.flatMap((n) => n.parents.map((p) => [p, n.id] as const));

  return (
    <div ref={ref} className="w-full min-w-0 select-none">
      <svg width={width} height={height} role="group" aria-label={title} className="block">
        {(['plain', 'active'] as const).map((m) => (
          <marker
            key={m}
            id={`${marker}-${m}`}
            viewBox="0 0 10 10"
            refX={9}
            refY={5}
            markerWidth={9}
            markerHeight={9}
            markerUnits="userSpaceOnUse"
            orient="auto-start-reverse"
          >
            <path
              d="M0,0L10,5L0,10z"
              fill={m === 'active' ? 'var(--grad)' : 'var(--line-strong)'}
            />
          </marker>
        ))}
        <g aria-hidden>
          {edges.map(([from, to]) => {
            const [a, b] = [centre(from), centre(to)];
            const [x1, y1] = edge(a, b);
            const [x2, y2] = edge(b, a);
            const on = activeEdge?.[0] === from && activeEdge[1] === to;
            return (
              <line
                key={`${from}-${to}`}
                // While gradients flow, the active arrow points back towards the parent.
                x1={on ? x2 : x1}
                y1={on ? y2 : y1}
                x2={on ? x1 : x2}
                y2={on ? y1 : y2}
                stroke={on ? 'var(--grad)' : 'var(--line-strong)'}
                strokeWidth={on ? 3 : 1.5}
                strokeDasharray={on ? '7 4' : undefined}
                markerEnd={`url(#${marker}-${on ? 'active' : 'plain'})`}
              />
            );
          })}
        </g>
        {nodes.map((n) => {
          const [x, y] = centre(n.id);
          const label = `${n.caption}${n.value === null ? ', not computed yet' : `: value ${fmt(n.value, 3)}`}${n.grad === null ? '' : `, gradient ${fmt(n.grad, 3)}`}`;
          return (
            <g key={n.id} role="img" aria-label={label}>
              <rect
                x={x - boxW / 2}
                y={y - BOX_H / 2}
                width={boxW}
                height={BOX_H}
                rx={8}
                fill={n.active ? 'var(--raised)' : 'var(--surface)'}
                stroke={`var(--${n.role})`}
                strokeWidth={n.active ? 3.5 : 1.5}
              />
              <g textAnchor="middle" fontSize={14}>
                <text x={x} y={y - 13} fill={`var(--${n.role})`} fontWeight={700}>
                  {n.caption}
                </text>
                <text x={x} y={y + 6} className="font-mono" fill="var(--text)">
                  {n.value === null ? '?' : short(n.value)}
                </text>
                {n.grad !== null && (
                  <text x={x} y={y + 25} className="font-mono" fill="var(--grad)">
                    ∂ {short(n.grad)}
                  </text>
                )}
              </g>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
