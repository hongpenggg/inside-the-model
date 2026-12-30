import { Fragment, type KeyboardEvent } from 'react';
import type { Role } from '@/content/types';
import { fmt } from '@/lib/format';
import { useWidth } from '@/lib/hooks';
import { roleColor } from '../ui/misc';

export interface NetworkNode {
  /** Short name under the circle, e.g. "x1". */
  name: string;
  /** Number inside the circle. Omit while it has not been computed. */
  value?: number;
  role: Role;
}

export interface NetworkColumn {
  title: string;
  nodes: NetworkNode[];
}

export interface NodeRef {
  column: number;
  node: number;
}

const TOP = 26;
const short = (v: number) => fmt(v, Math.abs(v) >= 10 ? 1 : 2);

/**
 * A feed-forward network as columns of nodes. weights[l][j][i] connects node i of column l to node j of
 * column l + 1. Line width shows the size of a weight and a dashed line marks a negative one, so
 * neither depends on colour.
 */
export function NetworkDiagram({
  title,
  columns,
  weights,
  selected,
  onSelect,
  highlightEdge,
  highlightNode,
}: {
  /** Describes the network, for screen readers. */
  title: string;
  columns: NetworkColumn[];
  weights: readonly (readonly (readonly number[])[])[];
  selected?: NodeRef | null;
  /** Makes nodes in every column after the first selectable. */
  onSelect?: (ref: NodeRef) => void;
  /** Edges in use. When any is highlighted the others fade. `column` is where the edge starts. */
  highlightEdge?: (column: number, to: number, from: number) => boolean;
  highlightNode?: (column: number, node: number) => boolean;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const most = Math.max(1, ...columns.map((c) => c.nodes.length));
  const row = Math.max(30, Math.min(86, 360 / most));
  const height = TOP + most * row + 8;
  const columnWidth = width / Math.max(1, columns.length);
  const r = Math.max(0, Math.min(24, row / 2 - 12, columnWidth / 2 - 6));
  const showValues = r >= 19;
  const at = (l: number, i: number): [number, number] => {
    const n = columns[l]?.nodes.length ?? 1;
    return [columnWidth * (l + 0.5), TOP + (most * row - n * row) / 2 + row * (i + 0.5) - 6];
  };
  const peak = Math.max(1e-9, ...weights.flat(2).map(Math.abs));
  const edges = weights.flatMap((matrix, l) =>
    matrix.flatMap((incoming, j) =>
      incoming.map((w, i) => ({ l, i, j, w, on: highlightEdge?.(l, j, i) ?? false })),
    ),
  );
  const anyOn = edges.some((e) => e.on);
  // Highlighted edges are drawn last so they are not crossed out by faded ones.
  edges.sort((a, b) => Number(a.on) - Number(b.on));
  const pressKey = (e: KeyboardEvent, node: NodeRef) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    onSelect?.(node);
  };

  return (
    <div ref={ref} className="w-full min-w-0 select-none">
      <svg width={width} height={height} role="group" aria-label={title} className="block">
        {columns.map((c, l) => (
          <text
            key={c.title}
            x={columnWidth * (l + 0.5)}
            y={14}
            textAnchor="middle"
            fontSize={14}
            fill="var(--muted)"
            aria-hidden
          >
            {c.title}
          </text>
        ))}
        <g aria-hidden>
          {edges.map(({ l, i, j, w, on }) => {
            const [x1, y1] = at(l, i);
            const [x2, y2] = at(l + 1, j);
            return (
              <line
                key={`${l}-${i}-${j}`}
                x1={x1 + r}
                y1={y1}
                x2={x2 - r}
                y2={y2}
                stroke={on ? 'var(--text)' : 'var(--param)'}
                strokeWidth={1 + 5 * (Math.abs(w) / peak)}
                strokeDasharray={w < 0 ? '6 4' : undefined}
                opacity={anyOn ? (on ? 1 : 0.18) : 0.75}
              />
            );
          })}
        </g>
        {columns.map((c, l) =>
          c.nodes.map((n, i) => {
            const [cx, cy] = at(l, i);
            const isSelected = selected?.column === l && selected.node === i;
            const active = highlightNode?.(l, i) ?? false;
            const clickable = onSelect !== undefined && l > 0;
            // Starts with the text shown in and under the circle, so voice control can use it.
            const shown = n.value === undefined ? '?' : short(n.value);
            const label = `${shown} ${n.name} in ${c.title}${n.value === undefined ? ', not computed yet' : ''}`;
            return (
              <Fragment key={`${l}-${i}`}>
                <g
                  role={clickable ? 'button' : 'img'}
                  tabIndex={clickable ? 0 : undefined}
                  aria-pressed={clickable ? isSelected : undefined}
                  aria-label={label}
                  onClick={clickable ? () => onSelect({ column: l, node: i }) : undefined}
                  onKeyDown={clickable ? (e) => pressKey(e, { column: l, node: i }) : undefined}
                  className={clickable ? 'group cursor-pointer outline-none' : undefined}
                >
                  {(isSelected || active) && (
                    <circle
                      cx={cx}
                      cy={cy}
                      r={r + 4}
                      fill="none"
                      stroke="var(--text)"
                      strokeWidth={isSelected ? 2.5 : 1.5}
                      strokeDasharray={isSelected ? undefined : '3 3'}
                    />
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={r}
                    fill="var(--surface)"
                    stroke={roleColor(n.role)}
                    strokeWidth={2.5}
                    opacity={n.value === undefined ? 0.6 : 1}
                    className="group-focus-visible:stroke-text"
                  />
                  {showValues && (
                    <text
                      x={cx}
                      y={cy}
                      dy="0.35em"
                      textAnchor="middle"
                      fontSize={14}
                      className="font-mono"
                      fill="var(--text)"
                    >
                      {shown}
                    </text>
                  )}
                </g>
                {/* Outside the button, so its accessible name can match the text inside it. */}
                {showValues && (
                  <text
                    aria-hidden
                    x={cx}
                    y={cy + r + 17}
                    textAnchor="middle"
                    fontSize={14}
                    fill={roleColor(n.role)}
                    stroke="var(--surface)"
                    strokeWidth={4}
                    paintOrder="stroke"
                  >
                    {n.name}
                  </text>
                )}
              </Fragment>
            );
          }),
        )}
      </svg>
      <p className="text-sm text-muted">
        Thicker lines are larger weights. Dashed lines are negative weights.
      </p>
    </div>
  );
}
