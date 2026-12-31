import { cx } from '@/lib/format';

export interface DiagramNode {
  id: string;
  label: string;
}

const WIDTH = 300;
const ROW = 60;
const NODE = 40;
const LEFT = 48;
const CENTRE = (LEFT + WIDTH) / 2;
const RAIL = 20;

/**
 * The block as a data-flow diagram, top to bottom. Each node is a button. `residuals` are the skip
 * connections, as [index of the node whose output is copied, index of the Add node that receives it].
 */
export function BlockDiagram({
  nodes,
  residuals,
  current,
  activeOp,
  onSelect,
}: {
  nodes: DiagramNode[];
  residuals: [number, number][];
  current: number;
  activeOp: string | null;
  onSelect: (index: number) => void;
}) {
  const height = nodes.length * ROW - (ROW - NODE);
  return (
    <div
      className="relative mx-auto w-[300px] max-w-full"
      style={{ height }}
      role="group"
      aria-label="Block diagram, data flows from top to bottom"
    >
      <svg
        aria-hidden
        width={WIDTH}
        height={height}
        viewBox={`0 0 ${WIDTH} ${height}`}
        className="absolute inset-0 max-w-full"
        fill="none"
      >
        {nodes.slice(1).map((n, i) => {
          const top = i * ROW + NODE;
          return (
            <path
              key={n.id}
              d={`M ${CENTRE} ${top} v ${ROW - NODE} m -4 -5 l 4 5 l 4 -5`}
              className={i < current ? 'stroke-text' : 'stroke-line-strong'}
              strokeWidth={i < current ? 2 : 1.5}
            />
          );
        })}
        {residuals.map(([from, to]) => {
          const branch = from * ROW + NODE + (ROW - NODE) / 2;
          const join = to * ROW + NODE / 2;
          return (
            <g key={to}>
              <path
                d={`M ${CENTRE} ${branch} H ${RAIL} V ${join} H ${LEFT} m -5 -4 l 5 4 l -5 4`}
                stroke="var(--color-hidden)"
                strokeWidth={to <= current ? 3 : 1.5}
              />
              <circle cx={CENTRE} cy={branch} r={3.5} fill="var(--color-hidden)" />
              <text
                x={RAIL - 7}
                y={(branch + join) / 2}
                transform={`rotate(-90 ${RAIL - 7} ${(branch + join) / 2})`}
                textAnchor="middle"
                className="fill-muted text-sm"
              >
                residual
              </text>
            </g>
          );
        })}
      </svg>
      {nodes.map((n, i) => (
        <button
          key={n.id}
          type="button"
          aria-pressed={i === current}
          onClick={() => onSelect(i)}
          className={cx(
            'absolute flex items-center justify-center rounded-md border bg-surface px-2 text-sm font-medium hover:border-text',
            i === current ? 'border-2 border-text bg-raised' : 'border-line-strong',
            activeOp === n.id && 'outline-2 outline-offset-2 outline-text',
          )}
          style={{ left: LEFT, right: 0, top: i * ROW, height: NODE }}
        >
          {n.label}
        </button>
      ))}
    </div>
  );
}
