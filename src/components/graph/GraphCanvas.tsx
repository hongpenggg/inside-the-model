import { Maximize, Minus, Plus } from 'lucide-react';
import {
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
} from 'react';
import { Link, useNavigate } from 'react-router';
import { IconButton } from '@/components/ui/Button';
import { cx } from '@/lib/format';
import {
  neighbourInDirection,
  NODE,
  wrapLabel,
  type Direction,
  type Edge,
  type Lane,
  type Position,
} from '@/lib/graph';

export interface CanvasNode {
  id: string;
  title: string;
  /** Spoken after the title. */
  description: string;
  /** A direct prerequisite, unlock or related node of the selection. */
  near: boolean;
}

export interface CanvasEdge extends Edge {
  kind: 'prerequisite' | 'related';
  /** Touches the selected node. */
  strong: boolean;
}

export interface GraphCanvasProps {
  label: string;
  nodes: CanvasNode[];
  edges: CanvasEdge[];
  positions: Map<string, Position>;
  width: number;
  height: number;
  lanes?: Lane[];
  headings?: { x: number; y: number; text: string }[];
  selected: string;
  /** Without it the diagram is static: activating a node follows its link. */
  onSelect?: (id: string) => void;
  /** Shrink to the available width at first, but not below this scale. */
  minInitialScale?: number;
}

const PAD = 12;
const MIN_SCALE = 0.15;
const MAX_SCALE = 1.5;
const clampScale = (s: number) => Math.min(MAX_SCALE, Math.max(MIN_SCALE, s));
const ARROWS: Record<string, Direction> = {
  ArrowLeft: 'left',
  ArrowRight: 'right',
  ArrowUp: 'up',
  ArrowDown: 'down',
};

function edgePath(a: Position, b: Position, kind: CanvasEdge['kind']): string {
  const mid = NODE.height / 2;
  if (a.x === b.x) {
    // Same column: a bracket on the left side.
    const x = a.x;
    return `M${x},${a.y + mid} C${x - 34},${a.y + mid} ${x - 34},${b.y + mid} ${x},${b.y + mid}`;
  }
  const [l, r] = a.x < b.x ? [a, b] : [b, a];
  const x1 = l.x + NODE.width;
  const x2 = r.x - (kind === 'prerequisite' ? 1 : 0);
  const bend = Math.max(24, (x2 - x1) / 2);
  return `M${x1},${l.y + mid} C${x1 + bend},${l.y + mid} ${x2 - bend},${r.y + mid} ${x2},${r.y + mid}`;
}

/**
 * The concept graph drawn as SVG inside a native scroll area, so wheel, touch and scroll bars pan it.
 * Every node is a link. Arrow keys move between nodes, Enter opens the page and Space selects.
 */
export function GraphCanvas({
  label,
  nodes,
  edges,
  positions,
  width,
  height,
  lanes = [],
  headings = [],
  selected,
  onSelect,
  minInitialScale = 1,
}: GraphCanvasProps) {
  const id = useId();
  const navigate = useNavigate();
  const box = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(1);
  const [scrollX, setScrollX] = useState(0);
  const [focused, setFocused] = useState<string>();
  const drag = useRef<{ x: number; y: number; left: number; top: number; moved: boolean }>(null);
  const lastClicked = useRef({ node: '', at: 0 });
  const fitted = useRef(false);

  const current =
    (focused && positions.has(focused) && focused) ||
    (positions.has(selected) ? selected : nodes[0]?.id);

  // Fit on first draw, then keep the selection in view whenever the picture changes.
  const at = positions.get(selected);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    let s = scale;
    if (!fitted.current && el.clientWidth) {
      fitted.current = true;
      s = Math.min(1, Math.max(minInitialScale, (el.clientWidth - 2 * PAD) / width));
      if (s !== scale) setScale(s);
    }
    // Stay at the start while the selection is visible from there, so what it needs stays in view.
    const fromStart = at && (at.x + NODE.width + PAD) * s <= el.clientWidth;
    el.scrollLeft = at && !fromStart ? (at.x + NODE.width / 2 + PAD) * s - el.clientWidth / 2 : 0;
    el.scrollTop = at ? (at.y + NODE.height / 2 + PAD) * s - el.clientHeight / 2 : 0;
    // The scale is left out on purpose: zooming keeps its own centre.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [at?.x, at?.y, width, height, minInitialScale]);

  const zoom = (next: number) => {
    const el = box.current;
    const s = clampScale(next);
    if (el) {
      const cx0 = (el.scrollLeft + el.clientWidth / 2) / scale;
      const cy0 = (el.scrollTop + el.clientHeight / 2) / scale;
      // Apply after the new size is in the DOM.
      requestAnimationFrame(() => {
        el.scrollLeft = cx0 * s - el.clientWidth / 2;
        el.scrollTop = cy0 * s - el.clientHeight / 2;
      });
    }
    setScale(s);
  };
  const fit = () => {
    const el = box.current;
    if (!el?.clientWidth) return;
    zoom(
      Math.min(
        1,
        (el.clientWidth - 2 * PAD) / width,
        (window.innerHeight * 0.7 - 2 * PAD) / height,
      ),
    );
  };

  const onKeyDown = (e: KeyboardEvent, node: string) => {
    const direction = ARROWS[e.key];
    if (direction) {
      e.preventDefault();
      const next = neighbourInDirection(positions, node, direction);
      if (next) box.current?.querySelector<SVGElement>(`[data-node="${next}"]`)?.focus();
    } else if (e.key === 'Enter') {
      e.preventDefault();
      void navigate(`/concepts/${node}`);
    } else if (e.key === ' ' && onSelect) {
      e.preventDefault();
      onSelect(node);
    }
  };
  const onClick = (e: MouseEvent, node: string) => {
    if (!onSelect || e.metaKey || e.ctrlKey || e.shiftKey) return;
    e.preventDefault();
    lastClicked.current = { node, at: e.timeStamp };
    onSelect(node);
  };
  // Selecting can move the node away from the pointer, so a double click is read from the first one.
  const onDoubleClick = (e: MouseEvent) => {
    const { node, at } = lastClicked.current;
    if (onSelect && node && e.timeStamp - at < 800) {
      e.preventDefault();
      e.stopPropagation();
      void navigate(`/concepts/${node}`);
    }
  };

  const onPointerDown = (e: PointerEvent) => {
    const el = box.current;
    if (!el || e.pointerType !== 'mouse' || e.button !== 0) return;
    drag.current = {
      x: e.clientX,
      y: e.clientY,
      left: el.scrollLeft,
      top: el.scrollTop,
      moved: false,
    };
  };
  const onPointerMove = (e: PointerEvent) => {
    const d = drag.current;
    const el = box.current;
    if (!d || !el) return;
    if (e.buttons === 0) return void (drag.current = null);
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) < 5) return;
    if (!d.moved) el.setPointerCapture(e.pointerId);
    d.moved = true;
    el.scrollLeft = d.left - dx;
    el.scrollTop = d.top - dy;
  };
  const onClickCapture = (e: MouseEvent) => {
    if (drag.current?.moved) {
      e.preventDefault();
      e.stopPropagation();
    } else onDoubleClick(e);
    drag.current = null;
  };

  return (
    <div className="min-w-0">
      {onSelect && (
        <div className="mb-2 flex items-center justify-end gap-1">
          <IconButton label="Zoom out" onClick={() => zoom(scale / 1.25)}>
            <Minus size={18} aria-hidden />
          </IconButton>
          <span className="w-14 text-center text-sm text-muted tabular-nums">
            {Math.round(scale * 100)}%
          </span>
          <IconButton label="Zoom in" onClick={() => zoom(scale * 1.25)}>
            <Plus size={18} aria-hidden />
          </IconButton>
          <IconButton label="Fit the whole graph" onClick={fit}>
            <Maximize size={18} aria-hidden />
          </IconButton>
        </div>
      )}
      <div
        ref={box}
        className={cx(
          'overflow-auto rounded-md border border-line bg-bg',
          onSelect && 'max-h-[70vh] cursor-grab active:cursor-grabbing',
        )}
        onScroll={(e) => setScrollX(e.currentTarget.scrollLeft)}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onClickCapture={onClickCapture}
        onDragStart={(e) => e.preventDefault()}
      >
        <svg
          role="group"
          aria-label={label}
          width={(width + 2 * PAD) * scale}
          height={(height + 2 * PAD) * scale}
          viewBox={`0 0 ${width + 2 * PAD} ${height + 2 * PAD}`}
          className="mx-auto block select-none"
        >
          <defs>
            {[false, true].map((strong) => (
              <marker
                key={String(strong)}
                id={`${id}-${strong}`}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="9"
                markerHeight="9"
                markerUnits="userSpaceOnUse"
                orient="auto"
              >
                <path d="M0,0 L10,5 L0,10 z" fill={strong ? 'var(--text)' : 'var(--line-strong)'} />
              </marker>
            ))}
          </defs>
          <g transform={`translate(${PAD},${PAD})`}>
            {lanes.map((l) => (
              <g key={l.group} aria-hidden>
                <line x1={0} x2={width} y1={l.y + 4} y2={l.y + 4} stroke="var(--line)" />
                <text
                  x={Math.max(0, scrollX / scale - PAD) + 4}
                  y={l.y + 24}
                  fill="var(--muted)"
                  className="text-base font-semibold"
                >
                  {l.group}
                </text>
              </g>
            ))}
            <g aria-hidden fill="none">
              {[...edges]
                .sort((a, b) => Number(a.strong) - Number(b.strong))
                .map((e) => {
                  const a = positions.get(e.from);
                  const b = positions.get(e.to);
                  if (!a || !b) return null;
                  return (
                    <path
                      key={`${e.kind} ${e.from} ${e.to}`}
                      data-edge={e.kind}
                      d={edgePath(a, b, e.kind)}
                      stroke={e.strong ? 'var(--text)' : 'var(--line-strong)'}
                      strokeWidth={e.strong ? 1.75 : 1}
                      // In the whole map, quieten the rest so the selection's edges read first.
                      strokeOpacity={lanes.length > 0 && !e.strong ? 0.65 : 1}
                      strokeDasharray={e.kind === 'related' ? '3 5' : undefined}
                      markerEnd={e.kind === 'prerequisite' ? `url(#${id}-${e.strong})` : undefined}
                    />
                  );
                })}
            </g>
            {headings.map((h) => (
              <text
                key={h.text}
                aria-hidden
                x={h.x}
                y={h.y}
                fill="var(--muted)"
                className="text-sm font-semibold"
              >
                {h.text}
              </text>
            ))}
            {nodes.map((n) => {
              const p = positions.get(n.id);
              if (!p) return null;
              const isSelected = n.id === selected;
              const lines = wrapLabel(n.title);
              return (
                <Link
                  key={n.id}
                  to={`/concepts/${n.id}`}
                  data-node={n.id}
                  aria-label={`${n.title}, ${n.description}`}
                  aria-current={isSelected ? 'true' : undefined}
                  tabIndex={n.id === current ? 0 : -1}
                  onFocus={() => setFocused(n.id)}
                  onKeyDown={(e) => onKeyDown(e, n.id)}
                  onClick={(e) => onClick(e, n.id)}
                  draggable={false}
                  className="group cursor-pointer outline-none"
                >
                  <rect
                    x={p.x - 4}
                    y={p.y - 4}
                    width={NODE.width + 8}
                    height={NODE.height + 8}
                    rx={9}
                    fill="none"
                    stroke="var(--text)"
                    strokeWidth={2}
                    className="hidden group-focus-visible:inline"
                  />
                  <rect
                    x={p.x}
                    y={p.y}
                    width={NODE.width}
                    height={NODE.height}
                    rx={6}
                    fill={isSelected ? 'var(--text)' : 'var(--surface)'}
                    stroke={n.near || isSelected ? 'var(--text)' : 'var(--line-strong)'}
                    strokeWidth={n.near ? 1.75 : 1}
                    className={isSelected ? undefined : 'group-hover:fill-raised'}
                  />
                  <text
                    textAnchor="middle"
                    fill={isSelected ? 'var(--bg)' : 'var(--text)'}
                    className="text-sm"
                  >
                    {lines.map((line, i) => (
                      <tspan
                        key={i}
                        x={p.x + NODE.width / 2}
                        y={p.y + NODE.height / 2 + 5 + (i - (lines.length - 1) / 2) * 18}
                      >
                        {/* The space keeps the words apart in the link's visible text. */}
                        {i < lines.length - 1 ? `${line} ` : line}
                      </tspan>
                    ))}
                  </text>
                </Link>
              );
            })}
          </g>
        </svg>
      </div>
    </div>
  );
}
