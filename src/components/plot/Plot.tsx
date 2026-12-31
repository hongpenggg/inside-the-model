import {
  createContext,
  useContext,
  useId,
  useMemo,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from 'react';
import type { Role } from '@/content/types';
import { fmt } from '@/lib/format';
import { useWidth } from '@/lib/hooks';
import { linearScale, ticks, type Scale } from '@/lib/scale';
import { roleColor } from '../ui/misc';

interface PlotContextValue {
  x: Scale;
  y: Scale;
  width: number;
  height: number;
  /** Data coordinates of a pointer event. */
  locate(e: { clientX: number; clientY: number }): [number, number];
}
const PlotContext = createContext<PlotContextValue | null>(null);
export function usePlot(): PlotContextValue {
  const c = useContext(PlotContext);
  if (!c) throw new Error('Plot marks must be placed inside <Plot>.');
  return c;
}

const M = { top: 14, right: 14, bottom: 42, left: 54 };
const tickLabel = (v: number) => String(v).replace('-', '\u2212');

/**
 * SVG plot with axes and a grid, drawn at true pixel size so text never scales. Children are marks that
 * use usePlot(). `square` gives both axes the same units per pixel by widening the x domain.
 */
export function Plot({
  title,
  x: xDomain,
  y: yDomain,
  height = 340,
  xLabel,
  yLabel,
  square = false,
  origin = false,
  xTickFormat = tickLabel,
  yTickFormat = tickLabel,
  underlay,
  children,
}: {
  /** Describes what the chart shows, for screen readers. */
  title: string;
  x: readonly [number, number];
  y: readonly [number, number];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  square?: boolean;
  /** Text of a tick, e.g. powers of ten on a logarithmic axis. */
  xTickFormat?: (v: number) => string;
  yTickFormat?: (v: number) => string;
  /** Emphasise the lines x = 0 and y = 0. */
  origin?: boolean;
  /** Drawn beneath the grid, e.g. a canvas through <foreignObject>. */
  underlay?: ReactNode;
  children: ReactNode;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [svg, setSvg] = useState<SVGSVGElement | null>(null);
  const clip = useId();
  const [x0, x1] = xDomain;
  const [y0, y1] = yDomain;
  const ctx = useMemo<PlotContextValue>(() => {
    const y = linearScale([y0, y1], [height - M.bottom, M.top]);
    let dx: [number, number] = [x0, x1];
    if (square) {
      const half = ((width - M.left - M.right) * (y1 - y0)) / (height - M.top - M.bottom) / 2;
      const mid = (x0 + x1) / 2;
      dx = [mid - half, mid + half];
    }
    const x = linearScale(dx, [M.left, width - M.right]);
    return {
      x,
      y,
      width,
      height,
      locate: (e) => {
        const box = svg?.getBoundingClientRect();
        return box ? [x.invert(e.clientX - box.left), y.invert(e.clientY - box.top)] : [0, 0];
      },
    };
  }, [x0, x1, y0, y1, width, height, square, svg]);
  const { x, y } = ctx;
  const xt = ticks(x.domain, Math.max(3, Math.min(10, width / 80)));
  const yt = ticks(y.domain, Math.max(3, Math.min(8, height / 50)));
  const right = width - M.right;
  const bottom = height - M.bottom;
  return (
    <div ref={ref} className="w-full min-w-0 select-none">
      <svg
        ref={setSvg}
        width={width}
        height={height}
        role="group"
        aria-label={title}
        className="block max-w-full overflow-visible"
      >
        <clipPath id={clip}>
          <rect
            x={M.left}
            y={M.top}
            width={Math.max(0, right - M.left)}
            height={Math.max(0, bottom - M.top)}
          />
        </clipPath>
        <PlotContext value={ctx}>
          <g clipPath={`url(#${clip})`}>{underlay}</g>
          <g aria-hidden fill="var(--muted)" fontSize={14} className="font-mono">
            {xt.map((t) => (
              <g key={t} transform={`translate(${x(t)},0)`}>
                <line
                  y1={M.top}
                  y2={bottom}
                  stroke={origin && t === 0 ? 'var(--line-strong)' : 'var(--line)'}
                  strokeOpacity={origin && t === 0 ? 1 : 0.55}
                />
                <text y={bottom + 18} textAnchor="middle">
                  {xTickFormat(t)}
                </text>
              </g>
            ))}
            {yt.map((t) => (
              <g key={t} transform={`translate(0,${y(t)})`}>
                <line
                  x1={M.left}
                  x2={right}
                  stroke={origin && t === 0 ? 'var(--line-strong)' : 'var(--line)'}
                  strokeOpacity={origin && t === 0 ? 1 : 0.55}
                />
                <text x={M.left - 8} dy="0.32em" textAnchor="end">
                  {yTickFormat(t)}
                </text>
              </g>
            ))}
            {xLabel && (
              <text x={right} y={height - 5} textAnchor="end" className="font-sans">
                {xLabel}
              </text>
            )}
            {yLabel && (
              <text x={M.left + 6} y={M.top + 12} className="font-sans">
                {yLabel}
              </text>
            )}
          </g>
          <g clipPath={`url(#${clip})`}>{children}</g>
        </PlotContext>
      </svg>
    </div>
  );
}

const DASH = { solid: undefined, dashed: '7 5', dotted: '2 5' };
export type LineStyle = keyof typeof DASH;

function pathThrough(points: readonly (readonly [number, number])[], x: Scale, y: Scale): string {
  let pen = 'M';
  return points
    .map(([a, b]) => {
      const px = x(a);
      const py = y(b);
      if (!Number.isFinite(px) || !Number.isFinite(py)) {
        pen = 'M';
        return '';
      }
      // Far off-screen coordinates are clamped: SVG renderers misbehave on huge values.
      const seg = `${pen}${px.toFixed(1)},${Math.max(-1e4, Math.min(1e4, py)).toFixed(1)}`;
      pen = 'L';
      return seg;
    })
    .join('');
}

/** Polyline through data points. Breaks at non-finite values instead of drawing through them. */
export function Line({
  points,
  role,
  color,
  style = 'solid',
  width = 2.5,
  opacity,
}: {
  points: readonly (readonly [number, number])[];
  role?: Role;
  color?: string;
  style?: LineStyle;
  width?: number;
  opacity?: number;
}) {
  const { x, y } = usePlot();
  const d = pathThrough(points, x, y);
  return (
    <path
      d={d}
      fill="none"
      stroke={color ?? roleColor(role)}
      strokeWidth={width}
      strokeDasharray={DASH[style]}
      strokeLinejoin="round"
      strokeLinecap="round"
      opacity={opacity}
    />
  );
}

export function Dot({
  at: [a, b],
  role,
  color,
  r = 5,
  hollow = false,
}: {
  at: readonly [number, number];
  role?: Role;
  color?: string;
  r?: number;
  hollow?: boolean;
}) {
  const { x, y } = usePlot();
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  const c = color ?? roleColor(role);
  return (
    <circle
      cx={x(a)}
      cy={y(b)}
      r={r}
      fill={hollow ? 'var(--surface)' : c}
      stroke={c}
      strokeWidth={2}
    />
  );
}

export function Arrow({
  from,
  to,
  role,
  color,
  style = 'solid',
  width = 3,
  opacity,
}: {
  from: readonly [number, number];
  to: readonly [number, number];
  role?: Role;
  color?: string;
  style?: LineStyle;
  width?: number;
  opacity?: number;
}) {
  const { x, y } = usePlot();
  const [x1, y1, x2, y2] = [x(from[0]), y(from[1]), x(to[0]), y(to[1])];
  const length = Math.hypot(x2 - x1, y2 - y1);
  if (!Number.isFinite(length) || length < 1) return null;
  const c = color ?? roleColor(role);
  const head = Math.min(12, length * 0.6);
  const angle = (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI;
  return (
    <g opacity={opacity}>
      <line
        x1={x1}
        y1={y1}
        x2={x2 - ((x2 - x1) / length) * head * 0.8}
        y2={y2 - ((y2 - y1) / length) * head * 0.8}
        stroke={c}
        strokeWidth={width}
        strokeDasharray={DASH[style]}
      />
      <path
        d={`M0,0L${-head},${-head / 2.2}L${-head},${head / 2.2}Z`}
        fill={c}
        transform={`translate(${x2},${y2}) rotate(${angle})`}
      />
    </g>
  );
}

/** Text anchored to a data point, with an outline so it stays legible over other marks. */
export function PlotLabel({
  at: [a, b],
  children,
  role,
  dx = 10,
  dy = -10,
}: {
  at: readonly [number, number];
  children: ReactNode;
  role?: Role;
  dx?: number;
  dy?: number;
}) {
  const { x, y } = usePlot();
  return (
    <text
      x={x(a) + dx}
      y={y(b) + dy}
      fontSize={16}
      fontWeight={600}
      fill={role ? roleColor(role) : 'var(--text)'}
      stroke="var(--surface)"
      strokeWidth={4}
      paintOrder="stroke"
      pointerEvents="none"
    >
      {children}
    </text>
  );
}

/**
 * Draggable point. Arrow keys move it by `step` (ten times as far with Shift). Set axis="x" for a point
 * that slides along a curve, or axis="y" for one that only moves up and down.
 */
export function DragHandle({
  at: [a, b],
  onMove,
  label,
  role,
  step = 0.1,
  axis = 'both',
  bounds,
}: {
  at: readonly [number, number];
  onMove: (p: [number, number]) => void;
  label: string;
  role?: Role;
  step?: number;
  axis?: 'both' | 'x' | 'y';
  /** [xMin, xMax, yMin, yMax]. Defaults to the visible domain. */
  bounds?: readonly [number, number, number, number];
}) {
  const { x, y, locate } = usePlot();
  const [xMin, xMax, yMin, yMax] = bounds ?? [...x.domain, ...y.domain];
  const move = (p: readonly [number, number]) => {
    const snap = (v: number, lo: number, hi: number) =>
      Math.min(hi, Math.max(lo, Number((Math.round(v / step) * step).toFixed(6))));
    onMove([axis === 'y' ? a : snap(p[0], xMin, xMax), axis === 'x' ? b : snap(p[1], yMin, yMax)]);
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const k = step * (e.shiftKey ? 10 : 1);
    const delta = {
      ArrowLeft: axis === 'y' ? [0, -k] : [-k, 0],
      ArrowRight: axis === 'y' ? [0, k] : [k, 0],
      ArrowUp: axis === 'x' ? [k, 0] : [0, k],
      ArrowDown: axis === 'x' ? [-k, 0] : [0, -k],
    }[e.key];
    if (!delta) return;
    e.preventDefault();
    move([a + (delta[0] ?? 0), b + (delta[1] ?? 0)]);
  };
  const onPointer = (e: PointerEvent<SVGGElement>) => {
    if (e.type === 'pointerdown') e.currentTarget.setPointerCapture(e.pointerId);
    else if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    move(locate(e));
  };
  const c = roleColor(role);
  return (
    <g
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuenow={axis === 'y' ? b : a}
      aria-valuemin={axis === 'y' ? yMin : xMin}
      aria-valuemax={axis === 'y' ? yMax : xMax}
      aria-valuetext={
        axis === 'x' ? fmt(a, 2) : axis === 'y' ? fmt(b, 2) : `${fmt(a, 2)}, ${fmt(b, 2)}`
      }
      transform={`translate(${x(a)},${y(b)})`}
      onKeyDown={onKeyDown}
      onPointerDown={onPointer}
      onPointerMove={onPointer}
      className="group cursor-grab touch-none outline-none active:cursor-grabbing"
    >
      <circle r={22} fill="transparent" />
      <circle
        r={13}
        fill={c}
        fillOpacity={0.22}
        className="group-focus-visible:stroke-text group-focus-visible:stroke-2"
      />
      <circle r={6.5} fill={c} stroke="var(--surface)" strokeWidth={2} />
    </g>
  );
}

/** Key for the marks in a plot. Shows line style as well as colour. */
export function Legend({
  items,
}: {
  items: { label: string; role?: Role; color?: string; style?: LineStyle }[];
}) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-2">
          <svg width={26} height={8} aria-hidden>
            <line
              x1={1}
              x2={25}
              y1={4}
              y2={4}
              stroke={i.color ?? roleColor(i.role)}
              strokeWidth={3}
              strokeDasharray={DASH[i.style ?? 'solid']}
            />
          </svg>
          {i.label}
        </li>
      ))}
    </ul>
  );
}

/** The same numbers as a chart, as a table. Long series are sampled evenly and say so. */
export function ChartData({
  caption,
  columns,
  rows,
  maxRows = 40,
}: {
  caption: string;
  columns: string[];
  rows: readonly (readonly (string | number)[])[];
  maxRows?: number;
}) {
  const stride = Math.max(1, Math.ceil(rows.length / maxRows));
  const shown = rows.filter((_, i) => i % stride === 0 || i === rows.length - 1);
  return (
    <details className="text-sm">
      <summary className="inline-block py-1 text-muted hover:text-text">
        Show data as a table
      </summary>
      <div className="mt-2 max-h-72 overflow-auto rounded-md border border-line" tabIndex={0}>
        <table className="w-full font-mono tabular-nums">
          <caption className="px-3 py-2 text-left font-sans text-muted">
            {caption}
            {stride > 1 && ` Showing every ${stride}th row of ${rows.length}.`}
          </caption>
          <thead className="font-sans">
            <tr>
              {columns.map((c) => (
                <th key={c} scope="col" className="px-3 py-1.5 text-right font-semibold">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((r, i) => (
              <tr key={i} className="border-t border-line">
                {r.map((c, j) => (
                  <td key={j} className="px-3 py-1.5 text-right">
                    {typeof c === 'number' ? fmt(c, 4) : c}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
