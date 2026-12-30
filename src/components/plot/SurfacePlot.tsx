import { useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react';
import { sampleGrid } from '@/engine/calculus';
import { useWidth } from '@/lib/hooks';

const N = 29;
const START_VIEW = { azimuth: -35, elevation: 32 };

type Point = readonly [number, number];

/**
 * A rotatable 3-D view of z = f(x, y), drawn in SVG with its own orthographic projection. Drag, or
 * focus it and use the arrow keys. The path is drawn on top of the surface, so it is never hidden.
 */
export function SurfacePlot({
  title,
  f,
  xDomain,
  yDomain,
  path = [],
  current = 0,
  heightScale = 'linear',
  height = 360,
}: {
  title: string;
  f: (x: number, y: number) => number;
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  /** Points in (x, y); those outside the window are not drawn. */
  path?: readonly (readonly number[])[];
  current?: number;
  /** 'log' flattens tall walls so that a low valley floor keeps its shape. */
  heightScale?: 'linear' | 'log';
  height?: number;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [view, setView] = useState(START_VIEW);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const [x0, x1] = xDomain;
  const [y0, y1] = yDomain;

  const mesh = useMemo(() => {
    const grid = sampleGrid(f, [x0, x1], [y0, y1], N, N);
    const min = Math.min(...grid.values);
    const max = Math.max(...grid.values);
    const level = (v: number) => {
      const t = Math.min(1, Math.max(0, (v - min) / (max - min || 1)));
      return heightScale === 'log' ? Math.log1p(20 * t) / Math.log(21) : t;
    };
    return { grid, level };
  }, [f, x0, x1, y0, y1, heightScale]);

  const a = (view.azimuth * Math.PI) / 180;
  const e = (view.elevation * Math.PI) / 180;
  // Large enough to fill the box, whatever the azimuth, without the surface or axes leaving it.
  const scale = Math.min(
    width / 3.5,
    height / (2 * (0.6 * Math.cos(e) + 1.62 * Math.sin(e)) + 0.3),
  );
  /** Data point to screen position and depth (larger is farther away). */
  const project = (x: number, y: number, v: number) => {
    const u = (2 * (x - x0)) / (x1 - x0) - 1;
    const w = (2 * (y - y0)) / (y1 - y0) - 1;
    const z = 1.2 * mesh.level(v) - 0.6;
    const across = u * Math.cos(a) - w * Math.sin(a);
    const away = u * Math.sin(a) + w * Math.cos(a);
    return {
      x: width / 2 + scale * across,
      y: height / 2 - scale * (z * Math.cos(e) + away * Math.sin(e)),
      depth: away * Math.cos(e) - z * Math.sin(e),
    };
  };

  const { xs, ys, values } = mesh.grid;
  const corners = values.map((v, k) => project(xs[k % N] ?? 0, ys[Math.floor(k / N)] ?? 0, v));
  const quads = [];
  for (let j = 0; j < N - 1; j++)
    for (let i = 0; i < N - 1; i++) {
      const ids = [j * N + i, j * N + i + 1, (j + 1) * N + i + 1, (j + 1) * N + i];
      const cs = ids.map((k) => corners[k]!);
      quads.push({
        key: j * N + i,
        d: `M${cs.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join('L')}Z`,
        depth: cs.reduce((s, c) => s + c.depth, 0),
        tint: ids.reduce((s, k) => s + mesh.level(values[k]!), 0) / 4,
      });
    }
  quads.sort((p, q) => q.depth - p.depth);

  const inside = ([x = NaN, y = NaN]: readonly number[]) =>
    x >= x0 && x <= x1 && y >= y0 && y <= y1;
  const onSurface = ([x = 0, y = 0]: readonly number[]) => project(x, y, f(x, y));
  const shown = path.slice(0, current + 1);
  // The pen lifts wherever the path leaves the window.
  const trail = shown
    .map((p, i) => {
      if (!inside(p)) return '';
      const c = onSurface(p);
      const pen = i > 0 && inside(shown[i - 1]!) ? 'L' : 'M';
      return `${pen}${c.x.toFixed(1)},${c.y.toFixed(1)}`;
    })
    .join('');
  const here = path[current];
  const tip = (x: number, y: number) => project(x, y, -Infinity);
  const axes: [string, ReturnType<typeof tip>][] = [
    ['x', tip(x1 + 0.12 * (x1 - x0), y0)],
    ['y', tip(x0, y1 + 0.12 * (y1 - y0))],
  ];
  const origin = tip(x0, y0);

  const rotate = (dAz: number, dEl: number) =>
    setView((v) => ({
      azimuth: ((v.azimuth + dAz + 540) % 360) - 180,
      elevation: Math.min(85, Math.max(5, v.elevation + dEl)),
    }));
  const onKeyDown = (ev: KeyboardEvent) => {
    const turn: Record<string, Point> = {
      ArrowLeft: [-10, 0],
      ArrowRight: [10, 0],
      ArrowUp: [0, 5],
      ArrowDown: [0, -5],
    };
    if (ev.key === 'Home') setView(START_VIEW);
    else if (turn[ev.key]) rotate(...(turn[ev.key] as [number, number]));
    else return;
    ev.preventDefault();
  };
  const onPointerMove = (ev: PointerEvent) => {
    if (!drag.current) return;
    rotate((ev.clientX - drag.current.x) * 0.5, (ev.clientY - drag.current.y) * 0.4);
    drag.current = { x: ev.clientX, y: ev.clientY };
  };

  return (
    <div ref={ref} className="w-full min-w-0 select-none">
      <div
        role="application"
        tabIndex={0}
        aria-label={`${title}. Drag or use the arrow keys to rotate; Home restores the view. Rotation ${Math.round(view.azimuth)} degrees, tilt ${Math.round(view.elevation)} degrees.`}
        onKeyDown={onKeyDown}
        onPointerDown={(ev) => {
          ev.currentTarget.setPointerCapture(ev.pointerId);
          drag.current = { x: ev.clientX, y: ev.clientY };
        }}
        onPointerMove={onPointerMove}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        className="cursor-grab touch-none rounded-md active:cursor-grabbing"
      >
        <svg width={width} height={height} aria-hidden className="block max-w-full">
          {quads.map((q) => (
            <path
              key={q.key}
              d={q.d}
              fill={`color-mix(in srgb, var(--loss) ${Math.round(q.tint * 55)}%, var(--surface))`}
              stroke="var(--line-strong)"
              strokeWidth={0.5}
            />
          ))}
          <g className="font-mono" fontSize={14} fill="var(--text)">
            {axes.map(([name, c]) => (
              <g key={name}>
                <line x1={origin.x} y1={origin.y} x2={c.x} y2={c.y} stroke="var(--muted)" />
                <text x={c.x} y={c.y} dy={14} textAnchor="middle">
                  {name}
                </text>
              </g>
            ))}
          </g>
          <path
            d={trail}
            fill="none"
            stroke="var(--param)"
            strokeWidth={3}
            strokeLinejoin="round"
          />
          {here && inside(here) && (
            <circle
              cx={onSurface(here).x}
              cy={onSurface(here).y}
              r={6.5}
              fill="var(--param)"
              stroke="var(--surface)"
              strokeWidth={2}
            />
          )}
        </svg>
      </div>
    </div>
  );
}
