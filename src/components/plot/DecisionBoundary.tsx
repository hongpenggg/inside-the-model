import {
  memo,
  useLayoutEffect,
  useMemo,
  useRef,
  useSyncExternalStore,
  type ReactNode,
} from 'react';
import { marchingSquares } from '@/engine/calculus';
import { linspace } from '@/engine/core';
import type { Dataset } from '@/engine/training';
import { useWidth } from '@/lib/hooks';
import { DragHandle, Plot, usePlot } from './Plot';

/** Space Plot keeps for axis labels, in pixels. */
const MARGIN_X = 54 + 14;
const MARGIN_Y = 14 + 42;

const subscribeTheme = (onChange: () => void) => {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, { attributeFilter: ['data-theme'] });
  return () => observer.disconnect();
};
const useTheme = () =>
  useSyncExternalStore(
    subscribeTheme,
    () => document.documentElement.dataset.theme ?? '',
    () => '',
  );

const rgb = (element: Element, name: string): [number, number, number] => {
  const hex = getComputedStyle(element).getPropertyValue(name).trim().replace('#', '');
  const n = parseInt(hex, 16);
  return Number.isNaN(n) ? [128, 128, 128] : [n >> 16, (n >> 8) & 255, n & 255];
};

/**
 * One pixel per grid value, stretched over the plot. The canvas is off-screen and shown through an SVG
 * image, because Safari misplaces a canvas inside foreignObject.
 */
function Field({
  field,
  nx,
  ny,
  kind,
  peak,
}: {
  field: Float32Array;
  nx: number;
  ny: number;
  kind: 'probability' | 'activation';
  peak: number;
}) {
  const { x, y } = usePlot();
  const ref = useRef<SVGImageElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const visible = x(x.domain[1]) > x(x.domain[0]);
  useLayoutEffect(() => {
    const target = ref.current;
    if (!target) return;
    const canvas = (canvasRef.current ??= document.createElement('canvas'));
    if (canvas.width !== nx) canvas.width = nx;
    if (canvas.height !== ny) canvas.height = ny;
    const context = canvas.getContext('2d');
    if (!context) return;
    const high = rgb(target, kind === 'probability' ? '--output' : '--hidden');
    const low = rgb(target, kind === 'probability' ? '--input' : '--muted');
    const image = context.createImageData(nx, ny);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const v = field[j * nx + i] as number;
        // -1 to 1: which side, and how strongly.
        const signed = kind === 'probability' ? 2 * v - 1 : v / peak;
        // Canvas rows run downwards, grid rows upwards.
        const k = 4 * ((ny - 1 - j) * nx + i);
        image.data.set(signed >= 0 ? high : low, k);
        image.data[k + 3] = Math.round(150 * Math.min(1, Math.abs(signed)));
      }
    }
    context.putImageData(image, 0, 0);
    target.setAttribute('href', canvas.toDataURL());
  }, [field, nx, ny, kind, peak, theme, visible]);
  const left = x(x.domain[0]);
  const top = y(y.domain[1]);
  const width = x(x.domain[1]) - left;
  const height = y(y.domain[0]) - top;
  // Before the plot has been measured it can be narrower than its margins.
  if (!(width > 0 && height > 0)) return null;
  return (
    <image
      ref={ref}
      x={left}
      y={top}
      width={width}
      height={height}
      preserveAspectRatio="none"
      aria-hidden
    />
  );
}

/** The line where the field equals `level`, as one path. */
function Contour({
  field,
  nx,
  ny,
  level,
}: {
  field: Float32Array;
  nx: number;
  ny: number;
  level: number;
}) {
  const { x, y } = usePlot();
  const segments = useMemo(() => {
    // Grid index units: only the counts of xs and ys matter here.
    const grid = { xs: linspace(0, 1, nx), ys: linspace(0, 1, ny), values: Array.from(field) };
    return marchingSquares(grid, level);
  }, [field, nx, ny, level]);
  const [x0, x1] = x.domain;
  const [y0, y1] = y.domain;
  const px = (i: number) => x(x0 + ((x1 - x0) * i) / (nx - 1)).toFixed(1);
  const py = (j: number) => y(y0 + ((y1 - y0) * j) / (ny - 1)).toFixed(1);
  return (
    <path
      aria-hidden
      fill="none"
      stroke="var(--text)"
      strokeWidth={2}
      strokeLinecap="round"
      d={segments.map(([a, b, c, d]) => `M${px(a)},${py(b)}L${px(c)},${py(d)}`).join('')}
    />
  );
}

/** Class 0 is a circle and class 1 a triangle. Training points are filled, validation points hollow. */
export function PointMarker({
  label,
  held,
  r = 4.5,
}: {
  label: number;
  held: boolean;
  r?: number;
}) {
  const color = label === 1 ? 'var(--output)' : 'var(--input)';
  const paint = held
    ? { fill: 'var(--surface)', stroke: color, strokeWidth: 2 }
    : { fill: color, stroke: 'var(--surface)', strokeWidth: 1 };
  return label === 1 ? (
    <path d={`M0,${-r * 1.35}L${r * 1.2},${r * 0.8}L${-r * 1.2},${r * 0.8}Z`} {...paint} />
  ) : (
    <circle r={r} {...paint} />
  );
}

const Points = memo(function Points({ data }: { data: Dataset }) {
  const { x, y } = usePlot();
  return (
    <g aria-hidden>
      {([data.train, data.validation] as const).map((set, held) =>
        set.x.map(([a, b], i) => (
          <g key={`${held}-${i}`} transform={`translate(${x(a)},${y(b)})`}>
            <PointMarker label={set.y[i] ?? 0} held={held === 1} />
          </g>
        )),
      )}
    </g>
  );
});

/** A click or tap anywhere on the plot moves the probe there. */
function ProbeArea({ onProbe }: { onProbe: (p: [number, number]) => void }) {
  const { x, y, locate } = usePlot();
  return (
    <rect
      x={x(x.domain[0])}
      y={y(y.domain[1])}
      width={x(x.domain[1]) - x(x.domain[0])}
      height={y(y.domain[0]) - y(y.domain[1])}
      fill="transparent"
      aria-hidden
      onClick={(e) => {
        const [a, b] = locate(e);
        onProbe([Number(a.toFixed(2)), Number(b.toFixed(2))]);
      }}
    />
  );
}

/**
 * What a two-input network computes across a square of its input plane. With kind "probability",
 * green is class 1, blue is class 0, pale is undecided and the line is where the probability is 0.5.
 * With kind "activation", teal is positive, grey is negative and the line is 0.
 */
export function DecisionBoundary({
  title,
  field,
  nx,
  ny,
  extent,
  kind = 'probability',
  data,
  probe,
  onProbe,
  maxSize = 480,
  children,
}: {
  /** Describes the picture in words, for screen readers. */
  title: string;
  /** values[j * nx + i] at the i-th x1 and j-th x2, both increasing. */
  field: Float32Array;
  nx: number;
  ny: number;
  /** Both axes run from -extent to extent. */
  extent: number;
  kind?: 'probability' | 'activation';
  data?: Dataset;
  probe?: [number, number];
  onProbe?: (p: [number, number]) => void;
  maxSize?: number;
  /** Extra marks drawn over the field and the points, using usePlot(). */
  children?: ReactNode;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(maxSize);
  const size = Math.min(width, maxSize);
  const height = Math.max(120, Math.round(size - MARGIN_X) + MARGIN_Y);
  const domain = useMemo(() => [-extent, extent] as const, [extent]);
  const peak = useMemo(
    () => (kind === 'probability' ? 1 : field.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9)),
    [field, kind],
  );
  return (
    <div ref={ref} className="w-full min-w-0">
      <div className="mx-auto" style={{ maxWidth: maxSize }}>
        <Plot
          title={title}
          x={domain}
          y={domain}
          height={height}
          xLabel="x₁"
          yLabel="x₂"
          underlay={<Field field={field} nx={nx} ny={ny} kind={kind} peak={peak} />}
        >
          <Contour field={field} nx={nx} ny={ny} level={kind === 'probability' ? 0.5 : 0} />
          {onProbe && <ProbeArea onProbe={onProbe} />}
          {data && <Points data={data} />}
          {children}
          {probe && onProbe && (
            <DragHandle at={probe} onMove={onProbe} label="Probe point" role="hidden" step={0.05} />
          )}
        </Plot>
      </div>
    </div>
  );
}
