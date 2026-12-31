import { useId, useMemo, type ReactNode } from 'react';
import { levelPosition, marchingSquares, quantileLevels, sampleGrid } from '@/engine/calculus';
import { useWidth } from '@/lib/hooks';
import { Plot, usePlot } from './Plot';

/** Space Plot keeps for axis labels, in pixels. */
const MARGIN_X = 54 + 14;
const MARGIN_Y = 14 + 42;

/** An 8-bit grey picture as a data URL, rows given from the bottom of the picture upwards. */
function greyBitmap(width: number, height: number, grey: (i: number, row: number) => number) {
  const rowBytes = Math.ceil((width * 3) / 4) * 4;
  const bytes = new Uint8Array(54 + rowBytes * height);
  const header = new DataView(bytes.buffer);
  bytes.set([0x42, 0x4d]);
  header.setUint32(2, bytes.length, true);
  header.setUint32(10, 54, true);
  header.setUint32(14, 40, true);
  header.setInt32(18, width, true);
  header.setInt32(22, height, true);
  header.setUint16(26, 1, true);
  header.setUint16(28, 24, true);
  for (let row = 0; row < height; row++)
    for (let i = 0; i < width; i++) {
      const at = 54 + row * rowBytes + i * 3;
      bytes.fill(Math.round(255 * grey(i, row)), at, at + 3);
    }
  let binary = '';
  for (const b of bytes) binary += String.fromCharCode(b);
  return `data:image/bmp;base64,${btoa(binary)}`;
}

/**
 * Heat and contour lines, both in grid coordinates and scaled to the plot by one transform, so nothing
 * is recomputed when the plot is resized or a mark on top of it moves.
 */
function Field({ image, lines, nx, ny }: { image: string; lines: string; nx: number; ny: number }) {
  const { x, y } = usePlot();
  const id = useId();
  // Maps grid indices onto the pixels of the plot.
  const sx = (x(x.domain[1]) - x(x.domain[0])) / (nx - 1);
  const sy = (y(y.domain[1]) - y(y.domain[0])) / (ny - 1);
  return (
    <g
      aria-hidden
      data-testid="contour-field"
      transform={`matrix(${sx} 0 0 ${sy} ${x(x.domain[0])} ${y(y.domain[0])})`}
    >
      <mask id={id}>
        <image href={image} x={-0.5} y={-0.5} width={nx} height={ny} preserveAspectRatio="none" />
      </mask>
      <rect width={nx - 1} height={ny - 1} fill="var(--loss)" opacity={0.5} mask={`url(#${id})`} />
      <path
        d={lines}
        fill="none"
        stroke="var(--text)"
        strokeOpacity={0.3}
        strokeWidth={1}
        vectorEffect="non-scaling-stroke"
      />
    </g>
  );
}

/**
 * Filled contour plot of f over a rectangle, pale where f is low and rose where it is high. Levels come
 * from quantiles of f, so steep and flat regions both stay readable. Children are Plot marks drawn on
 * top. Keep `f` and the domains referentially stable: the field is recomputed only when they change.
 *
 * With `equalAspect` one unit is as long in x as in y, so a gradient crosses contours at right angles.
 */
export function ContourPlot({
  title,
  f,
  xDomain,
  yDomain,
  xLabel = 'x',
  yLabel = 'y',
  maxHeight = 460,
  equalAspect = true,
  levels,
  resolution = 121,
  children,
}: {
  /** Describes what the chart shows, for screen readers. */
  title: string;
  f: (x: number, y: number) => number;
  xDomain: readonly [number, number];
  yDomain: readonly [number, number];
  xLabel?: string;
  yLabel?: string;
  maxHeight?: number;
  equalAspect?: boolean;
  /** Contour values, increasing. Defaults to quantiles of f. */
  levels?: readonly number[];
  /** Grid points along each axis. */
  resolution?: number;
  children?: ReactNode;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [x0, x1] = xDomain;
  const [y0, y1] = yDomain;
  const field = useMemo(() => {
    const grid = sampleGrid(f, [x0, x1], [y0, y1], resolution, resolution);
    const used = levels ?? quantileLevels(grid.values);
    const finite = grid.values.filter(Number.isFinite);
    const min = finite.reduce((a, b) => Math.min(a, b), Infinity);
    const max = finite.reduce((a, b) => Math.max(a, b), -Infinity);
    const image = greyBitmap(resolution, resolution, (i, row) => {
      // The picture is flipped vertically by the transform, so its bottom row is the last grid row.
      const v = grid.values[(resolution - 1 - row) * resolution + i] ?? NaN;
      return levelPosition(v, used, min, max);
    });
    const lines = used
      .flatMap((level) => marchingSquares(grid, level))
      .map(([a, b, c, d]) => `M${a.toFixed(2)} ${b.toFixed(2)}L${c.toFixed(2)} ${d.toFixed(2)}`)
      .join('');
    return { image, lines };
  }, [f, x0, x1, y0, y1, resolution, levels]);

  const ratio = (y1 - y0) / (x1 - x0);
  const maxWidth = equalAspect ? (maxHeight - MARGIN_Y) / ratio + MARGIN_X : undefined;
  const plotWidth = Math.min(width, maxWidth ?? width);
  const height = equalAspect
    ? Math.round(Math.max(1, plotWidth - MARGIN_X) * ratio) + MARGIN_Y
    : maxHeight;

  return (
    <div ref={ref} className="w-full min-w-0">
      <div className="mx-auto" style={{ maxWidth }}>
        <Plot
          title={title}
          x={xDomain}
          y={yDomain}
          height={height}
          xLabel={xLabel}
          yLabel={yLabel}
          underlay={<Field {...field} nx={resolution} ny={resolution} />}
        >
          {children}
        </Plot>
      </div>
    </div>
  );
}
