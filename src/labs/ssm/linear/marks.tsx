import { usePlot } from '@/components/plot/Plot';

export type Shape = 'circle' | 'triangle' | 'square';

const path = (shape: Shape) =>
  shape === 'triangle'
    ? 'M0,-6L5.5,4L-5.5,4Z'
    : shape === 'square'
      ? 'M-4.5,-4.5H4.5V4.5H-4.5Z'
      : 'M-4.5,0a4.5,4.5 0 1,0 9,0a4.5,4.5 0 1,0 -9,0';

/** A data point whose shape, not only colour, says which series it belongs to. */
export function Marker({
  at: [a, b],
  shape,
  color,
  hollow = false,
}: {
  at: readonly [number, number];
  shape: Shape;
  color: string;
  hollow?: boolean;
}) {
  const { x, y } = usePlot();
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return (
    <path
      d={path(shape)}
      transform={`translate(${x(a)},${Math.max(-1e4, Math.min(1e4, y(b)))})`}
      fill={hollow ? 'var(--surface)' : color}
      stroke={color}
      strokeWidth={2}
    />
  );
}

/** Key for markers, matching the shapes above. */
export function MarkerKey({
  items,
}: {
  items: { label: string; color: string; shape?: Shape; hollow?: boolean }[];
}) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-2">
          <svg width={26} height={14} aria-hidden>
            {i.shape ? (
              <path
                d={path(i.shape)}
                transform="translate(13,7)"
                fill={i.hollow ? 'var(--surface)' : i.color}
                stroke={i.color}
                strokeWidth={2}
              />
            ) : (
              <line x1={1} x2={25} y1={7} y2={7} stroke={i.color} strokeWidth={3} />
            )}
          </svg>
          {i.label}
        </li>
      ))}
    </ul>
  );
}

/** A value drawn as a vertical line from zero. */
export function Stem({
  at: [a, b],
  color,
  width = 4,
  opacity,
}: {
  at: readonly [number, number];
  color: string;
  width?: number;
  opacity?: number;
}) {
  const { x, y } = usePlot();
  if (!Number.isFinite(b)) return null;
  return (
    <line
      x1={x(a)}
      x2={x(a)}
      y1={y(0)}
      y2={y(b)}
      stroke={color}
      strokeWidth={width}
      opacity={opacity}
    />
  );
}

/** Vertical guide at one x value. */
export function Guide({ at }: { at: number }) {
  const { x, y } = usePlot();
  return (
    <line
      x1={x(at)}
      x2={x(at)}
      y1={y(y.domain[0])}
      y2={y(y.domain[1])}
      stroke="var(--muted)"
      strokeWidth={1.5}
      strokeDasharray="4 4"
    />
  );
}

/** A symmetric y domain that holds every value, never smaller than ±min. */
export const symmetric = (values: readonly number[], min = 1): [number, number] => {
  const peak = Math.max(min, ...values.filter(Number.isFinite).map(Math.abs)) * 1.15;
  return [-peak, peak];
};
