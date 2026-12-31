import { ParameterSlider, type Option } from '@/components/controls';
import { ChartData, Line, Plot, PlotLabel, usePlot, Dot } from '@/components/plot/Plot';
import { Callout } from '@/components/ui/misc';
import { surfaceIds, surfaces, type Surface } from '@/engine/calculus';
import {
  OPTIMIZER_KINDS,
  OPTIMIZER_LABELS,
  type OptimizerKind,
  type RunStatus,
} from '@/engine/optimizers';
import { fmt, fmtVec } from '@/lib/format';

export const surfaceOptions: Option<string>[] = surfaces.map((s) => ({
  value: s.id,
  label: s.label,
}));
export { surfaceIds };

export const optimizerOptions = OPTIMIZER_KINDS.map((k) => ({
  value: k,
  label: OPTIMIZER_LABELS[k],
}));

/** Learning rates that behave reasonably on each surface from its usual start. */
const RATES: Record<string, Record<OptimizerKind, number>> = {
  bowl: { sgd: 0.1, momentum: 0.02, rmsprop: 0.1, adam: 0.2, adamw: 0.2 },
  valley: { sgd: 0.2, momentum: 0.03, rmsprop: 0.1, adam: 0.2, adamw: 0.2 },
  saddle: { sgd: 0.1, momentum: 0.02, rmsprop: 0.05, adam: 0.1, adamw: 0.1 },
  himmelblau: { sgd: 0.01, momentum: 0.003, rmsprop: 0.05, adam: 0.1, adamw: 0.1 },
  rosenbrock: { sgd: 0.001, momentum: 0.001, rmsprop: 0.02, adam: 0.3, adamw: 0.3 },
};
export const defaultRate = (surface: string, kind: OptimizerKind) => RATES[surface]?.[kind] ?? 0.01;

/** Where a surface's runs start. The saddle starts just off its ridge so that the escape shows. */
export function defaultStart(s: Surface): { x: number; y: number } {
  const [x, y] = s.id === 'saddle' ? [2.5, 0.01] : s.start;
  return { x, y };
}

export function LearningRateSlider({
  value,
  onChange,
  label = 'Learning rate',
}: {
  value: number;
  onChange: (v: number) => void;
  label?: string;
}) {
  return (
    <ParameterSlider
      label={label}
      value={value}
      min={0.0001}
      max={2}
      log
      digits={4}
      onChange={onChange}
    />
  );
}

/** The run's outcome in words. A diverged run is always announced. */
export function RunStatusNote({
  status,
  steps,
  finalGradient,
}: {
  status: RunStatus;
  steps: number;
  finalGradient: readonly number[];
}) {
  if (status.kind === 'diverged')
    return (
      <Callout tone="warning" title={`This run diverged at step ${status.step}`}>
        <p>
          It was stopped because {status.reason}. Lower the learning rate, or on the saddle notice
          that the loss has no lowest value.
        </p>
      </Callout>
    );
  return (
    <p className="text-sm" data-testid="run-status">
      {status.kind === 'converged'
        ? `This run converged: after ${status.step} steps the gradient and the step were both below 0.001. A flat point need not be a minimum.`
        : `Still running after ${steps} steps, with gradient length ${fmt(Math.hypot(...finalGradient), 3)}.`}
    </p>
  );
}

export const DASHES = [undefined, '9 5', '2 5', '14 4 2 4', '5 3'];
export const MARKS = ['circle', 'square', 'triangle', 'diamond', 'cross'] as const;
export type Mark = (typeof MARKS)[number];

const SHAPES: Record<Mark, string> = {
  circle: 'M-4,0a4,4 0 1,0 8,0a4,4 0 1,0 -8,0',
  square: 'M-4,-4h8v8h-8z',
  triangle: 'M0,-5L5,4L-5,4Z',
  diamond: 'M0,-5.5L5.5,0L0,5.5L-5.5,0Z',
  cross: 'M-4,-4L4,4M4,-4L-4,4',
};

export function markPath(mark: Mark) {
  return SHAPES[mark];
}

/** A path distinguished by dash pattern and marker shape, not by colour. */
export function SeriesPath({
  points,
  dash,
  mark,
  color,
  width = 2.5,
  every,
}: {
  points: readonly (readonly [number, number])[];
  dash?: string;
  mark: Mark;
  color: string;
  width?: number;
  every?: number;
}) {
  const { x, y } = usePlot();
  const clamp = (v: number) => Math.max(-1e4, Math.min(1e4, v));
  const at = points.map(([a, b]) => [clamp(x(a)), clamp(y(b))] as const);
  const stride = every ?? Math.max(1, Math.round(points.length / 10));
  return (
    <g>
      <path
        d={at.map(([a, b], i) => `${i ? 'L' : 'M'}${a.toFixed(1)},${b.toFixed(1)}`).join('')}
        fill="none"
        stroke={color}
        strokeWidth={width}
        strokeDasharray={dash}
        strokeLinejoin="round"
      />
      {at.map(([a, b], i) =>
        i > 0 && (i % stride === 0 || i === at.length - 1) ? (
          <path
            key={i}
            d={SHAPES[mark]}
            transform={`translate(${a},${b})`}
            fill={mark === 'cross' ? 'none' : color}
            stroke={color}
            strokeWidth={2}
          />
        ) : null,
      )}
    </g>
  );
}

export function SeriesLegend({
  items,
}: {
  items: { label: string; dash?: string; mark: Mark; color: string }[];
}) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm">
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-2">
          <svg width={40} height={12} aria-hidden>
            <line
              x1={1}
              x2={39}
              y1={6}
              y2={6}
              stroke={i.color}
              strokeWidth={2.5}
              strokeDasharray={i.dash}
            />
            <path
              d={SHAPES[i.mark]}
              transform="translate(20,6)"
              fill={i.mark === 'cross' ? 'none' : i.color}
              stroke={i.color}
              strokeWidth={2}
            />
          </svg>
          {i.label}
        </li>
      ))}
    </ul>
  );
}

export interface Series {
  label: string;
  values: readonly number[];
  dash?: string;
  mark?: Mark;
  color?: string;
}

/**
 * Loss (or any per-step quantity) against step number. Positive values spanning more than three
 * powers of ten are drawn on a log scale, and the title and axis say so.
 */
export function StepChart({
  title,
  quantity = 'loss',
  series,
  current,
  height = 220,
  log: forceLog,
  labels = false,
  threshold,
  emphasise = false,
}: {
  title: string;
  quantity?: string;
  series: Series[];
  /** Step to mark on the first series. */
  current?: number;
  height?: number;
  log?: boolean;
  /** Write each series name beside its line. */
  labels?: boolean;
  /** A horizontal reference line. */
  threshold?: { value: number; label: string };
  emphasise?: boolean;
}) {
  const all = series.flatMap((s) => s.values).filter(Number.isFinite);
  const max = all.reduce((a, b) => Math.max(a, b), 0);
  const min = all.reduce((a, b) => Math.min(a, b), max);
  const FLOOR = 1e-6;
  const log = forceLog ?? (min >= 0 && max > 1000 * Math.max(min, FLOOR));
  const tx = (v: number) => (log ? Math.log10(Math.max(FLOOR, v)) : Math.max(-1e4, v));
  const shown = all.map(tx);
  if (threshold) shown.push(tx(threshold.value));
  let lo = shown.reduce((a, b) => Math.min(a, b), Infinity);
  let hi = shown.reduce((a, b) => Math.max(a, b), -Infinity);
  if (!(hi > lo)) [lo, hi] = [lo - 1, lo + 1];
  const pad = (hi - lo) * 0.08;
  const n = Math.max(1, ...series.map((s) => s.values.length - 1));
  const first = series[0];
  const name = `${title}${log ? `, as the power of ten of the ${quantity}` : ''}`;
  return (
    <div className="min-w-0">
      <h4 className="text-sm font-semibold">{name}</h4>
      <Plot title={name} x={[0, n]} y={[lo - pad, hi + pad]} height={height} xLabel="step">
        {threshold && (
          <>
            <Line
              points={[
                [0, tx(threshold.value)],
                [n, tx(threshold.value)],
              ]}
              color="var(--text)"
              width={1.5}
              style="dotted"
            />
            <PlotLabel at={[n * 0.74, tx(threshold.value)]} dy={-6}>
              {threshold.label}
            </PlotLabel>
          </>
        )}
        {series.map((s) => (
          <SeriesPath
            key={s.label}
            points={s.values.map((v, i) => [i, tx(v)] as const)}
            dash={s.dash}
            mark={s.mark ?? 'circle'}
            color={s.color ?? 'var(--loss)'}
            every={s.mark ? undefined : Infinity}
          />
        ))}
        {labels &&
          series.map((s, k) => {
            // Staggered along and either side of the lines, so that names do not collide.
            const i = Math.round((s.values.length - 1) * (0.04 + 0.22 * k));
            return (
              <PlotLabel key={s.label} at={[i, tx(s.values[i] ?? 0)]} dx={4} dy={k % 2 ? 22 : -10}>
                {s.label}
              </PlotLabel>
            );
          })}
        {current !== undefined && first?.values[current] !== undefined && (
          <Dot
            at={[current, tx(first.values[current])]}
            color={first.color ?? 'var(--loss)'}
            r={emphasise ? 9 : 6}
          />
        )}
      </Plot>
      <ChartData
        caption={`${title}, value at each step`}
        columns={['Step', ...series.map((s) => s.label)]}
        rows={Array.from({ length: n + 1 }, (_, i) => [
          String(i),
          ...series.map((s) => (s.values[i] === undefined ? 'stopped' : fmt(s.values[i], 4))),
        ])}
      />
    </div>
  );
}

export const pointText = (p: readonly number[]) => fmtVec(p, 3);
