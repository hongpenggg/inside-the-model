/** The parts every loss lab shares, so the eight labs read as one instrument. */
import type { KeyboardEvent, PointerEvent, ReactNode } from 'react';
import { useActiveOp, type NamedTensor } from '@/components/inspector/store';
import {
  ChartData,
  Dot,
  DragHandle,
  Legend,
  Line,
  Plot,
  type LineStyle,
} from '@/components/plot/Plot';
import { Readout, Readouts, roleColor } from '@/components/ui/misc';
import type { Role } from '@/content/types';
import { at, linspace } from '@/engine/core';
import { cx, fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';

export const tensor = (
  id: string,
  name: string,
  data: readonly number[],
  role: Role,
  operationId?: string,
  labels?: readonly string[],
  axis = 'element',
): NamedTensor => ({
  id,
  name,
  shape: [data.length],
  axes: [axis],
  data,
  role,
  operationId,
  colLabels: labels,
});

/**
 * Picture first, then the loss, then numbers per element and the loss curve. `loss` is always
 * labelled "Loss".
 */
export function LossLayout({
  controls,
  picture,
  loss,
  lossHint,
  readouts,
  table,
  curve,
  children,
}: {
  controls: ReactNode;
  picture: ReactNode;
  loss: number;
  lossHint?: string;
  readouts?: ReactNode;
  table?: ReactNode;
  curve?: ReactNode;
  /** Explanations under everything else. */
  children?: ReactNode;
}) {
  return (
    <LabLayout
      controls={controls}
      footer={
        <>
          {table}
          {curve}
          {children}
        </>
      }
    >
      {picture}
      <div aria-live="polite">
        <Readouts>
          <Readout label="Loss" value={fmt(loss, 4)} role="loss" hint={lossHint} />
          {readouts}
        </Readouts>
      </div>
    </LabLayout>
  );
}

export interface Column {
  header: string;
  role?: Role;
  operationId?: string;
}

/** One row per element. Choosing a row picks the element the curve varies. */
export function ElementTable({
  caption,
  columns,
  rows,
  selected,
  onSelect,
}: {
  caption: string;
  columns: Column[];
  rows: { label: string; cells: ReactNode[] }[];
  selected?: number;
  onSelect?: (row: number) => void;
}) {
  const [activeOp] = useActiveOp();
  return (
    <div className="max-w-full overflow-x-auto" tabIndex={0} role="group" aria-label={caption}>
      <table className="w-full font-mono text-sm tabular-nums">
        <caption className="mb-1 text-left font-sans font-semibold">{caption}</caption>
        <thead className="font-sans text-muted">
          <tr>
            <th scope="col" className="py-1 text-left font-medium">
              <span className="sr-only">Element</span>
            </th>
            {columns.map((c) => (
              <th
                key={c.header}
                scope="col"
                className={cx(
                  'px-2 py-1 text-right font-medium',
                  c.operationId && c.operationId === activeOp && 'bg-raised text-text',
                )}
              >
                {c.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.label} className="border-t border-line">
              <th scope="row" className="py-0.5 text-left font-sans font-medium">
                {onSelect ? (
                  <button
                    type="button"
                    aria-pressed={selected === i}
                    onClick={() => onSelect(i)}
                    className="min-h-9 rounded-md border border-transparent px-2 text-left whitespace-nowrap hover:border-line-strong aria-pressed:border-text aria-pressed:bg-raised"
                  >
                    {r.label}
                  </button>
                ) : (
                  <span className="inline-flex min-h-9 items-center">{r.label}</span>
                )}
              </th>
              {r.cells.map((cell, j) => {
                const c = columns[j];
                return (
                  <td
                    key={j}
                    className={cx(
                      'px-2 py-0.5 text-right whitespace-nowrap',
                      c?.operationId && c.operationId === activeOp && 'bg-raised',
                    )}
                    style={c?.role && { color: roleColor(c.role) }}
                  >
                    {cell}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export interface Series {
  label: string;
  f: (x: number) => number;
  role?: Role;
  style?: LineStyle;
}

/** Loss (or gradient) as one input varies, with the current point marked. */
export function LossCurve({
  heading,
  xLabel,
  x: domain,
  yDomain,
  series,
  current,
  onMove,
  moveLabel,
  step = 0.1,
  tangent,
  note,
}: {
  heading: string;
  xLabel: string;
  x: readonly [number, number];
  yDomain?: readonly [number, number];
  series: Series[];
  /** Position of the current value. It is marked on the first series. */
  current: number;
  onMove?: (x: number) => void;
  moveLabel?: string;
  step?: number;
  /** Slope of a tangent drawn at the current point. */
  tangent?: number;
  note?: ReactNode;
}) {
  const xs = linspace(domain[0], domain[1], 241);
  const sampled = series.map((s) => xs.map((x): [number, number] => [x, s.f(x)]));
  const finite = sampled
    .flat()
    .map(([, y]) => y)
    .filter(Number.isFinite);
  const [lo, hi] = yDomain ?? [Math.min(0, ...finite), Math.min(60, Math.max(1, ...finite) * 1.08)];
  const main = at(series, 0);
  const y = main.f(current);
  const clamped: [number, number] = [
    Math.min(domain[1], Math.max(domain[0], current)),
    Math.min(hi, Math.max(lo, y)),
  ];
  const off = clamped[0] !== current || clamped[1] !== y;
  const reach = (domain[1] - domain[0]) * 0.14;
  return (
    <figure className="space-y-2">
      <figcaption className="font-semibold">{heading}</figcaption>
      <Plot title={heading} x={domain} y={[lo, hi]} height={260} xLabel={xLabel}>
        {sampled.map((points, i) => (
          <Line
            key={at(series, i).label}
            points={points}
            role={at(series, i).role}
            style={at(series, i).style}
          />
        ))}
        {tangent !== undefined && !off && (
          <Line
            points={[
              [current - reach, y - reach * tangent],
              [current + reach, y + reach * tangent],
            ]}
            role="grad"
            width={3}
          />
        )}
        {!off && (
          <Line
            points={[
              [current, lo],
              [current, y],
            ]}
            style="dotted"
            width={1.5}
          />
        )}
        {onMove ? (
          <DragHandle
            at={clamped}
            axis="x"
            label={moveLabel ?? `Point on the curve, ${xLabel}`}
            role={main.role}
            step={step}
            bounds={[domain[0], domain[1], lo, hi]}
            onMove={([v]) => onMove(v)}
          />
        ) : (
          <Dot at={clamped} role={main.role} r={6} />
        )}
      </Plot>
      <Legend
        items={[
          ...series,
          ...(tangent === undefined
            ? []
            : [{ label: 'Tangent: the gradient', role: 'grad' as const }]),
        ]}
      />
      {off && (
        <p className="text-sm text-muted">
          The current point ({fmt(current, 2)}, {fmt(y, 2)}) is outside this window, so the marker
          sits on its edge.
        </p>
      )}
      {note}
      <ChartData
        caption={heading}
        columns={[xLabel, ...series.map((s) => s.label)]}
        rows={linspace(domain[0], domain[1], 13).map((x) => [x, ...series.map((s) => s.f(x))])}
      />
    </figure>
  );
}

/**
 * A row of vertical bars that are also sliders: drag one, or focus it and use the arrow keys (Shift
 * moves ten times as far, Home and End go to the limits). Without onChange the bars are read-only.
 */
export function DragBars({
  title,
  items,
  min,
  max,
  step = 0.1,
  role,
  digits = 2,
  onChange,
  selected,
  onSelect,
  marked,
  markLabel = 'target',
  height = 180,
}: {
  title: string;
  items: { label: string; value: number; name?: string }[];
  min: number;
  max: number;
  step?: number;
  role: Role;
  digits?: number;
  onChange?: (index: number, value: number) => void;
  selected?: number;
  onSelect?: (index: number) => void;
  /** A bar to label as the target. */
  marked?: number;
  markLabel?: string;
  height?: number;
}) {
  const span = max - min;
  const position = (v: number) => (Math.min(max, Math.max(min, v)) - min) / span;
  const zero = position(0);
  const snap = (v: number) =>
    Number(Math.min(max, Math.max(min, Math.round(v / step) * step)).toFixed(6));
  return (
    <div role="group" aria-label={title} className="min-w-0">
      <p className="mb-1 text-sm font-semibold" style={{ color: roleColor(role) }}>
        {title}
      </p>
      <div className="flex items-start gap-1.5">
        {items.map((item, i) => {
          const share = position(item.value);
          const set = (v: number) => onChange?.(i, snap(v));
          const onPointer = (e: PointerEvent<HTMLDivElement>) => {
            if (e.type === 'pointerdown') {
              e.currentTarget.setPointerCapture?.(e.pointerId);
              e.currentTarget.focus();
              onSelect?.(i);
            } else if (!e.currentTarget.hasPointerCapture?.(e.pointerId)) return;
            const box = e.currentTarget.getBoundingClientRect();
            if (box.height > 0) set(max - ((e.clientY - box.top) / box.height) * span);
          };
          const onKeyDown = (e: KeyboardEvent) => {
            const k = step * (e.shiftKey ? 10 : 1);
            const next = {
              ArrowUp: item.value + k,
              ArrowRight: item.value + k,
              ArrowDown: item.value - k,
              ArrowLeft: item.value - k,
              Home: min,
              End: max,
            }[e.key];
            if (next === undefined) return;
            e.preventDefault();
            onSelect?.(i);
            set(next);
          };
          const name = item.name ?? `${title}, ${item.label}`;
          return (
            <div key={item.label} className="min-w-0 flex-1 text-center text-sm">
              <div className="font-mono tabular-nums">{fmt(item.value, digits)}</div>
              <div
                {...(onChange
                  ? {
                      role: 'slider',
                      tabIndex: 0,
                      'aria-label': name,
                      'aria-orientation': 'vertical' as const,
                      'aria-valuemin': min,
                      'aria-valuemax': max,
                      'aria-valuenow': item.value,
                      'aria-valuetext': fmt(item.value, digits),
                      onPointerDown: onPointer,
                      onPointerMove: onPointer,
                      onKeyDown,
                      onFocus: () => onSelect?.(i),
                    }
                  : { role: 'img', 'aria-label': `${name}: ${fmt(item.value, digits)}` })}
                className={cx(
                  'relative mx-auto w-full max-w-16 rounded-md bg-raised',
                  onChange && 'cursor-ns-resize touch-none',
                  selected === i && 'outline-2 outline-line-strong',
                  'focus-visible:outline-2 focus-visible:outline-text',
                )}
                style={{ height }}
              >
                <span
                  aria-hidden
                  className="absolute inset-x-1.5 rounded-sm"
                  style={{
                    bottom: `${Math.min(share, zero) * 100}%`,
                    height: `${Math.abs(share - zero) * 100}%`,
                    background: roleColor(role),
                    opacity: 0.75,
                  }}
                />
                {min < 0 && max > 0 && (
                  <span
                    aria-hidden
                    className="absolute inset-x-0 h-px bg-line-strong"
                    style={{ bottom: `${zero * 100}%` }}
                  />
                )}
                {onChange && (
                  <span
                    aria-hidden
                    className="absolute inset-x-1 h-1.5 translate-y-1/2 rounded-full"
                    style={{ bottom: `${share * 100}%`, background: roleColor(role) }}
                  />
                )}
              </div>
              <div className="mt-1 font-semibold">{item.label}</div>
              {marked !== undefined && (
                <div className="text-input">{marked === i ? markLabel : '\u00a0'}</div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
