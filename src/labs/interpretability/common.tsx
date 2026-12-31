import type { ReactNode } from 'react';
import { NumberInput } from '@/components/controls';
import { useActiveOp } from '@/components/inspector/store';
import { Callout, roleColor } from '@/components/ui/misc';
import type { Role } from '@/content/types';
import { ablatedLogits, score, type ToyModel, type Unit } from '@/engine/interpretability';
import { cx, fmt } from '@/lib/format';

export const percent = (v: number, digits = 0) => `${fmt(100 * v, digits)}%`;

export const unitId = ({ layer, unit }: Unit) => `${layer}:${unit}`;
export const parseUnit = (id: string): Unit => {
  const [layer = 1, unit = 0] = id.split(':').map(Number);
  return { layer, unit };
};

export function unitName(model: ToyModel, { layer, unit }: Unit): string {
  if (layer === 0) return model.featureNames[unit] ?? `input ${unit + 1}`;
  if (layer === model.mlp.layers.length) return 'output';
  return `unit ${unit + 1}`;
}

export const NETWORK_OPTIONS = [
  { value: 'rule', label: 'Five inputs' },
  { value: 'plane', label: 'Two inputs, tanh' },
  { value: 'plane-relu', label: 'Two inputs, ReLU' },
] as const;

export const exampleText = (model: ToyModel, x: readonly number[]) =>
  model.featureNames.map((n, i) => `${n} ${fmt(x[i] ?? 0, 2)}`).join(', ');

/** Says in view what was trained, on what, and what the lab does not show. */
export function StudyNote({
  model,
  seed,
  limit,
}: {
  model: ToyModel;
  seed?: number;
  limit: string;
}) {
  const { accuracy } = score(ablatedLogits(model.mlp, model.test.x), model.test.y);
  return (
    <Callout title="An illustrative experiment on synthetic data">
      <p className="text-sm">
        A network of sizes {model.mlp.sizes.join(', ')}, trained in your browser
        {seed === undefined ? '' : ` from weight seed ${seed}`} on {model.train.x.length} synthetic
        examples: {model.rule}. It gets {percent(accuracy, 1)} of {model.test.x.length} held-out
        examples right. {limit}
      </p>
    </Callout>
  );
}

export function WeightSeed({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  return (
    <NumberInput
      label="Weight seed"
      value={value}
      min={0}
      max={999_999}
      integer
      onChange={onChange}
      className="w-32"
    />
  );
}

/** A titled part of a lab, outlined while one of its operations is selected. */
export function Panel({
  title,
  ops = [],
  children,
}: {
  title: string;
  ops?: string[];
  children: ReactNode;
}) {
  const [activeOp] = useActiveOp();
  return (
    <section
      className={cx(
        'min-w-0 space-y-2 rounded-md',
        activeOp !== null && ops.includes(activeOp) && 'outline-2 outline-offset-4 outline-text',
      )}
    >
      <h3 className="text-base font-semibold">{title}</h3>
      {children}
    </section>
  );
}

/** Labelled bars from a centre line: right is positive, left is negative and striped. */
export function SignedBars({
  label,
  items,
  peak,
  digits = 3,
  role = 'output',
  positive = false,
}: {
  label: string;
  items: readonly { name: string; value: number }[];
  /** Magnitude of a full-length bar. Defaults to the largest here. */
  peak?: number;
  digits?: number;
  role?: Role;
  /** For values that cannot be negative: bars start at the left edge and use the full width. */
  positive?: boolean;
}) {
  const full = positive ? 100 : 50;
  const top = peak ?? Math.max(1e-12, ...items.map((i) => Math.abs(i.value)));
  const color = roleColor(role);
  return (
    <ul aria-label={label} className="space-y-1 text-sm">
      {items.map(({ name, value }) => {
        const width = `${Math.min(full, (full * Math.abs(value)) / top)}%`;
        return (
          <li key={name} className="grid grid-cols-[5rem_minmax(0,1fr)_4.5rem] items-center gap-2">
            <span>{name}</span>
            <span aria-hidden className="relative h-4 rounded-sm bg-bg">
              {!positive && <span className="absolute inset-y-0 left-1/2 w-px bg-line-strong" />}
              <span
                className="absolute inset-y-0.5"
                style={{
                  width,
                  left: value >= 0 ? (positive ? 0 : '50%') : undefined,
                  right: value < 0 ? '50%' : undefined,
                  background:
                    value >= 0
                      ? color
                      : `repeating-linear-gradient(135deg, ${color} 0 3px, transparent 3px 6px)`,
                }}
              />
            </span>
            <span className="text-right font-mono tabular-nums">{fmt(value, digits)}</span>
          </li>
        );
      })}
    </ul>
  );
}
