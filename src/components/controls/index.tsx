import { Dices, Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react';
import { useId, useState, type CSSProperties, type ReactNode } from 'react';
import type { Role } from '@/content/types';
import { cx, fmt } from '@/lib/format';
import type { Playback } from '@/lib/hooks';
import { Button, IconButton } from '../ui/Button';
import { roleColor } from '../ui/misc';

/** Related controls under one visible heading. */
export function ControlGroup({ title, children }: { title: string; children: ReactNode }) {
  return (
    <fieldset className="min-w-0 space-y-4">
      <legend className="mb-2 text-base font-semibold">{title}</legend>
      {children}
    </fieldset>
  );
}

/**
 * Slider with a live value. With `log`, the slider moves evenly through powers of ten and min must be
 * above 0. Colour defaults to the parameter role; pass another role when it changes an input.
 */
export function ParameterSlider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  digits = 2,
  log = false,
  role = 'param',
  hint,
  disabled,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  digits?: number;
  log?: boolean;
  role?: Role;
  hint?: string;
  disabled?: boolean;
}) {
  const id = useId();
  const toPos = log ? Math.log10 : (x: number) => x;
  const lo = toPos(min);
  const hi = toPos(max);
  const pos = toPos(value);
  const change = (p: number) => {
    const raw = log ? Number((10 ** p).toPrecision(3)) : p;
    onChange(Math.min(max, Math.max(min, raw)));
  };
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <label htmlFor={id}>{label}</label>
        <output htmlFor={id} className="font-mono tabular-nums" style={{ color: roleColor(role) }}>
          {fmt(value, digits)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        className="slider"
        min={lo}
        max={hi}
        step={log ? (hi - lo) / 200 : (step ?? (max - min) / 100)}
        value={pos}
        disabled={disabled}
        aria-valuetext={fmt(value, digits)}
        aria-describedby={hint ? `${id}-hint` : undefined}
        onChange={(e) => change(e.target.valueAsNumber)}
        style={
          {
            '--fill': `${((pos - lo) / (hi - lo)) * 100}%`,
            '--slider': roleColor(role),
          } as CSSProperties
        }
      />
      {hint && (
        <p id={`${id}-hint`} className="text-sm text-muted">
          {hint}
        </p>
      )}
    </div>
  );
}

/**
 * Typed number with bounds. An invalid entry stays visible with a message, and the last valid value
 * stays in effect.
 */
export function NumberInput({
  label,
  value,
  min,
  max,
  integer = false,
  onChange,
  hideLabel = false,
  className,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  integer?: boolean;
  onChange: (v: number) => void;
  hideLabel?: boolean;
  className?: string;
}) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null);
  // The site prints a true minus sign, so a copied value has one.
  const read = (s: string) => Number(s.replace('\u2212', '-'));
  const check = (s: string) => {
    const v = read(s);
    if (s.trim() === '' || !Number.isFinite(v)) return 'Enter a number.';
    if (v < min || v > max) return `Enter a value from ${min} to ${max}.`;
    if (integer && !Number.isInteger(v)) return 'Enter a whole number.';
    return null;
  };
  const error = draft === null ? null : check(draft);
  return (
    <div className={className}>
      <label htmlFor={id} className={hideLabel ? 'sr-only' : 'mb-1 block text-sm'}>
        {label}
      </label>
      <input
        id={id}
        type="text"
        // The decimal keypad on iOS has no minus key.
        inputMode={min < 0 ? 'text' : 'decimal'}
        value={draft ?? String(Number(value.toFixed(4)))}
        aria-invalid={error !== null}
        aria-describedby={error ? `${id}-error` : undefined}
        onChange={(e) => {
          setDraft(e.target.value);
          if (check(e.target.value) === null) onChange(read(e.target.value));
        }}
        onBlur={() => setDraft(null)}
        className="min-h-10 w-full min-w-0 rounded-md border border-line-strong bg-bg px-2.5 font-mono text-sm tabular-nums aria-invalid:border-loss"
      />
      {error && (
        <p id={`${id}-error`} role="alert" className="mt-1 text-sm text-loss">
          {error}
        </p>
      )}
    </div>
  );
}

export function TextInput({
  label,
  value,
  onChange,
  maxLength = 200,
  hint,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  maxLength?: number;
  hint?: string;
}) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-sm">
        {label}
      </label>
      <input
        id={id}
        value={value}
        maxLength={maxLength}
        onChange={(e) => onChange(e.target.value)}
        aria-describedby={hint ? `${id}-hint` : undefined}
        className="min-h-10 w-full rounded-md border border-line-strong bg-bg px-3 text-base"
      />
      {hint && (
        <p id={`${id}-hint`} className="mt-1 text-sm text-muted">
          {hint}
        </p>
      )}
    </div>
  );
}

export interface Option<T extends string> {
  value: T;
  label: string;
}

export function Select<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: readonly Option<T>[];
  onChange: (v: T) => void;
}) {
  const id = useId();
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-sm">
        {label}
      </label>
      <select
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value as T)}
        className="min-h-10 w-full rounded-md border border-line-strong bg-bg px-2.5 text-sm"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </div>
  );
}

/** Two to five short, mutually exclusive options, all visible. Native radio buttons underneath. */
export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: readonly Option<T>[];
  onChange: (v: T) => void;
}) {
  const name = useId();
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1 text-sm">{label}</legend>
      <div className="inline-flex max-w-full flex-wrap gap-1 rounded-lg bg-bg p-1 ring-1 ring-line">
        {options.map((o) => (
          <label
            key={o.value}
            className={cx(
              'flex min-h-9 cursor-pointer items-center rounded-md px-3 text-sm has-focus-visible:outline-2 has-focus-visible:outline-text',
              o.value === value ? 'bg-raised font-medium text-text' : 'text-muted hover:text-text',
            )}
          >
            <input
              type="radio"
              className="sr-only"
              name={name}
              value={o.value}
              checked={o.value === value}
              onChange={() => onChange(o.value)}
            />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function Toggle({
  label,
  checked,
  onChange,
  hint,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  hint?: string;
}) {
  return (
    <label className="flex min-h-9 cursor-pointer items-start gap-3 text-sm">
      <input
        type="checkbox"
        role="switch"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="peer sr-only"
      />
      <span
        aria-hidden
        className="mt-px flex h-5 w-9 shrink-0 rounded-full bg-line p-0.5 peer-checked:justify-end peer-checked:bg-text peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-text"
      >
        <span className="size-4 rounded-full bg-bg" />
      </span>
      <span>
        {label}
        {hint && <span className="block text-muted">{hint}</span>}
      </span>
    </label>
  );
}

/** Every random choice in a lab comes from this seed, so a run can be repeated exactly. */
export function SeedControl({ value, onChange }: { value: number; onChange: (v: number) => void }) {
  return (
    <div className="flex items-end gap-1">
      <NumberInput
        label="Random seed"
        value={value}
        min={0}
        max={999_999}
        integer
        onChange={onChange}
        className="w-32"
      />
      <IconButton
        label="Use a new random seed"
        onClick={() => onChange(Math.floor(Math.random() * 1_000_000))}
      >
        <Dices size={18} aria-hidden />
      </IconButton>
    </div>
  );
}

const SPEEDS = [0.5, 1, 2, 4];

/** Transport for a trace from usePlayback. `describe` names the current step for everyone. */
export function PlaybackControls({
  playback: p,
  describe,
  unit = 'Step',
}: {
  playback: Playback;
  describe?: (index: number) => string;
  unit?: string;
}) {
  const id = useId();
  return (
    <div role="group" aria-label="Playback" className="space-y-1">
      <div className="flex flex-wrap items-center gap-1">
        <IconButton label="Back to start" onClick={p.reset} disabled={p.index === 0}>
          <RotateCcw size={18} aria-hidden />
        </IconButton>
        <IconButton label="Previous step" onClick={p.previous} disabled={p.index === 0}>
          <SkipBack size={18} aria-hidden />
        </IconButton>
        <Button variant="primary" className="min-w-24" onClick={p.playing ? p.pause : p.play}>
          {p.playing ? <Pause size={16} aria-hidden /> : <Play size={16} aria-hidden />}
          {p.playing ? 'Pause' : 'Play'}
        </Button>
        <IconButton label="Next step" onClick={p.next} disabled={p.atEnd}>
          <SkipForward size={18} aria-hidden />
        </IconButton>
        <span className="px-2 font-mono text-sm tabular-nums text-muted">
          {unit} {p.index + 1} of {p.length}
        </span>
        <label htmlFor={id} className="sr-only">
          Playback speed
        </label>
        <select
          id={id}
          value={p.speed}
          onChange={(e) => p.setSpeed(Number(e.target.value))}
          className="ml-auto min-h-9 rounded-md bg-transparent px-1 text-sm text-muted"
        >
          {SPEEDS.map((s) => (
            <option key={s} value={s}>
              {s}× speed
            </option>
          ))}
        </select>
      </div>
      <input
        type="range"
        className="slider"
        aria-label="Position in the sequence"
        min={0}
        max={Math.max(1, p.length - 1)}
        step={1}
        value={p.index}
        aria-valuetext={`${unit} ${p.index + 1} of ${p.length}`}
        onChange={(e) => p.seek(e.target.valueAsNumber)}
        style={
          {
            '--fill': `${(p.index / Math.max(1, p.length - 1)) * 100}%`,
            '--slider': 'var(--muted)',
          } as CSSProperties
        }
      />
      {describe && (
        <p aria-live={p.playing ? 'off' : 'polite'} className="text-sm">
          {describe(p.index)}
        </p>
      )}
    </div>
  );
}
