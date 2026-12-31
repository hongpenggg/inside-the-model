import { Bookmark, RotateCcw } from 'lucide-react';
import {
  Component,
  use,
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ErrorInfo,
  type ReactNode,
} from 'react';
import { Button } from '@/components/ui/Button';
import { Callout, CopyButton } from '@/components/ui/misc';
import { configDiff } from '@/lib/config';
import { experimentStore } from '@/lib/progress';
import { notify } from '@/lib/storage';
import { loadLab } from '.';
import type { AnyLab } from './types';

/** Shows the engine's own explanation when a computation is impossible, with a way back. */
class LabErrorBoundary extends Component<
  { onReset: () => void; children: ReactNode },
  { error: Error | null }
> {
  override state: { error: Error | null } = { error: null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  override componentDidCatch(error: Error, info: ErrorInfo) {
    if (error.name !== 'EngineError') console.error(error, info.componentStack);
  }
  override render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <Callout tone="error" title="This configuration cannot be computed">
        <p className="mb-3">{error.message}</p>
        <Button onClick={this.props.onReset}>Reset to the default configuration</Button>
      </Callout>
    );
  }
}

type Config = Record<string, unknown>;

/**
 * Runs one lab: owns its configuration and provides presets, reset, save and link actions. Every lab
 * gets these for free by describing its configuration with defineConfig.
 */
export function LabHost({
  labId,
  initial,
  shareable = false,
  onConfigChange,
}: {
  labId: string;
  /** Starting values merged over the lab's defaults. Validated before use. */
  initial?: unknown;
  /** Offer "Copy link". Only for pages whose URL holds the configuration. */
  shareable?: boolean;
  /** Receives only the values that differ from the defaults. */
  onConfigChange?: (diff: Config) => void;
}) {
  const lab: AnyLab = use(loadLab(labId));
  const start = useMemo(() => lab.config.parse(initial), [lab, initial]);
  const [config, setConfig] = useState<Config>(start.config);
  const [saving, setSaving] = useState(false);
  // Remounting on reset also clears playback position and selections inside the lab.
  const [generation, setGeneration] = useState(0);

  useEffect(() => {
    if (start.invalid.length > 0)
      notify(`Some settings were not valid and use their defaults: ${start.invalid.join(', ')}.`);
  }, [start]);
  useEffect(() => {
    onConfigChange?.(configDiff(lab.config, config));
  }, [config, lab, onConfigChange]);

  const set = useCallback((patch: Config) => setConfig((c) => ({ ...c, ...patch })), []);
  const replace = (next: Config) => {
    setConfig(next);
    setGeneration((g) => g + 1);
  };
  // A lesson step starts from its own setup, which its text describes, so Reset returns to that.
  const reset = () => replace(shareable ? lab.config.defaults : start.config);
  // On a playground the lab sits directly under the page title; in a lesson, under a section.
  const Heading = shareable ? 'h2' : 'h3';
  const isPreset = (p: Config) =>
    JSON.stringify(config) === JSON.stringify({ ...lab.config.defaults, ...p });

  return (
    <div className="@container min-w-0 rounded-xl border border-line bg-surface">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-4 py-2.5 @xl:px-5">
        <Heading className="mr-auto text-base">{lab.title}</Heading>
        <div className="flex flex-wrap items-center">
          {shareable && <CopyButton label="Copy link" text={() => window.location.href} />}
          <Button variant="ghost" aria-expanded={saving} onClick={() => setSaving((s) => !s)}>
            <Bookmark size={16} aria-hidden /> Save
          </Button>
          <Button variant="ghost" onClick={reset}>
            <RotateCcw size={16} aria-hidden /> Reset
          </Button>
        </div>
      </div>
      {saving && (
        <SaveForm
          defaultName={lab.title}
          onCancel={() => setSaving(false)}
          onSave={(name) => {
            experimentStore.set((all) => [
              {
                id: crypto.randomUUID(),
                labId,
                name,
                savedAt: new Date().toISOString(),
                config: configDiff(lab.config, config),
              },
              ...all,
            ]);
            setSaving(false);
            notify(`Saved “${name}”. Find it under Your progress.`);
          }}
        />
      )}
      {lab.presets && (
        <div
          className="flex flex-wrap items-center gap-1.5 px-4 pt-4 @xl:px-5"
          role="group"
          aria-label="Presets"
        >
          <span className="mr-1 text-sm text-muted">Presets</span>
          {lab.presets.map((p) => (
            <button
              key={p.id}
              type="button"
              aria-pressed={isPreset(p.config)}
              onClick={() => replace({ ...lab.config.defaults, ...p.config })}
              className="min-h-9 rounded-full border border-line px-3 text-sm hover:border-line-strong aria-pressed:border-text aria-pressed:bg-raised"
            >
              {p.label}
            </button>
          ))}
        </div>
      )}
      <div className="p-4 @xl:p-5">
        <LabErrorBoundary key={generation} onReset={() => replace(lab.config.defaults)}>
          <lab.Component config={config} set={set} />
        </LabErrorBoundary>
      </div>
    </div>
  );
}

function SaveForm({
  defaultName,
  onSave,
  onCancel,
}: {
  defaultName: string;
  onSave: (name: string) => void;
  onCancel: () => void;
}) {
  const [name, setName] = useState(defaultName);
  return (
    <form
      className="flex flex-wrap items-end gap-2 border-b border-line bg-raised px-4 py-3 @xl:px-5"
      onSubmit={(e) => {
        e.preventDefault();
        if (name.trim()) onSave(name.trim());
      }}
    >
      <label className="min-w-48 flex-1 text-sm">
        Name this experiment
        <input
          autoFocus
          value={name}
          maxLength={80}
          onChange={(e) => setName(e.target.value)}
          className="mt-1 block min-h-10 w-full rounded-md border border-line-strong bg-bg px-3 text-base"
        />
      </label>
      <Button type="submit" variant="primary" className="min-h-10" disabled={!name.trim()}>
        Save on this device
      </Button>
      <Button variant="ghost" className="min-h-10" onClick={onCancel}>
        Cancel
      </Button>
    </form>
  );
}

/**
 * Standard arrangement inside a lab: the visualization with controls beside it, or below it when the
 * lab is narrow. `footer` spans the full width.
 */
export function LabLayout({
  controls,
  footer,
  children,
}: {
  controls: ReactNode;
  footer?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="space-y-6">
      <div className="grid gap-x-8 gap-y-6 @2xl:grid-cols-[minmax(0,1fr)_15rem]">
        <div className="min-w-0 space-y-4">{children}</div>
        <div className="min-w-0 space-y-6">{controls}</div>
      </div>
      {footer && <div className="min-w-0 space-y-4 border-t border-line pt-5">{footer}</div>}
    </div>
  );
}
