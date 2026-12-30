import { Download, Upload } from 'lucide-react';
import { useId, useState } from 'react';
import { Toggle } from '@/components/controls';
import { Button } from '@/components/ui/Button';
import { Callout, CopyButton } from '@/components/ui/misc';
import type { Mlp } from '@/engine/neural-network';
import {
  exportModelConfig,
  MAX_CONFIG_CHARS,
  parseModelConfig,
  type TrainerConfig,
} from '@/engine/training';

/** Save the settings (and optionally the weights) as JSON, and load them back. */
export function ModelFile({
  config,
  mlp,
  onImport,
}: {
  config: TrainerConfig;
  mlp: Mlp;
  /** Returns a message when this page cannot use an otherwise valid configuration. */
  onImport: (config: TrainerConfig, mlp?: Mlp) => string | null;
}) {
  const [withWeights, setWithWeights] = useState(true);
  const [text, setText] = useState('');
  const [result, setResult] = useState<{ errors: string[] } | { done: string } | null>(null);
  const id = useId();
  const json = () => exportModelConfig(config, withWeights ? mlp : undefined);

  const download = () => {
    const url = URL.createObjectURL(new Blob([json()], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'network.json';
    a.click();
    URL.revokeObjectURL(url);
  };
  const load = (source: string) => {
    const parsed = parseModelConfig(source);
    if (!parsed.ok) return setResult({ errors: parsed.errors });
    const refused = onImport(parsed.config, parsed.mlp);
    setResult(
      refused
        ? { errors: [refused] }
        : {
            done: parsed.mlp
              ? 'Loaded the settings and the trained weights. The epoch count starts again at 0.'
              : 'Loaded the settings. The weights are new random ones.',
          },
    );
  };

  return (
    <details>
      <summary className="inline-block min-h-9 py-1 font-semibold">
        Export or import this network
      </summary>
      <div className="mt-3 grid gap-6 @2xl:grid-cols-2">
        <div className="space-y-3">
          <Toggle label="Include trained weights" checked={withWeights} onChange={setWithWeights} />
          <div className="flex flex-wrap gap-2">
            <Button onClick={download}>
              <Download size={16} aria-hidden /> Download JSON
            </Button>
            <CopyButton label="Copy JSON" text={json} />
          </div>
        </div>
        <div className="space-y-2">
          <label htmlFor={`${id}-text`} className="block text-sm">
            Configuration to import
          </label>
          <textarea
            id={`${id}-text`}
            value={text}
            rows={4}
            spellCheck={false}
            onChange={(e) => setText(e.target.value)}
            className="w-full rounded-md border border-line-strong bg-bg p-2 font-mono text-sm"
          />
          <div className="flex flex-wrap items-center gap-2">
            <Button onClick={() => load(text)}>
              <Upload size={16} aria-hidden /> Import
            </Button>
            <label htmlFor={`${id}-file`} className="text-sm">
              or choose a file
            </label>
            <input
              id={`${id}-file`}
              type="file"
              accept=".json,application/json"
              className="max-w-full text-sm"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (!file) return;
                if (file.size > MAX_CONFIG_CHARS * 4)
                  return setResult({ errors: ['That file is too large to be a configuration.'] });
                void file.text().then(load);
              }}
            />
          </div>
          {result &&
            ('errors' in result ? (
              <Callout tone="error" title="Nothing was imported">
                <ul>
                  {result.errors.map((e) => (
                    <li key={e}>{e}</li>
                  ))}
                </ul>
              </Callout>
            ) : (
              <p role="status" className="text-sm">
                {result.done}
              </p>
            ))}
        </div>
      </div>
    </details>
  );
}
