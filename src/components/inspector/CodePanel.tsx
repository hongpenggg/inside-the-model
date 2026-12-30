import { useState } from 'react';
import type { CodeLanguage, CodeSample } from '@/content/types';
import { cx } from '@/lib/format';
import { CopyButton } from '../ui/misc';
import { Segmented } from '../controls';
import { useInspector } from './store';

const LANGUAGE: Record<CodeLanguage, string> = {
  steps: 'Steps',
  numpy: 'NumPy',
  pytorch: 'PyTorch',
};

/** Splits "code  #@op" into the visible code and the operation it is linked to. */
export function parseCode(code: string): { text: string; op?: string }[] {
  return code
    .replace(/^\n+|\s+$/g, '')
    .split('\n')
    .map((line) => {
      const m = /^(.*?)\s*#@([\w-]+)\s*$/.exec(line);
      return m ? { text: m[1] ?? '', op: m[2] } : { text: line };
    });
}

export function CodePanel({ samples }: { samples: CodeSample[] }) {
  const activeOp = useInspector((s) => s.activeOp);
  const setActiveOp = useInspector((s) => s.setActiveOp);
  const [language, setLanguage] = useState<CodeLanguage>('numpy');
  const sample = samples.find((s) => s.language === language) ?? samples[0];
  if (!sample) return <p className="text-sm text-muted">This section has no code.</p>;
  const lines = parseCode(sample.code);
  const linked = lines.some((l) => l.op);
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <Segmented
          label="Language"
          value={sample.language}
          options={samples.map((s) => ({ value: s.language, label: LANGUAGE[s.language] }))}
          onChange={setLanguage}
        />
        <CopyButton text={lines.map((l) => l.text).join('\n')} label="Copy code" />
      </div>
      <div
        className="overflow-x-auto rounded-md border border-line bg-bg py-2 font-mono text-sm leading-relaxed"
        tabIndex={0}
        role="group"
        aria-label={`${LANGUAGE[sample.language]} code`}
      >
        <div className="w-max min-w-full">
          {lines.map((l, i) => {
            const hash = sample.language === 'steps' ? -1 : l.text.indexOf('#');
            const body = (
              <>
                {hash === -1 ? l.text : l.text.slice(0, hash)}
                {hash !== -1 && <span className="text-muted">{l.text.slice(hash)}</span>}
                {l.text === '' && ' '}
              </>
            );
            const on = l.op !== undefined && l.op === activeOp;
            return l.op ? (
              <button
                key={i}
                type="button"
                aria-pressed={on}
                onClick={() => setActiveOp(on ? null : (l.op ?? null))}
                className={cx(
                  'block w-full border-l-2 px-3 text-left whitespace-pre',
                  on ? 'border-text bg-raised' : 'border-line-strong hover:bg-raised',
                )}
              >
                {body}
              </button>
            ) : (
              <div key={i} className="border-l-2 border-transparent px-3 whitespace-pre">
                {body}
              </div>
            );
          })}
        </div>
      </div>
      {linked && (
        <p className="text-sm text-muted">
          Select a line with a mark beside it to highlight the same operation in the other views.
        </p>
      )}
      {sample.note && <p className="text-sm">{sample.note}</p>}
    </div>
  );
}
