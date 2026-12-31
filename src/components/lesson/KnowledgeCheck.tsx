import { Check, X } from 'lucide-react';
import { useId, useState } from 'react';
import type { KnowledgeCheck as CheckDefinition } from '@/content/types';
import { cx } from '@/lib/format';
import { Button } from '../ui/Button';
import { Prose } from '../ui/Prose';

/** One question with immediate feedback. Any number of attempts; nothing is scored. */
export function KnowledgeCheck({ check }: { check: CheckDefinition }) {
  const id = useId();
  const [answer, setAnswer] = useState('');
  const [submitted, setSubmitted] = useState<string | null>(null);
  const number = Number(answer.replace('\u2212', '-'));
  const ready = answer.trim() !== '' && (check.kind === 'choice' || Number.isFinite(number));
  const correct =
    submitted !== null &&
    (check.kind === 'choice'
      ? Number(submitted) === check.answer
      : Math.abs(Number(submitted) - check.answer) <= check.tolerance);
  const change = (v: string) => {
    setAnswer(v);
    setSubmitted(null);
  };
  return (
    <form
      className="space-y-4 border-t border-line py-6"
      onSubmit={(e) => {
        e.preventDefault();
        if (ready) setSubmitted(check.kind === 'numeric' ? String(number) : answer);
      }}
    >
      <fieldset className="space-y-3">
        <legend className="mb-1 font-semibold">
          <Prose>{check.question}</Prose>
        </legend>
        {check.kind === 'choice' ? (
          check.options.map((o, i) => (
            <label
              key={i}
              className={cx(
                'flex min-h-11 max-w-2xl cursor-pointer items-center gap-3 rounded-md border px-4 py-2 has-focus-visible:outline-2',
                answer === String(i)
                  ? 'border-text bg-raised'
                  : 'border-line hover:border-line-strong',
              )}
            >
              <input
                type="radio"
                name={id}
                value={i}
                checked={answer === String(i)}
                onChange={(e) => change(e.target.value)}
                className="size-4 shrink-0 accent-text"
              />
              <Prose>{o}</Prose>
            </label>
          ))
        ) : (
          <label className="block text-sm">
            Your answer
            <input
              // The decimal keypad on iOS has no minus key.
              inputMode="text"
              value={answer}
              onChange={(e) => change(e.target.value)}
              className="mt-1 block min-h-11 w-40 rounded-md border border-line-strong bg-bg px-3 font-mono text-base"
            />
            {answer.trim() !== '' && !Number.isFinite(number) && (
              <span role="alert" className="mt-1 block text-loss">
                Enter a number.
              </span>
            )}
          </label>
        )}
      </fieldset>
      <Button type="submit" disabled={!ready}>
        Check answer
      </Button>
      <div aria-live="polite">
        {submitted !== null && (
          <div className="max-w-2xl rounded-md bg-raised p-4">
            <p className="mb-1 flex items-center gap-2 font-semibold">
              {correct ? <Check size={18} aria-hidden /> : <X size={18} aria-hidden />}
              {correct ? 'Correct' : 'Not quite. Change your answer to try again.'}
            </p>
            {correct && <Prose>{check.explanation}</Prose>}
          </div>
        )}
      </div>
    </form>
  );
}
