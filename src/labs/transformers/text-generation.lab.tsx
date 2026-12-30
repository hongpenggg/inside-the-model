import { Pause, Play, RotateCcw, SkipForward } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  ControlGroup,
  ParameterSlider,
  Segmented,
  SeedControl,
  TextInput,
} from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Button } from '@/components/ui/Button';
import { Callout } from '@/components/ui/misc';
import { countModelEquation, temperatureEquation } from '@/content/equations/inference';
import { causalMask } from '@/engine/attention';
import { generate, tokenize, TOY_CORPUS, trainCountModel } from '@/engine/sampling';
import { bool, choice, defineConfig, num, seed, text } from '@/lib/config';
import { cx, fmt, fmtPercent } from '@/lib/format';
import { useTicker } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { opRing, TokenBox } from './inference/shared';

const MAX_NEW = 20;

interface Config {
  prompt: string;
  window: number;
  order: '2' | '3';
  smoothing: number;
  temperature: number;
  topK: number;
  topP: number;
  greedy: boolean;
  seed: number;
}
const config = defineConfig<Config>({
  prompt: text('the cat', 60),
  window: num(8, { min: 1, max: 12, integer: true }),
  order: choice(['2', '3'], '3'),
  smoothing: num(0.02, { min: 0.01, max: 2 }),
  temperature: num(1, { min: 0.1, max: 3 }),
  topK: num(0, { min: 0, max: 14, integer: true }),
  topP: num(1, { min: 0.05, max: 1 }),
  greedy: bool(false),
  seed: seed(11),
});

function TextGeneration({ config: c, set }: LabProps<Config>) {
  const [made, setMade] = useState(0);
  const [wantsPlay, setWantsPlay] = useState(false);
  const playing = wantsPlay && made < MAX_NEW;
  useTicker(() => setMade((n) => Math.min(MAX_NEW, n + 1)), 900, playing);
  const [activeOp] = useActiveOp();

  const model = useMemo(
    () => trainCountModel(TOY_CORPUS, { order: c.order === '2' ? 2 : 3, k: c.smoothing }),
    [c.order, c.smoothing],
  );
  const prompt = useMemo(() => tokenize(c.prompt), [c.prompt]);
  const unknown = prompt.filter((t) => !model.vocab.includes(t));
  const trace = useMemo(
    () => (unknown.length ? null : generate(model, prompt, { ...c, steps: MAX_NEW + 1 })),
    [model, prompt, unknown.length, c],
  );
  // The step after `made` tokens: its prediction is what is on screen.
  const step = trace?.[made];

  usePublish(
    useMemo(() => {
      if (!step) return {};
      const { sample, stats } = step;
      const chosen = sample.chosen;
      const vector = (id: string, data: number[], op: string, note: string) => ({
        id,
        name: id,
        shape: [model.vocab.length],
        axes: ['vocabulary token'],
        data,
        role: 'hidden' as const,
        operationId: op,
        note,
        colLabels: model.vocab,
      });
      return {
        symbols: {
          T: fmt(c.temperature, 2),
          K: `${sample.kept.filter(Boolean).length} of ${model.vocab.length} tokens`,
          z: `${fmt(sample.logits[chosen] ?? 0, 2)} for "${model.vocab[chosen]}"`,
          p: `${fmt(sample.probabilities[chosen] ?? 0, 3)} for "${model.vocab[chosen]}"`,
          c: String(stats.counts[chosen]),
          ch: `${stats.total} after "${stats.history.join(' ')}"`,
          k: fmt(c.smoothing, 2),
          V: String(model.vocab.length),
        },
        tensors: [
          vector('counts', stats.counts, 'count', 'How often each token followed the history.'),
          vector('logits', sample.logits, 'logits', 'log of the smoothed probability.'),
          vector('scaled', sample.scaled, 'temperature', 'logits / T'),
          vector('probabilities', sample.probabilities, 'sample', 'softmax over the kept tokens'),
        ],
      };
    }, [step, model, c]),
  );

  const reset = () => {
    setWantsPlay(false);
    setMade(0);
  };
  const all = step?.tokens ?? [];
  const outside = Math.max(0, all.length - c.window);
  const rows = step
    ? model.vocab
        .map((token, i) => ({
          token,
          i,
          count: step.stats.counts[i] ?? 0,
          logit: step.sample.logits[i] ?? 0,
          scaled: step.sample.scaled[i] ?? 0,
          kept: step.sample.kept[i] ?? false,
          p: step.sample.probabilities[i] ?? 0,
        }))
        .sort((a, b) => b.logit - a.logit || a.i - b.i)
    : [];

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Choosing a token">
            <Segmented
              label="Rule"
              value={c.greedy ? 'greedy' : 'sample'}
              options={[
                { value: 'sample', label: 'Sample' },
                { value: 'greedy', label: 'Greedy' },
              ]}
              onChange={(v) => set({ greedy: v === 'greedy' })}
            />
            <ParameterSlider
              label="Temperature"
              value={c.temperature}
              min={0.1}
              max={3}
              step={0.1}
              onChange={(temperature) => set({ temperature })}
              hint={c.greedy ? 'Greedy choice is the same at every temperature.' : undefined}
            />
            <ParameterSlider
              label="Top-k (0 is off)"
              value={c.topK}
              min={0}
              max={14}
              step={1}
              digits={0}
              onChange={(topK) => set({ topK })}
            />
            <ParameterSlider
              label="Top-p (1 is off)"
              value={c.topP}
              min={0.05}
              max={1}
              step={0.05}
              onChange={(topP) => set({ topP })}
            />
            <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
          </ControlGroup>
          <ControlGroup title="Model">
            <TextInput
              label="Prompt"
              value={c.prompt}
              maxLength={60}
              onChange={(prompt) => set({ prompt })}
            />
            <ParameterSlider
              label="Context window (tokens)"
              value={c.window}
              min={1}
              max={12}
              step={1}
              digits={0}
              role="input"
              onChange={(window) => set({ window })}
            />
            <Segmented
              label="Previous tokens counted"
              value={c.order}
              options={[
                { value: '2', label: '1 (bigram)' },
                { value: '3', label: '2 (trigram)' },
              ]}
              onChange={(order) => set({ order })}
            />
            <ParameterSlider
              label="Smoothing constant"
              value={c.smoothing}
              min={0.01}
              max={2}
              step={0.01}
              onChange={(smoothing) => set({ smoothing })}
            />
          </ControlGroup>
        </>
      }
      footer={
        step && (
          <div className="space-y-3">
            <p className="text-base font-semibold">Causal mask for this context window</p>
            <p className="max-w-[68ch] text-sm">
              A Transformer would attend over these {step.context.length} positions with this mask:
              0 lets a row look at a column, −∞ forbids it. When generating, later tokens do not
              exist yet. During training they are already in the text, so the mask is what hides
              them. The counting model above uses no attention.
            </p>
            <div className={cx('w-fit max-w-full rounded-md', opRing(activeOp, 'mask'))}>
              <MatrixGrid
                label="Causal mask"
                data={causalMask(step.context.length)}
                rowTitle="query"
                colTitle="key"
                rowLabels={step.context}
                colLabels={step.context}
                digits={0}
                shade={false}
              />
            </div>
          </div>
        )
      }
    >
      <Callout title="Not a trained language model">
        <p>
          This is a counting model over a visible toy corpus, deterministic, not a trained neural
          language model.
        </p>
        <details className="mt-1">
          <summary className="cursor-pointer font-medium">
            Show the corpus ({TOY_CORPUS.length} sentences, {model.vocab.length} different tokens)
          </summary>
          <ul className="mt-2 font-mono">
            {TOY_CORPUS.map((s) => (
              <li key={s}>{s}</li>
            ))}
          </ul>
        </details>
      </Callout>
      {!step && (
        <Callout tone="error" title="The prompt has a word the model never saw">
          <p>
            "{unknown[0]}" is not in the vocabulary. The model only knows: {model.vocab.join(' ')}
          </p>
        </Callout>
      )}
      {step && (
        <>
          <ol className="flex flex-wrap items-start gap-1.5" aria-label="Tokens so far">
            {all.map((t, i) => (
              <TokenBox
                key={i}
                token={t}
                tone={i < outside ? 'outside' : i > prompt.length ? 'new' : 'plain'}
              />
            ))}
            <TokenBox token="?" tone="slot" />
          </ol>
          <p className="max-w-[68ch] text-sm">
            The first full stop marks the start. Solid blue boxes are the prompt, thick green boxes
            were generated
            {outside > 0 &&
              `, and the ${outside} dashed ${outside === 1 ? 'box is' : 'boxes are'} outside the window`}
            . The model predicts from "{step.stats.history.join(' ')}"
            {step.stats.total === 0 && ', a history it never saw, so every token is equally likely'}
            .
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="primary"
              disabled={made >= MAX_NEW}
              onClick={() => {
                setWantsPlay(false);
                setMade(made + 1);
              }}
            >
              <SkipForward size={16} aria-hidden /> Generate one token
            </Button>
            <Button onClick={() => setWantsPlay(!playing)} disabled={made >= MAX_NEW}>
              {playing ? <Pause size={16} aria-hidden /> : <Play size={16} aria-hidden />}
              {playing ? 'Pause' : 'Play'}
            </Button>
            <Button variant="ghost" onClick={reset} disabled={made === 0}>
              <RotateCcw size={16} aria-hidden /> Reset tokens
            </Button>
            <span className="text-sm text-muted" aria-live="polite">
              {made} of {MAX_NEW} generated
            </span>
          </div>
          <p className="text-sm" aria-live={playing ? 'off' : 'polite'}>
            Next token: <strong className="font-mono">{model.vocab[step.sample.chosen]}</strong>
            {step.sample.draw === null
              ? ', the highest logit.'
              : `, where the draw u = ${fmt(step.sample.draw, 3)} lands on the bar below.`}
          </p>
          <div className={cx('rounded-md', opRing(activeOp, 'sample', 'filter'))}>
            <div className="relative pt-2" aria-hidden>
              <div className="flex h-9 overflow-hidden rounded-md border border-line-strong">
                {step.sample.probabilities.map((p, i) => {
                  if (p === 0) return null;
                  return (
                    <span
                      key={model.vocab[i]}
                      className={cx(
                        'grid min-w-0 place-items-center overflow-hidden border-r border-line-strong font-mono text-sm last:border-r-0',
                        i === step.sample.chosen && 'bg-output/30 font-semibold',
                      )}
                      style={{ width: `${p * 100}%` }}
                    >
                      {p >= 0.09 ? model.vocab[i] : ''}
                    </span>
                  );
                })}
              </div>
              {step.sample.draw !== null && (
                <span
                  className="absolute top-0 h-11 w-0.5 bg-text"
                  style={{ left: `${step.sample.draw * 100}%` }}
                />
              )}
            </div>
          </div>
          <div
            className="max-h-96 overflow-auto"
            tabIndex={0}
            role="group"
            aria-label="Candidate tokens"
          >
            <table className="w-full font-mono text-sm tabular-nums">
              <caption className="sr-only">Logits and probabilities of the next token</caption>
              <thead className="font-sans text-muted">
                <tr>
                  {[
                    ['Token', 'count'],
                    ['Count', 'count'],
                    ['Logit', 'logits'],
                    ['Logit / T', 'temperature'],
                    ['Probability', 'sample'],
                  ].map(([h, op]) => (
                    <th
                      key={h}
                      scope="col"
                      className={cx(
                        'px-1.5 py-1 text-right font-medium first:text-left',
                        activeOp === op && h !== 'Token' && 'bg-raised text-text',
                      )}
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr
                    key={r.token}
                    className={cx(
                      'border-t border-line text-right',
                      r.i === step.sample.chosen && 'bg-raised font-semibold',
                      !r.kept && 'text-muted',
                    )}
                  >
                    <th scope="row" className="px-1.5 py-1 text-left">
                      {r.token}
                      {r.i === step.sample.chosen && <span className="sr-only"> (chosen)</span>}
                    </th>
                    <td className="px-1.5">{r.count}</td>
                    <td className="px-1.5">{fmt(r.logit, 2)}</td>
                    <td className="px-1.5">{fmt(r.scaled, 2)}</td>
                    <td className="px-1.5">{r.kept ? fmtPercent(r.p) : 'removed'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'text-generation',
  title: 'Generating one token at a time',
  summary: 'A counting model predicts the next token. Choose one, append it and repeat.',
  config,
  Component: TextGeneration,
  presets: [
    { id: 'greedy', label: 'Greedy', config: { greedy: true } },
    { id: 'hot', label: 'High temperature', config: { temperature: 2.5 } },
    { id: 'top3', label: 'Top 3', config: { topK: 3 } },
    { id: 'short', label: 'Window of 1', config: { window: 1 } },
  ],
  equations: [temperatureEquation, countModelEquation],
  code: [
    {
      language: 'steps',
      code: `
Keep the last W tokens: the context window
Count which tokens followed the history in the corpus  #@count
Take the log of the smoothed frequencies: the logits  #@logits
Divide the logits by the temperature  #@temperature
Set the logits outside the top k to minus infinity  #@filter
Apply softmax and draw one token  #@sample
Append it and start again`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

# Counts of the tokens after one history, for a 4-token vocabulary
counts = np.array([0.0, 2.0, 1.0, 0.0])  #@count
kappa, T, k = 0.1, 0.8, 2
logits = np.log((counts + kappa) / (counts.sum() + kappa * len(counts)))  #@logits
scaled = logits / T  #@temperature
keep = np.argsort(-scaled, kind="stable")[:k]  #@filter
filtered = np.full_like(scaled, -np.inf)  #@filter
filtered[keep] = scaled[keep]  #@filter
p = np.exp(filtered - filtered.max())  #@sample
p /= p.sum()  #@sample
token = np.random.default_rng(7).choice(len(p), p=p)  #@sample`,
      note: 'NumPy draws from its own random stream, so the sampled token can differ from the lab.',
    },
    {
      language: 'pytorch',
      code: `
import torch

logits = torch.log(torch.tensor([0.1, 2.1, 1.1, 0.1]) / 3.4)  #@logits
top = torch.topk(logits / 0.8, k=2)  #@filter
p = torch.softmax(top.values, dim=-1)  #@sample
token = top.indices[torch.multinomial(p, 1)]  #@sample`,
    },
  ],
  simplifications: [
    'The model is a table of counts from 8 short sentences. It is not a neural network and was not trained by gradient descent.',
    'It looks back at most two tokens, however long the window is. A Transformer attends to the whole window.',
    'Tokens are whole words. Real tokenizers often split words into pieces.',
  ],
});
