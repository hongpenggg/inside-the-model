import { Minus, Plus } from 'lucide-react';
import { useMemo } from 'react';
import { ControlGroup, ParameterSlider } from '@/components/controls';
import { usePublish, type NamedTensor } from '@/components/inspector/store';
import { Button } from '@/components/ui/Button';
import { Callout, Readout, Readouts, roleColor } from '@/components/ui/misc';
import { softmaxEquations } from '@/content/equations/probability';
import type { Role } from '@/content/types';
import { at, range } from '@/engine/core';
import { naiveSoftmax, softmaxTrace } from '@/engine/probability';
import { defineConfig, num, vec } from '@/lib/config';
import { fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

const NAMES = ['cat', 'dog', 'fox', 'owl', 'hare', 'newt'];
const LIMIT = 10;

interface Config {
  logits: number[];
  temperature: number;
  shift: number;
}
const config = defineConfig<Config>({
  logits: vec([2, 1, 0], { min: -LIMIT, max: LIMIT, minLength: 3, maxLength: NAMES.length }),
  temperature: num(1, { min: 0.1, max: 10 }),
  shift: num(0, { min: -1000, max: 1000 }),
});

/** A number from the naive computation, with the failure spelled out. */
function naiveText(x: number): string {
  if (Number.isNaN(x)) return 'NaN';
  if (x === Infinity) return 'Infinity';
  if (x !== 0 && (x >= 1e4 || x < 1e-3)) return x.toExponential(2);
  return fmt(x, 4);
}

/** A bar from zero. Signed bars grow left or right from the middle of the track. */
function Bar({ value, max, role, signed }: BarProps) {
  const share = Math.min(1, Math.abs(value) / max) * (signed ? 50 : 100);
  const left = signed ? (value < 0 ? 50 - share : 50) : 0;
  return (
    <span aria-hidden className="relative mt-1 block h-2.5 rounded-sm bg-raised">
      <span
        className="absolute inset-y-0 rounded-sm"
        style={{ left: `${left}%`, width: `${share}%`, background: roleColor(role) }}
      />
      {signed && <span className="absolute inset-y-[-2px] left-1/2 w-px bg-line-strong" />}
    </span>
  );
}
interface BarProps {
  value: number;
  max: number;
  role: Role;
  signed?: boolean;
}

function Softmax({ config: { logits, temperature, shift }, set }: LabProps<Config>) {
  const names = NAMES.slice(0, logits.length);
  const r = useMemo(() => {
    const shiftedInput = logits.map((z) => z + shift);
    return {
      z: shiftedInput,
      trace: softmaxTrace(shiftedInput, temperature),
      naive: naiveSoftmax(shiftedInput, temperature),
    };
  }, [logits, temperature, shift]);
  const { z, trace: t, naive } = r;

  usePublish(
    useMemo(() => {
      const labels = NAMES.slice(0, t.logits.length);
      const vector = (
        id: string,
        name: string,
        data: readonly number[],
        role: Role,
        operationId: string,
        note?: string,
      ): NamedTensor => ({
        id,
        name,
        shape: [data.length],
        axes: ['class'],
        data,
        role,
        operationId,
        note,
        colLabels: labels,
      });
      return {
        symbols: {
          z: `[${t.logits.map((v) => fmt(v, 2)).join(', ')}]`,
          temperature: fmt(t.temperature, 2),
          max: fmt(t.max, 2),
          total: fmt(t.total, 4),
          p: `[${t.probs.map((v) => fmt(v, 4)).join(', ')}]`,
          logp: `[${t.logProbs.map((v) => fmt(v, 3)).join(', ')}]`,
          entropy: `${fmt(t.entropy, 4)} nats`,
        },
        tensors: [
          vector('logits', 'Logits', t.logits, 'input', 'scale'),
          vector(
            'shifted',
            'Shifted logits',
            t.shifted,
            'hidden',
            'shift',
            'Each logit minus the largest, divided by the temperature.',
          ),
          vector('exps', 'Exponentials', t.exps, 'hidden', 'exp'),
          vector('probs', 'Probabilities', t.probs, 'output', 'normalise'),
          vector('logprobs', 'Log probabilities', t.logProbs, 'output', 'log'),
        ],
      };
    }, [t]),
  );

  const scale = Math.max(1, ...logits.map(Math.abs));
  const top = t.probs.indexOf(Math.max(...t.probs));

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Logits">
            {logits.map((v, i) => (
              <ParameterSlider
                key={i}
                label={`Logit for ${at(names, i)}`}
                value={v}
                min={-LIMIT}
                max={LIMIT}
                step={0.1}
                digits={1}
                role="input"
                onChange={(x) => set({ logits: logits.map((old, j) => (j === i ? x : old)) })}
              />
            ))}
            <div className="flex flex-wrap gap-2">
              <Button
                onClick={() => set({ logits: [...logits, 0] })}
                disabled={logits.length >= NAMES.length}
              >
                <Plus size={16} aria-hidden /> Add class
              </Button>
              <Button
                onClick={() => set({ logits: logits.slice(0, -1) })}
                disabled={logits.length <= 3}
              >
                <Minus size={16} aria-hidden /> Remove last
              </Button>
            </div>
          </ControlGroup>
          <ControlGroup title="Transform">
            <ParameterSlider
              label="Temperature"
              value={temperature}
              min={0.1}
              max={10}
              log
              onChange={(v) => set({ temperature: v })}
            />
            <ParameterSlider
              label="Constant added to every logit"
              value={shift}
              min={-1000}
              max={1000}
              step={1}
              digits={0}
              role="input"
              onChange={(v) => set({ shift: v })}
              hint="The probabilities do not change."
            />
          </ControlGroup>
        </>
      }
      footer={
        <section aria-label="Naive and stable computation" className="space-y-3">
          <h4 className="text-base font-semibold">The same formula, computed two ways</h4>
          <div className="grid gap-6 @xl:grid-cols-2">
            <Computation
              title="Naive: exp(z / T)"
              head={['z / T', 'exp(z / T)', 'probability']}
              names={names}
              rows={range(z.length).map((i) => [
                fmt(at(z, i) / temperature, 1),
                naiveText(at(naive.exps, i)),
                naiveText(at(naive.probs, i)),
              ])}
            />
            <Computation
              title="Stable: exp((z − max) / T)"
              head={['shifted', 'exp', 'probability']}
              names={names}
              rows={range(z.length).map((i) => [
                fmt(at(t.shifted, i), 1),
                naiveText(at(t.exps, i)),
                fmt(at(t.probs, i), 4),
              ])}
            />
          </div>
          <div aria-live="polite">
            {naive.status === 'ok' ? (
              <p className="text-sm">
                At this size both give the same probabilities. Add a large constant to every logit
                to separate them.
              </p>
            ) : (
              <Callout tone="warning" title={`The naive computation ${naive.status}s here`}>
                {naive.status === 'overflow'
                  ? 'exp(x) is larger than the biggest 64-bit number once x passes about 709.78, so it becomes Infinity. Infinity divided by Infinity is NaN, "not a number".'
                  : 'exp(x) rounds to exactly 0 once x falls below about −745. The sum is then 0, and 0 divided by 0 is NaN, "not a number".'}{' '}
                The stable form subtracts the largest logit first, so its largest exponential is
                always 1.
              </Callout>
            )}
          </div>
        </section>
      }
    >
      <table className="w-full table-fixed border-separate border-spacing-x-2 border-spacing-y-1.5 text-sm">
        <caption className="sr-only">Logit, probability and log probability of each class</caption>
        <thead>
          <tr className="text-left text-muted">
            <th scope="col" className="w-12 font-medium">
              Class
            </th>
            <th scope="col" className="font-medium">
              Logit
            </th>
            <th scope="col" className="font-medium">
              Probability
            </th>
            <th scope="col" className="w-16 text-right font-medium">
              Log p
            </th>
          </tr>
        </thead>
        <tbody>
          {names.map((name, i) => (
            <tr key={name}>
              <th scope="row" className="text-left font-semibold">
                {name}
              </th>
              <td className="align-bottom font-mono tabular-nums">
                <span style={{ color: roleColor('input') }}>{fmt(at(z, i), 1)}</span>
                <Bar value={at(logits, i)} max={scale} role="input" signed />
              </td>
              <td className="align-bottom font-mono tabular-nums">
                <span style={{ color: roleColor('output') }}>{fmt(at(t.probs, i), 4)}</span>
                <Bar value={at(t.probs, i)} max={1} role="output" />
              </td>
              <td className="text-right font-mono tabular-nums">{fmt(at(t.logProbs, i), 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {shift !== 0 && (
        <p className="text-sm text-muted">
          Each logit shown includes the added {fmt(shift, 0)}. The logit bars show the values before
          it was added.
        </p>
      )}
      <div className="space-y-3 border-t border-line pt-4">
        <Readouts>
          <Readout label="Most likely" value={at(names, top)} role="output" />
          <Readout label="Its probability" value={fmt(at(t.probs, top), 4)} role="output" />
          <Readout label="Entropy" value={`${fmt(t.entropy, 3)} nats`} />
          <Readout label="Largest possible" value={`${fmt(Math.log(logits.length), 3)} nats`} />
        </Readouts>
        <p className="font-mono text-sm break-words">
          {t.probs.map((p) => fmt(p, 4)).join(' + ')} = {fmt(t.probSum, 4)}
        </p>
      </div>
    </LabLayout>
  );
}

function Computation({
  title,
  head,
  names,
  rows,
}: {
  title: string;
  head: string[];
  names: string[];
  rows: string[][];
}) {
  return (
    <div className="min-w-0 overflow-x-auto" tabIndex={0} role="group" aria-label={title}>
      <table className="w-full font-mono text-sm tabular-nums">
        <caption className="mb-1 text-left font-sans font-semibold">{title}</caption>
        <thead>
          <tr className="font-sans text-muted">
            <th scope="col" className="text-left font-medium">
              <span className="sr-only">Class</span>
            </th>
            {head.map((h) => (
              <th key={h} scope="col" className="pl-2 text-right font-medium">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-t border-line">
              <th scope="row" className="py-1 text-left font-sans font-medium">
                {names[i]}
              </th>
              {row.map((v, j) => (
                <td key={j} className="pl-2 text-right whitespace-nowrap">
                  {v}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'softmax',
  title: 'Softmax and temperature',
  summary: 'Turn scores into probabilities, then change temperature and watch what moves.',
  config,
  Component: Softmax,
  presets: [
    { id: 'even', label: 'Even', config: { logits: [1, 1, 1] } },
    { id: 'winner', label: 'One clear winner', config: { logits: [6, 1, 0] } },
    { id: 'close', label: 'Close call', config: { logits: [2.1, 2, -1] } },
    { id: 'huge', label: 'Huge logits', config: { shift: 1000 } },
  ],
  equations: softmaxEquations,
  code: [
    {
      language: 'steps',
      code: `
Find the largest logit  #@shift
Subtract it from every logit and divide by the temperature  #@shift
Exponentiate each result  #@exp
Add the exponentials  #@normalise
Divide each exponential by the sum  #@normalise
Log probability: shifted logit minus the log of the sum  #@log
Entropy: minus the sum of p times log p  #@entropy`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

z = np.array([2.0, 1.0, 0.0])
T = 1.0  #@scale

shifted = (z - z.max()) / T  # largest entry is 0  #@shift
exps = np.exp(shifted)  #@exp
p = exps / exps.sum()  #@normalise
log_p = shifted - np.log(exps.sum())  #@log
entropy = -np.sum(p * log_p)  #@entropy

# The naive form fails for large logits:
big = z + 1000
with np.errstate(over="ignore", invalid="ignore"):
    bad = np.exp(big) / np.exp(big).sum()  # [nan nan nan]`,
    },
    {
      language: 'pytorch',
      code: `
import torch

z = torch.tensor([2.0, 1.0, 0.0])
T = 1.0  #@scale

p = torch.softmax(z / T, dim=-1)  # stable internally  #@normalise
log_p = torch.log_softmax(z / T, dim=-1)  #@log
entropy = -(p * log_p).sum()  #@entropy`,
    },
  ],
  simplifications: [
    'The logits are typed in by hand. In a model they are the outputs of the last layer.',
    'The class names are labels only and carry no meaning for the calculation.',
    'Arithmetic is 64-bit. Models often use 16-bit or 32-bit numbers, which overflow far sooner.',
  ],
});
