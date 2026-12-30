import { useMemo } from 'react';
import {
  ControlGroup,
  ParameterSlider,
  Segmented,
  SeedControl,
  Select,
} from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Arrow, Legend, Plot, PlotLabel } from '@/components/plot/Plot';
import { Callout } from '@/components/ui/misc';
import { attentionExplanationEquations } from '@/content/equations/interpretability';
import { softmax } from '@/engine/core';
import {
  shiftRange,
  shiftWeights,
  tokenEffects,
  unchangedDirection,
  untrainedAttention,
  weightedSum,
} from '@/engine/interpretability';
import { choice, defineConfig, mat, num, seed, vec } from '@/lib/config';
import { fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { Panel, SignedBars } from './common';

interface Config {
  view: 'same' | 'quiet' | 'untrained';
  scores: number[];
  values: number[][];
  /** Position within the allowed range of t, from 0 to 1. */
  shift: number;
  filler: number;
  fillerSize: number;
  removed: number;
  tokens: number;
  seed: number;
}

const config = defineConfig<Config>({
  view: choice(['same', 'quiet', 'untrained'], 'same'),
  // Natural logarithms of 4, 3, 2 and 1: softmax turns them into weights 0.4, 0.3, 0.2, 0.1.
  scores: vec([1.386294, 1.098612, 0.693147, 0], { min: -6, max: 6 }),
  values: mat(
    [
      [1, 0],
      [0, 1],
      [-1, 0],
      [0, -1],
    ],
    { min: -3, max: 3 },
  ),
  shift: num(1, { min: 0, max: 1 }),
  filler: num(4, { min: 0, max: 6 }),
  fillerSize: num(0, { min: 0, max: 2 }),
  removed: num(0, { min: 0, max: 3, integer: true }),
  tokens: num(5, { min: 3, max: 6, integer: true }),
  seed: seed(1),
});

const TOKENS = ['A', 'B', 'C', 'D'];
const WORDS = ['the', 'cat', 'sat', 'on', 'a', 'mat'];

const vector = (v: readonly number[]) => `[${v.map((n) => fmt(n, 3)).join(', ')}]`;

function SameOutput({ config: c, set }: LabProps<Config>) {
  const base = useMemo(() => softmax(c.scores), [c.scores]);
  const n = useMemo(() => unchangedDirection(c.values), [c.values]);
  const [lo, hi] = shiftRange(base, n);
  const t = lo + c.shift * (hi - lo);
  const other = shiftWeights(base, n, t);
  const [a, b] = [weightedSum(base, c.values), weightedSum(other, c.values)];
  const [activeOp] = useActiveOp();
  usePublish(
    useMemo(
      () => ({
        symbols: { t: fmt(t, 3), n: vector(n), o: vector(a) },
        tensors: [],
      }),
      [t, n, a],
    ),
  );
  const extent = 1.2 * Math.max(1, ...c.values.flat().map(Math.abs));
  return (
    <LabLayout
      controls={
        <ControlGroup title="Change the first weights">
          {TOKENS.map((name, j) => (
            <ParameterSlider
              key={name}
              label={`Score of token ${name}`}
              value={c.scores[j]!}
              min={-3}
              max={3}
              step={0.1}
              onChange={(v) => set({ scores: c.scores.map((s, i) => (i === j ? v : s)) })}
            />
          ))}
        </ControlGroup>
      }
    >
      <Panel title="Two sets of weights" ops={['weights', 'shift']}>
        <ParameterSlider
          label="Shift along n"
          value={c.shift}
          min={0}
          max={1}
          step={0.01}
          onChange={(shift) => set({ shift })}
          hint="From one end of the allowed range to the other."
        />
        <div className="grid gap-5 @lg:grid-cols-2">
          {(
            [
              ['First weights, softmax of the scores', base],
              [`Second weights, t = ${fmt(t, 3)}`, other],
            ] as const
          ).map(([title, weights]) => (
            <div key={title} className="min-w-0 space-y-1">
              <h4 className="text-sm font-semibold">{title}</h4>
              <SignedBars
                label={title}
                peak={1}
                positive
                items={weights.map((value, j) => ({ name: `token ${TOKENS[j]}`, value }))}
                role="hidden"
              />
              <p className="text-sm">
                Output{' '}
                <span className="font-mono text-output">
                  {vector(weightedSum(weights, c.values))}
                </span>
              </p>
            </div>
          ))}
        </div>
        <p role="status" className="text-sm">
          Largest weight: token {TOKENS[base.indexOf(Math.max(...base))]} before, token{' '}
          {TOKENS[other.indexOf(Math.max(...other))]} after. The outputs differ by{' '}
          {Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!) < 1e-9
            ? 'nothing'
            : vector([a[0]! - b[0]!, a[1]! - b[1]!])}
          .
        </p>
      </Panel>
      <Panel title="Value vectors and their weighted sum" ops={['values', 'sum']}>
        <div className="grid items-start gap-5 @lg:grid-cols-2">
          <MatrixGrid
            label="Value vectors, one row per token"
            role="input"
            data={c.values}
            rowLabels={TOKENS.map((x) => `token ${x}`)}
            colLabels={['first', 'second']}
            onEdit={(i, j, v) =>
              set({
                values: c.values.map((row, r) => row.map((x, k) => (r === i && k === j ? v : x))),
              })
            }
            min={-3}
            max={3}
          />
          <div className="min-w-0 space-y-2">
            <Plot
              title={`The four value vectors and the output ${vector(a)}, which both sets of weights give`}
              x={[-extent, extent]}
              y={[-extent, extent]}
              height={260}
              square
              origin
            >
              {c.values.map((v, j) => (
                <g key={j}>
                  <Arrow from={[0, 0]} to={[v[0]!, v[1]!]} role="input" width={2} />
                  <PlotLabel at={[v[0]!, v[1]!]} dx={4} dy={-6}>
                    {TOKENS[j]}
                  </PlotLabel>
                </g>
              ))}
              <Arrow
                from={[0, 0]}
                to={[a[0]!, a[1]!]}
                role="output"
                width={activeOp === 'sum' ? 7 : 4}
              />
            </Plot>
            <Legend
              items={[
                { label: 'value vectors', role: 'input' },
                { label: 'output, both times', role: 'output' },
              ]}
            />
          </div>
        </div>
        <p className="text-sm">
          The direction n is <span className="font-mono">{vector(n)}</span>: its entries add to 0,
          and the value vectors weighted by it add to the zero vector. So adding it to the weights
          changes neither their total nor the output.
        </p>
      </Panel>
    </LabLayout>
  );
}

function QuietToken({ config: c, set }: LabProps<Config>) {
  const weights = useMemo(() => softmax([c.filler, 1, 0.5, 0]), [c.filler]);
  const values = useMemo(
    () => [
      [c.fillerSize, 0],
      [1, 1],
      [-1, 1],
      [0, -1],
    ],
    [c.fillerSize],
  );
  const effects = tokenEffects(weights, values);
  const output = weightedSum(weights, values);
  const i = c.removed;
  const zeroed = weightedSum(
    weights.map((w, j) => (j === i ? 0 : w)),
    values,
  );
  const names = ['filler', 'B', 'C', 'D'];
  usePublish(useMemo(() => ({ symbols: { o: vector(output) }, tensors: [] }), [output]));
  return (
    <LabLayout
      controls={
        <ControlGroup title="The filler token">
          <ParameterSlider
            label="Its score"
            value={c.filler}
            min={0}
            max={6}
            step={0.1}
            onChange={(filler) => set({ filler })}
          />
          <ParameterSlider
            label="Length of its value vector"
            role="input"
            value={c.fillerSize}
            min={0}
            max={2}
            step={0.05}
            onChange={(fillerSize) => set({ fillerSize })}
          />
          <Select
            label="Token to remove"
            value={String(i)}
            options={names.map((name, j) => ({ value: String(j), label: `token ${name}` }))}
            onChange={(v) => set({ removed: Number(v) })}
          />
        </ControlGroup>
      }
    >
      <Panel title="Weight and contribution" ops={['weights', 'values', 'sum']}>
        <div className="grid gap-5 @lg:grid-cols-2">
          <div className="min-w-0">
            <h4 className="text-sm font-semibold">Attention weight</h4>
            <SignedBars
              label="Attention weight"
              peak={1}
              positive
              role="hidden"
              items={effects.map((e, j) => ({ name: names[j]!, value: e.weight }))}
            />
          </div>
          <div className="min-w-0">
            <h4 className="text-sm font-semibold">Length of weight × value</h4>
            <SignedBars
              label="Length of the contribution"
              peak={1}
              positive
              items={effects.map((e, j) => ({ name: names[j]!, value: e.contributionNorm }))}
            />
          </div>
        </div>
        <p className="text-sm">
          Output <span className="font-mono text-output">{vector(output)}</span>.
        </p>
      </Panel>
      <Panel title={`Removing token ${names[i]}, two ways`} ops={['sum', 'weights']}>
        <table className="w-full text-sm">
          <caption className="sr-only">Output after removing the token</caption>
          <thead>
            <tr className="text-muted">
              <th scope="col" className="text-left font-medium">
                How
              </th>
              <th scope="col" className="text-right font-medium">
                Output
              </th>
              <th scope="col" className="text-right font-medium">
                Moved by
              </th>
            </tr>
          </thead>
          <tbody>
            {(
              [
                ['Drop its term, keep other weights', zeroed],
                [
                  'Delete it before softmax, so others are rescaled',
                  weightedSum(
                    softmax([c.filler, 1, 0.5, 0].map((s, j) => (j === i ? -Infinity : s))),
                    values,
                  ),
                ],
              ] as const
            ).map(([how, o]) => (
              <tr key={how} className="border-t border-line">
                <th scope="row" className="py-1 pr-2 text-left font-normal">
                  {how}
                </th>
                <td className="text-right font-mono tabular-nums">{vector(o)}</td>
                <td className="text-right font-mono tabular-nums">
                  {fmt(Math.hypot(o[0]! - output[0]!, o[1]! - output[1]!), 3)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-sm">
          A large weight on a token whose value vector is zero adds nothing to the sum. It still
          matters in one way: the weights share a total of 1, so it holds the others down. The two
          kinds of removal answer different questions.
        </p>
      </Panel>
    </LabLayout>
  );
}

function Untrained({ config: c, set }: LabProps<Config>) {
  const { weights } = useMemo(() => untrainedAttention(c.tokens, c.seed), [c.tokens, c.seed]);
  const words = WORDS.slice(0, c.tokens);
  usePublish(
    useMemo(
      () => ({
        symbols: {},
        tensors: [
          {
            id: 'A',
            name: 'untrained attention weights',
            shape: [c.tokens, c.tokens],
            axes: ['query token', 'key token'],
            data: weights.flat(),
            role: 'hidden' as const,
            operationId: 'weights',
          },
        ],
      }),
      [weights, c.tokens],
    ),
  );
  return (
    <LabLayout
      controls={
        <ControlGroup title="Random toy">
          <ParameterSlider
            label="Tokens"
            role="input"
            value={c.tokens}
            min={3}
            max={6}
            step={1}
            digits={0}
            onChange={(v) => set({ tokens: Math.round(v) })}
          />
          <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
        </ControlGroup>
      }
    >
      <Panel title="Attention from random weights" ops={['weights']}>
        <MatrixGrid
          label="Attention weights of an untrained layer"
          data={weights}
          rowLabels={words}
          colLabels={words}
          rowTitle="query"
          colTitle="key"
          domain={1}
        />
        <p className="text-sm">
          Every embedding and projection here is a random number. There are still strong cells and
          patterns that invite a story, and another seed tells a different one. A pattern is not
          evidence that a model learned something until it is compared with what an untrained one
          shows.
        </p>
      </Panel>
    </LabLayout>
  );
}

function AttentionPatterns(props: LabProps<Config>) {
  const { config: c, set } = props;
  const View = { same: SameOutput, quiet: QuietToken, untrained: Untrained }[c.view];
  return (
    <div className="space-y-5">
      <Segmented
        label="Demonstration"
        value={c.view}
        options={[
          { value: 'same', label: 'Same output' },
          { value: 'quiet', label: 'Heavy but silent' },
          { value: 'untrained', label: 'Untrained maps' },
        ]}
        onChange={(view) => set({ view })}
      />
      <Callout title="Nothing here is trained">
        <p className="text-sm">
          {c.view === 'untrained'
            ? 'These are random weights applied to random embeddings. The words are only labels.'
            : 'The scores and value vectors are chosen by hand to make one point exactly. They show what can happen, not how often it happens in a trained model.'}
        </p>
      </Callout>
      <View {...props} />
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'attention-patterns',
  title: 'Read attention weights with care',
  summary: 'Why a large attention weight is not by itself an explanation of an output.',
  config,
  Component: AttentionPatterns,
  presets: [
    { id: 'same', label: 'Different weights, same output', config: config.defaults },
    { id: 'quiet', label: 'Large weight, no effect', config: { view: 'quiet' } },
    { id: 'untrained', label: 'Untrained attention', config: { view: 'untrained' } },
  ],
  equations: attentionExplanationEquations,
  code: [
    {
      language: 'steps',
      code: `
Softmax the scores to get one weight per token  #@weights
Multiply each value vector by its weight and add  #@values
The sum is the output  #@sum
Move the weights along a direction that leaves the sum and the total unchanged  #@shift`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

V = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])   #@values
a = np.array([0.4, 0.3, 0.2, 0.1])                 #@weights
n = np.array([-1, 1, -1, 1])
print(n.sum(), n @ V)                              # both zero
b = a + 0.1 * n                                    #@shift
print(a @ V, b @ V, b)                             #@sum`,
    },
  ],
  simplifications: [
    'One query, a few tokens and no layers around the attention step. In a real model the output passes through projections, residual connections and many later layers.',
    'The second set of weights is chosen freely. Being able to write it down does not mean a trained model could be made to produce it everywhere.',
  ],
});
