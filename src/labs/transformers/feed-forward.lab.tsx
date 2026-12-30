import { useMemo, useState } from 'react';
import { PlaybackControls, Segmented, SeedControl, Select, Toggle } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { ffnEquation, geluEquation, swigluEquation } from '@/content/equations/transformer';
import type { Role } from '@/content/types';
import { shapeOf } from '@/engine/linear-algebra';
import {
  feedForward,
  ffnParameterCount,
  initFeedForward,
  swigluWidth,
  type FfnKind,
} from '@/engine/transformer';
import { bool, choice, defineConfig, mat, seed } from '@/lib/config';
import { cx, fmtInt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { defineLab, type LabProps } from '../types';
import { names } from './block/common';

const D = 4;
const LIMIT = 5;
const KINDS: { value: FfnKind; label: string }[] = [
  { value: 'relu', label: 'Linear, ReLU, linear' },
  { value: 'gelu', label: 'Linear, GELU, linear' },
  { value: 'swiglu', label: 'SwiGLU' },
];
/** The first and third rows are identical on purpose. */
const DEFAULT_X = [
  [1, -0.5, 0.5, 2],
  [-1, 1, 0, 0.5],
  [1, -0.5, 0.5, 2],
];

interface Config {
  x: number[][];
  kind: FfnKind;
  width: '3' | '6' | '9' | '12' | '16';
  matched: boolean;
  seed: number;
}
const config = defineConfig<Config>({
  x: mat(DEFAULT_X, { min: -LIMIT, max: LIMIT, maxRows: 3, maxCols: D }),
  kind: choice(['relu', 'gelu', 'swiglu'], 'swiglu'),
  width: choice(['3', '6', '9', '12', '16'], '6'),
  matched: bool(true),
  seed: seed(3),
});

const POSITIONS = names('position ', 3);
const ROWS = names('pos\u00a0', 3);

function FeedForwardLab({ config: c, set }: LabProps<Config>) {
  const dff = Number(c.width);
  const runs = useMemo(
    () =>
      KINDS.map(({ value, label }) => {
        const width = value === 'swiglu' && c.matched ? swigluWidth(dff) : dff;
        const params = initFeedForward(D, width, value, c.seed);
        return {
          kind: value,
          label,
          width,
          params,
          trace: feedForward(c.x, params),
          count: ffnParameterCount(D, width, value),
        };
      }),
    [c, dff],
  );
  const run = runs.find((r) => r.kind === c.kind)!;
  const { trace, width } = run;
  const gated = trace.gateValues !== null;
  const [position, setPosition] = useState('0');
  const p = Number(position);
  const alone = useMemo(() => feedForward([c.x[p]!], run.params).output, [c.x, p, run.params]);
  const aloneMatches = alone[0]!.every((v, j) => Math.abs(v - trace.output[p]![j]!) < 1e-12);
  const twins = c.x[0]!.every((v, j) => v === c.x[2]![j]);

  const stages: { id: string; name: string; data: number[][]; role: Role; text: string }[] = [
    {
      id: 'input',
      name: 'Input x',
      data: c.x,
      role: 'input',
      text: `${D} numbers per position.`,
    },
    {
      id: 'projected',
      name: gated ? 'x W' : 'x W1 + b1',
      data: trace.projected,
      role: 'hidden',
      text: `A linear map widens each position from ${D} to ${width} numbers.`,
    },
    {
      id: 'activated',
      name: gated ? 'Gate: Swish(x W)' : c.kind === 'gelu' ? 'GELU(x W1 + b1)' : 'ReLU(x W1 + b1)',
      data: trace.activated,
      role: 'hidden',
      text: gated
        ? 'Swish turns the projection into the gate. A gate value is not limited to 0 to 1.'
        : c.kind === 'gelu'
          ? 'GELU scales each number by a smooth factor between 0 and 1.'
          : 'ReLU replaces every negative number with 0.',
    },
    ...(gated
      ? [
          {
            id: 'gate',
            name: 'Values: x V',
            data: trace.gateValues!,
            role: 'param' as const,
            text: 'A second linear map of the same input, with its own weights and no activation.',
          },
          {
            id: 'product',
            name: 'Gate times values',
            data: trace.hidden,
            role: 'hidden' as const,
            text: 'Each value is multiplied by its gate, entry by entry.',
          },
        ]
      : []),
    {
      id: 'output',
      name: 'Output',
      data: trace.output,
      role: 'output',
      text: `A second linear map returns to ${D} numbers per position.`,
    },
  ];
  const playback = usePlayback(stages.length, { stepMs: 1500 });
  const stage = stages[playback.index]!;
  const [activeOp, setActiveOp] = useActiveOp();

  usePublish(
    useMemo(() => {
      const tensor = (id: string, name: string, data: number[][], role: Role): NamedTensor => ({
        id,
        name,
        shape: shapeOf(data),
        axes: ['position', 'feature'],
        data: data.flat(),
        role,
        operationId: id,
      });
      return {
        symbols: {
          x: `[3, ${D}]`,
          w1: `[${D}, ${width}]`,
          w2: `[${width}, ${D}]`,
          w: `[${D}, ${width}]`,
          out: `[3, ${D}]`,
        },
        tensors: [
          tensor('input', 'x', c.x, 'input'),
          tensor('activated', 'activated', trace.activated, 'hidden'),
          tensor('output', 'output', trace.output, 'output'),
        ],
      };
    }, [c.x, trace, width]),
  );

  const seek = (i: number) => {
    playback.seek(i);
    setActiveOp(stages[i]!.id);
  };
  const highlightRow = (i: number) => i === p;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <Segmented
          label="Network"
          value={c.kind}
          options={KINDS}
          onChange={(kind) => set({ kind })}
        />
        <Select
          label="Hidden width d_ff"
          value={c.width}
          options={(['3', '6', '9', '12', '16'] as const).map((w) => ({ value: w, label: w }))}
          onChange={(w) => set({ width: w })}
        />
        <Toggle
          label="SwiGLU uses 2/3 of the width"
          checked={c.matched}
          onChange={(matched) => set({ matched })}
        />
        <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
      </div>

      <div className="flex flex-wrap items-start gap-x-8 gap-y-4">
        <div className="max-w-full min-w-0">
          <p className="mb-1 text-sm font-semibold">Edit the input, [3, {D}]</p>
          <MatrixGrid
            label="Input x"
            data={c.x}
            role="input"
            rowLabels={ROWS}
            min={-LIMIT}
            max={LIMIT}
            highlight={highlightRow}
            onEdit={(i, j, v) =>
              set({ x: c.x.map((r, a) => r.map((old, b) => (a === i && b === j ? v : old))) })
            }
          />
        </div>
        <div className="max-w-full min-w-0">
          <p className="mb-1 text-sm font-semibold">Output, [3, {D}]</p>
          <MatrixGrid
            label="Network output"
            data={trace.output}
            role="output"
            rowLabels={ROWS}
            highlight={highlightRow}
          />
        </div>
      </div>

      <div className="space-y-2 rounded-md bg-raised px-4 py-3 text-sm">
        <Segmented
          label="Position to follow"
          value={position}
          options={POSITIONS.map((label, i) => ({ value: String(i), label }))}
          onChange={setPosition}
        />
        <p className="max-w-[72ch]" aria-live="polite">
          Every position goes through the same weights, one at a time. Run on its own,{' '}
          {POSITIONS[p]} gives {aloneMatches ? 'exactly' : 'something other than'} row {p + 1} of
          the output.{' '}
          {twins
            ? 'Positions 1 and 3 have identical inputs, so their outputs are identical: the network cannot tell where a row sits.'
            : 'Positions 1 and 3 now differ, so their outputs differ. Editing one row never changes another row of the output.'}
        </p>
      </div>

      <div className="space-y-3">
        <PlaybackControls playback={playback} unit="Stage" describe={() => stage.text} />
        <ol className="flex flex-wrap gap-1.5" aria-label="Stages">
          {stages.map((s, i) => (
            <li key={s.id}>
              <button
                type="button"
                aria-pressed={i === playback.index}
                onClick={() => seek(i)}
                className={cx(
                  'min-h-9 rounded-md border px-3 text-sm',
                  i === playback.index
                    ? 'border-text bg-raised font-medium'
                    : 'border-line hover:border-line-strong',
                  activeOp === s.id && 'outline-2 outline-offset-2 outline-text',
                )}
              >
                {s.name}
              </button>
            </li>
          ))}
        </ol>
        <p className="text-sm font-semibold">
          {stage.name} for {POSITIONS[p]}, [1, {stage.data[0]!.length}]
        </p>
        <MatrixGrid
          label={`${stage.name}, ${POSITIONS[p]}`}
          data={[stage.data[p]!]}
          role={stage.role}
          rowLabels={[POSITIONS[p]!]}
          colLabels={names('', stage.data[0]!.length)}
        />
        {gated && stage.id === 'product' && (
          <div
            className="overflow-x-auto"
            tabIndex={0}
            role="group"
            aria-label="Gate, value and product for each hidden unit"
          >
            <table className="font-mono text-sm tabular-nums">
              <caption className="sr-only">
                Gate times value for each hidden unit of {POSITIONS[p]}
              </caption>
              <tbody>
                {(
                  [
                    ['gate', trace.activated[p]!],
                    ['value', trace.gateValues![p]!],
                    ['product', trace.hidden[p]!],
                  ] as const
                ).map(([label, row]) => (
                  <tr key={label} className="border-t border-line text-right">
                    <th scope="row" className="pr-3 text-left font-sans font-medium">
                      {label}
                    </th>
                    {row.map((v, j) => (
                      <td key={j} className="min-w-16 px-2 py-1">
                        {v.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="space-y-2 border-t border-line pt-4">
        <p className="text-sm font-semibold">The three networks on the same input</p>
        <div
          className="overflow-x-auto"
          tabIndex={0}
          role="group"
          aria-label="Comparison of the three networks"
        >
          <table className="text-sm">
            <caption className="sr-only">Width, shapes, parameter count and output</caption>
            <thead className="text-muted">
              <tr>
                {[
                  'Network',
                  'd_ff',
                  'Parameters',
                  'Weight matrices',
                  `Output, ${POSITIONS[p]}`,
                ].map((h) => (
                  <th key={h} scope="col" className="py-1 pr-5 text-left font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr
                  key={r.kind}
                  className={cx('border-t border-line', r.kind === c.kind && 'bg-raised')}
                >
                  <th scope="row" className="py-1 pr-5 text-left font-normal">
                    {r.label}
                  </th>
                  <td className="py-1 pr-5 font-mono">{r.width}</td>
                  <td className="py-1 pr-5 font-mono">{fmtInt(r.count)}</td>
                  <td className="py-1 pr-5 font-mono whitespace-nowrap">
                    {r.kind === 'swiglu'
                      ? `two [${D}, ${r.width}], one [${r.width}, ${D}]`
                      : `[${D}, ${r.width}], [${r.width}, ${D}]`}
                  </td>
                  <td className="py-1 font-mono whitespace-nowrap">
                    {r.trace.output[p]!.map((v) => v.toFixed(2)).join(', ')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="max-w-[72ch] text-sm text-muted">
          ReLU and GELU share the same random weights here, so only the activation differs. SwiGLU
          has no biases. The outputs come from untrained weights, so none of them is better than
          another.
        </p>
      </div>
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'feed-forward',
  title: 'Feed-forward networks',
  summary: 'Compare ReLU, GELU and SwiGLU networks on the same three positions.',
  config,
  Component: FeedForwardLab,
  presets: [
    { id: 'swiglu', label: 'SwiGLU', config: { kind: 'swiglu' } },
    { id: 'relu', label: 'ReLU (2017)', config: { kind: 'relu' } },
    { id: 'gelu', label: 'GELU', config: { kind: 'gelu' } },
  ],
  equations: [ffnEquation, swigluEquation, geluEquation],
  code: [
    {
      language: 'steps',
      code: `
Take one row per position  #@input
Project it to the wider hidden size  #@projected
Apply the activation (for SwiGLU this is the gate)  #@activated
SwiGLU only: project the input a second time  #@gate
SwiGLU only: multiply gate and values entry by entry  #@product
Project back to the model width  #@output`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
d, d_ff = 4, 6
x = rng.normal(size=(3, d))  #@input
W1, b1 = rng.normal(size=(d, d_ff)) / 2, np.zeros(d_ff)
W2, b2 = rng.normal(size=(d_ff, d)) / np.sqrt(d_ff), np.zeros(d)

hidden = np.maximum(x @ W1 + b1, 0)  #@activated
relu_out = hidden @ W2 + b2  #@output

# SwiGLU, with two thirds of the width and no biases
d_g = round(2 * d_ff / 3)
W, V = rng.normal(size=(d, d_g)) / 2, rng.normal(size=(d, d_g)) / 2
W_out = rng.normal(size=(d_g, d)) / np.sqrt(d_g)
z = x @ W  #@projected
gate = z / (1 + np.exp(-z))  #@activated
values = x @ V  #@gate
product = gate * values  #@product
swiglu_out = product @ W_out  #@output

# Each position is processed on its own
assert np.allclose((np.maximum(x[1:2] @ W1 + b1, 0)) @ W2 + b2, relu_out[1:2])`,
    },
    {
      language: 'pytorch',
      note: 'Not run here: PyTorch is not installed.',
      code: `
import torch
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w = nn.Linear(d, d_ff, bias=False)
        self.v = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        gate = nn.functional.silu(self.w(x))  #@activated
        return self.w2(gate * self.v(x))  #@product`,
    },
  ],
  simplifications: [
    'Width 4 and three positions, with random untrained weights.',
    'Real models use widths in the hundreds or thousands, with dropout in some and not others.',
  ],
});
