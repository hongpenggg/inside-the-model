import { useMemo, useState } from 'react';
import { ControlGroup, Segmented, Select, TextInput } from '@/components/controls';
import { usePublish, type NamedTensor } from '@/components/inspector/store';
import { Callout } from '@/components/ui/misc';
import { flatIndexEquations } from '@/content/equations/tensors';
import {
  at,
  concat,
  EngineError,
  formatShape,
  parseShape,
  permute,
  range,
  reshape,
  slice,
  sizeOf,
  strides,
  tensor,
  unravel,
  type SliceSpec,
  type Tensor,
} from '@/engine/core';
import { choice, defineConfig, num, text, vec } from '@/lib/config';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { axisNote, TensorSlices } from './TensorSlices';

const LAYOUTS = {
  vector: ['feature'],
  matrix: ['sequence', 'feature'],
  sequences: ['batch', 'sequence', 'feature'],
  channels: ['batch', 'channel', 'feature'],
  heads: ['batch', 'head', 'sequence', 'feature'],
} as const;
type Layout = keyof typeof LAYOUTS;
type AxisName = 'batch' | 'sequence' | 'feature' | 'head' | 'channel';
type Op = 'reshape' | 'permute' | 'slice' | 'concat';

interface Config {
  layout: Layout;
  batch: number;
  sequence: number;
  feature: number;
  head: number;
  channel: number;
  op: Op;
  reshapeTo: string;
  order: number[];
  sliceAxis: number;
  sliceMode: 'index' | 'range';
  sliceStart: number;
  sliceStop: number;
  concatAxis: number;
  concatSize: number;
}

const size = (def: number) => num(def, { min: 1, max: 4, integer: true });
const axisNumber = num(0, { min: 0, max: 3, integer: true });
const config = defineConfig<Config>({
  layout: choice(Object.keys(LAYOUTS) as Layout[], 'sequences'),
  batch: size(2),
  sequence: size(3),
  feature: size(4),
  head: size(2),
  channel: size(2),
  op: choice(['reshape', 'permute', 'slice', 'concat'], 'reshape'),
  reshapeTo: text('6, 4', 40),
  order: vec([0, 2, 1], { min: 0, max: 3, minLength: 1, maxLength: 4 }),
  sliceAxis: axisNumber,
  sliceMode: choice(['index', 'range'], 'index'),
  sliceStart: num(0, { min: 0, max: 3, integer: true }),
  sliceStop: num(2, { min: 1, max: 4, integer: true }),
  concatAxis: axisNumber,
  concatSize: size(2),
});

/** The second operand of a concatenation counts up from here, so its values stand out. */
const SECOND_START = 100;

interface Outcome {
  tensor: Tensor;
  axes: string[];
  /** For each output position, the input position it came from, or null if it came from B. */
  from: (number | null)[];
  /** The second input, for concatenation. */
  other?: Tensor;
}

/** Runs the chosen operation. Only the engine decides what is allowed. */
function apply(input: Tensor, axes: string[], c: Config): Outcome {
  const rank = input.shape.length;
  if (c.op === 'reshape') {
    const r = reshape(input, parseShape(c.reshapeTo));
    return { tensor: r.tensor, axes: r.tensor.shape.map((_, k) => `axis ${k}`), from: r.source };
  }
  if (c.op === 'permute') {
    const order = orderFor(c.order, rank);
    const r = permute(input, order);
    return { tensor: r.tensor, axes: order.map((k) => at(axes, k)), from: r.source };
  }
  if (c.op === 'slice') {
    const axis = Math.min(c.sliceAxis, rank - 1);
    const dim = at(input.shape, axis);
    const start = Math.min(c.sliceStart, dim - 1);
    const spec: SliceSpec =
      c.sliceMode === 'index' ? start : { start, stop: Math.min(c.sliceStop, dim) };
    const r = slice(
      input,
      range(rank).map((k) => (k === axis ? spec : null)),
    );
    return {
      tensor: r.tensor,
      axes: axes.filter((_, k) => k !== axis || c.sliceMode === 'range'),
      from: r.source,
    };
  }
  const axis = Math.min(c.concatAxis, rank - 1);
  const shape = input.shape.map((d, k) => (k === axis ? c.concatSize : d));
  const other = tensor(
    shape,
    range(sizeOf(shape)).map((i) => SECOND_START + i),
  );
  const r = concat([input, other], axis);
  return {
    tensor: r.tensor,
    axes,
    from: r.source.map((s) => (s.input === 0 ? s.flat : null)),
    other,
  };
}

/** The stored order if it fits the rank, otherwise a swap of the last two axes. */
function orderFor(order: number[], rank: number): number[] {
  if (order.length === rank) return order;
  const swapped = range(rank);
  if (rank >= 2) [swapped[rank - 2], swapped[rank - 1]] = [rank - 1, rank - 2];
  return swapped;
}

/** A position in words: by axis name where the axes have names, otherwise as a list of indices. */
function where(t: Tensor, axes: readonly string[], flat: number): string {
  const index = unravel(t.shape, flat);
  if (index.length === 0) return 'no indices (a scalar)';
  return axes.some((a) => a.startsWith('axis '))
    ? `index ${formatShape(index)}`
    : index.map((i, k) => `${axes[k]} ${i}`).join(', ');
}

function TensorShapes({ config: c, set }: LabProps<Config>) {
  const axes = useMemo<AxisName[]>(() => [...LAYOUTS[c.layout]], [c.layout]);
  const rank = axes.length;
  const input = useMemo(() => {
    const shape = axes.map((name) => c[name]);
    return tensor(shape, range(sizeOf(shape)));
  }, [axes, c]);
  const [picked, setPicked] = useState(6);
  const selected = Math.min(picked, input.data.length - 1);

  const result = useMemo(() => {
    try {
      return { ok: true as const, ...apply(input, axes, c) };
    } catch (error) {
      if (!(error instanceof EngineError)) throw error;
      return { ok: false as const, message: error.message };
    }
  }, [input, axes, c]);
  const landed = result.ok ? result.from.indexOf(selected) : -1;

  usePublish(
    useMemo(() => {
      const named = (
        id: string,
        name: string,
        t: Tensor,
        names: readonly string[],
        role: NamedTensor['role'],
        operationId?: string,
      ): NamedTensor => ({
        id,
        name,
        shape: t.shape,
        axes: names,
        data: t.data,
        role,
        operationId,
      });
      return {
        symbols: {
          flat: String(selected),
          index: formatShape(unravel(input.shape, selected)),
          stride: formatShape(strides(input.shape)),
        },
        tensors: [
          named('input', 'Input', input, axes, 'input', 'index'),
          ...(result.ok
            ? [named('result', 'Result', result.tensor, result.axes, 'output', c.op)]
            : []),
        ],
      };
    }, [input, axes, result, selected, c.op]),
  );

  const axisOptions = axes.map((name, k) => ({ value: String(k), label: `${k}: ${name}` }));
  const sliceAxis = Math.min(c.sliceAxis, rank - 1);
  const sliceDim = at(input.shape, sliceAxis);
  const sliceStart = Math.min(c.sliceStart, sliceDim - 1);
  const order = orderFor(c.order, rank);
  const numbers = (from: number, to: number) =>
    range(to - from + 1).map((i) => ({ value: String(from + i), label: String(from + i) }));

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Tensor">
            <Select
              label="Axes"
              value={c.layout}
              options={(Object.keys(LAYOUTS) as Layout[]).map((k) => ({
                value: k,
                label: LAYOUTS[k].join(', '),
              }))}
              onChange={(layout) => {
                const last = at(LAYOUTS[layout], LAYOUTS[layout].length - 1);
                set({ layout, reshapeTo: `-1, ${c[last]}` });
              }}
            />
            <div className="grid grid-cols-2 gap-2">
              {axes.map((name) => (
                <Select
                  key={name}
                  label={`Size of ${name}`}
                  value={String(c[name])}
                  options={numbers(1, 4)}
                  onChange={(v) => set({ [name]: Number(v) })}
                />
              ))}
            </div>
          </ControlGroup>
          <ControlGroup title="Operation">
            <Select<Op>
              label="Kind"
              value={c.op}
              options={[
                { value: 'reshape', label: 'Reshape' },
                { value: 'permute', label: 'Permute' },
                { value: 'slice', label: 'Slice' },
                { value: 'concat', label: 'Concatenate' },
              ]}
              onChange={(op) => set({ op })}
            />
            {c.op === 'reshape' && (
              <TextInput
                label="New shape"
                value={c.reshapeTo}
                maxLength={40}
                onChange={(reshapeTo) => set({ reshapeTo })}
                hint="Sizes separated by commas. One may be -1."
              />
            )}
            {c.op === 'permute' && (
              <div className="space-y-2">
                {order.map((from, k) => (
                  <Select
                    key={k}
                    label={`New axis ${k} is old axis`}
                    value={String(from)}
                    options={axisOptions}
                    onChange={(v) => set({ order: order.map((o, i) => (i === k ? Number(v) : o)) })}
                  />
                ))}
              </div>
            )}
            {c.op === 'slice' && (
              <div className="space-y-2">
                <Select
                  label="Axis to slice"
                  value={String(sliceAxis)}
                  options={axisOptions}
                  onChange={(v) => set({ sliceAxis: Number(v) })}
                />
                <Segmented<'index' | 'range'>
                  label="Take"
                  value={c.sliceMode}
                  options={[
                    { value: 'index', label: 'One index' },
                    { value: 'range', label: 'A range' },
                  ]}
                  onChange={(sliceMode) => set({ sliceMode })}
                />
                <Select
                  label={c.sliceMode === 'index' ? 'Index' : 'Start'}
                  value={String(sliceStart)}
                  options={numbers(0, sliceDim - 1)}
                  onChange={(v) => set({ sliceStart: Number(v) })}
                />
                {c.sliceMode === 'range' && (
                  <Select
                    label="Stop (not included)"
                    value={String(Math.min(c.sliceStop, sliceDim))}
                    options={numbers(1, sliceDim)}
                    onChange={(v) => set({ sliceStop: Number(v) })}
                  />
                )}
              </div>
            )}
            {c.op === 'concat' && (
              <div className="space-y-2">
                <Select
                  label="Join along axis"
                  value={String(Math.min(c.concatAxis, rank - 1))}
                  options={axisOptions}
                  onChange={(v) => set({ concatAxis: Number(v) })}
                />
                <Select
                  label="Size of B on that axis"
                  value={String(c.concatSize)}
                  options={numbers(1, 4)}
                  onChange={(v) => set({ concatSize: Number(v) })}
                />
              </div>
            )}
          </ControlGroup>
        </>
      }
      footer={
        <>
          <p aria-live="polite" className="max-w-[68ch]">
            The selected value {input.data[selected]} sits at {where(input, axes, selected)}, flat
            position {selected}.{' '}
            {!result.ok
              ? 'There is no result to find it in.'
              : landed < 0
                ? 'It is not part of the result.'
                : `In the result it is at ${where(result.tensor, result.axes, landed)}, flat position ${landed}.`}
          </p>
          <FlatStrip label="Stored order before" values={input.data} selected={selected} />
          {result.ok && (
            <FlatStrip label="Stored order after" values={result.tensor.data} selected={landed} />
          )}
        </>
      }
    >
      <section aria-label="Input tensor" className="space-y-2">
        <h4 className="text-base font-semibold">
          Input, shape <span className="font-mono text-input">{formatShape(input.shape)}</span>
        </h4>
        <p className="text-sm text-muted">
          {axes.map((a, k) => `${a} ${at(input.shape, k)}`).join(', ')}. {axisNote(axes)} Select a
          value to follow it.
        </p>
        <TensorSlices
          label="Input"
          tensor={input}
          axes={axes}
          role="input"
          selected={selected}
          onSelect={setPicked}
        />
      </section>
      <section aria-label="Result tensor" className="space-y-2 border-t border-line pt-4">
        {result.ok ? (
          <>
            {result.other && (
              <div className="space-y-2 pb-2">
                <h4 className="text-base font-semibold">
                  Second input B, shape{' '}
                  <span className="font-mono text-param">{formatShape(result.other.shape)}</span>
                </h4>
                <TensorSlices label="B" tensor={result.other} axes={axes} role="param" />
              </div>
            )}
            <h4 className="text-base font-semibold">
              Result, shape{' '}
              <span className="font-mono text-output">{formatShape(result.tensor.shape)}</span>
            </h4>
            <p className="text-sm text-muted">{axisNote(result.axes)}</p>
            <TensorSlices
              label="Result"
              tensor={result.tensor}
              axes={result.axes}
              role="output"
              selected={landed}
              onSelect={(flat) => {
                const source = result.from[flat];
                if (source !== null && source !== undefined) setPicked(source);
              }}
            />
          </>
        ) : (
          <Callout tone="error" title="That operation is not possible">
            {result.message}
          </Callout>
        )}
      </section>
    </LabLayout>
  );
}

function FlatStrip({
  label,
  values,
  selected,
}: {
  label: string;
  values: readonly number[];
  selected: number;
}) {
  return (
    <div>
      <p className="mb-1 text-sm text-muted">{label}</p>
      <ol aria-label={label} className="flex flex-wrap gap-x-1 gap-y-1 font-mono text-sm">
        {values.map((v, i) => (
          <li
            key={i}
            aria-current={i === selected || undefined}
            className="min-w-8 rounded-sm bg-raised px-1 text-center tabular-nums aria-current:bg-text aria-current:font-bold aria-current:text-bg"
          >
            {v}
          </li>
        ))}
      </ol>
    </div>
  );
}

export const lab = defineLab<Config>({
  id: 'tensor-shapes',
  title: 'Tensor shapes',
  summary: 'Reshape, permute, slice and join a small tensor, and follow one value through.',
  config,
  Component: TensorShapes,
  presets: [
    { id: 'merge', label: 'Merge two axes', config: { op: 'reshape', reshapeTo: '6, 4' } },
    { id: 'swap', label: 'Swap two axes', config: { op: 'permute', order: [0, 2, 1] } },
    { id: 'split', label: 'Split into heads', config: { op: 'reshape', reshapeTo: '2, 3, 2, 2' } },
    { id: 'pick', label: 'Take one batch', config: { op: 'slice', sliceStart: 1 } },
    { id: 'join', label: 'Join batches', config: { op: 'concat' } },
    { id: 'invalid', label: 'Impossible reshape', config: { op: 'reshape', reshapeTo: '5, -1' } },
  ],
  equations: flatIndexEquations,
  code: [
    {
      language: 'steps',
      code: `
Find a value's flat position from its indices and the strides  #@index
Reshape: keep the flat list and change only the sizes  #@reshape
Permute: reorder the axes, which reorders the flat list  #@permute
Slice: keep the chosen positions along one axis  #@slice
Concatenate: place one tensor after another along one axis  #@concat`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

x = np.arange(24).reshape(2, 3, 4)  # batch, sequence, feature
position = np.ravel_multi_index((0, 1, 2), x.shape)  # 6  #@index

merged = x.reshape(6, 4)  #@reshape
swapped = x.transpose(0, 2, 1)  # shape (2, 4, 3)  #@permute
one_batch = x[1]  # shape (3, 4)  #@slice
first_two = x[:, 0:2]  # shape (2, 2, 4)  #@slice

b = 100 + np.arange(24).reshape(2, 3, 4)
joined = np.concatenate([x, b], axis=0)  # shape (4, 3, 4)  #@concat`,
    },
    {
      language: 'pytorch',
      code: `
import torch

x = torch.arange(24).reshape(2, 3, 4)

merged = x.reshape(6, 4)  #@reshape
swapped = x.permute(0, 2, 1)  #@permute
one_batch = x[1]  #@slice

b = 100 + torch.arange(24).reshape(2, 3, 4)
joined = torch.cat([x, b], dim=0)  #@concat`,
    },
  ],
  simplifications: [
    'Each value equals its flat position in the input, so you can read where it was stored.',
    'Libraries often avoid copying: a reshape or permute may only change how the same memory is read.',
    'Sizes are limited to 4 so that every value fits on screen.',
  ],
});
