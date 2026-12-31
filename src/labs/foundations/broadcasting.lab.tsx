import { useMemo, useState } from 'react';
import { ControlGroup, Segmented, SeedControl, Select, TextInput } from '@/components/controls';
import { usePublish, type NamedTensor } from '@/components/inspector/store';
import { Button } from '@/components/ui/Button';
import { Callout } from '@/components/ui/misc';
import { broadcastEquations } from '@/content/equations/tensors';
import {
  addTensors,
  at,
  broadcastShapes,
  broadcastTo,
  createRng,
  EngineError,
  formatShape,
  multiplyTensors,
  parseShape,
  randomShapePair,
  range,
  sizeOf,
  tensor,
  unravel,
  type AxisComparison,
  type Tensor,
} from '@/engine/core';
import { choice, defineConfig, seed, vec } from '@/lib/config';
import { fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { axisNote, TensorSlices } from './TensorSlices';

interface Config {
  mode: 'explore' | 'exercise';
  shapeA: number[];
  shapeB: number[];
  op: 'add' | 'multiply';
  seed: number;
}

const shape = (def: number[]) => vec(def, { min: 1, max: 4, minLength: 1, maxLength: 3 });
const config = defineConfig<Config>({
  mode: choice(['explore', 'exercise'], 'explore'),
  shapeA: shape([3, 1]),
  shapeB: shape([4]),
  op: choice(['add', 'multiply'], 'add'),
  seed: seed(7),
});

const QUESTIONS = 10;

const RULE: Record<AxisComparison['rule'], string> = {
  equal: 'Same size',
  'stretch-a': 'A is stretched',
  'stretch-b': 'B is stretched',
  clash: 'Clash',
};

/** The right-aligned comparison, one column per axis. */
function Alignment({ axes }: { axes: AxisComparison[] }) {
  const sizeText = (d: number | null) => (d === null ? 'none (1)' : String(d));
  return (
    <div className="max-w-full overflow-x-auto" tabIndex={0} role="group" aria-label="Alignment">
      <table className="font-mono text-sm tabular-nums">
        <caption className="sr-only">Shapes lined up from the right</caption>
        <thead>
          <tr className="text-muted">
            <th scope="col" className="w-14 text-left font-sans font-medium">
              Axis
            </th>
            {axes.map((c) => (
              <th key={c.axis} scope="col" className="w-20 pl-2 text-right font-medium @md:w-36">
                {fmt(c.axis, 0)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          <tr className="border-t border-line">
            <th scope="row" className="py-1 text-left font-sans font-medium text-input">
              A
            </th>
            {axes.map((c) => (
              <td key={c.axis} className="text-right">
                {sizeText(c.a)}
              </td>
            ))}
          </tr>
          <tr className="border-t border-line">
            <th scope="row" className="py-1 text-left font-sans font-medium text-param">
              B
            </th>
            {axes.map((c) => (
              <td key={c.axis} className="text-right">
                {sizeText(c.b)}
              </td>
            ))}
          </tr>
          <tr className="border-t border-line-strong">
            <th scope="row" className="py-1 text-left font-sans font-medium text-output">
              Result
            </th>
            {axes.map((c) => (
              <td key={c.axis} className="text-right">
                {c.result ?? '✕'}
              </td>
            ))}
          </tr>
          <tr className="font-sans">
            <th scope="row" className="py-1 text-left font-medium text-muted">
              Rule
            </th>
            {axes.map((c) => (
              <td
                key={c.axis}
                className={`pl-2 text-right align-top ${c.rule === 'clash' ? 'font-bold text-loss' : 'text-muted'}`}
              >
                {RULE[c.rule]}
              </td>
            ))}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

/** A has values 1, 2, 3 and B has 10, 20, 30, so every sum shows which two values made it. */
const operand = (s: number[], step: number) =>
  tensor(
    s,
    range(sizeOf(s)).map((i) => (i + 1) * step),
  );

const axisNames = (rank: number) => range(rank).map((k) => `axis ${k - rank}`);

function ShapePicker({
  name,
  value,
  onChange,
}: {
  name: 'A' | 'B';
  value: number[];
  onChange: (s: number[]) => void;
}) {
  const sizes = range(4).map((i) => ({ value: String(i + 1), label: String(i + 1) }));
  return (
    <ControlGroup title={`Shape of ${name}`}>
      <Select
        label={`Rank of ${name}`}
        value={String(value.length)}
        options={[1, 2, 3].map((r) => ({ value: String(r), label: String(r) }))}
        onChange={(v) => {
          const rank = Number(v);
          // Axes are added and removed on the left, which keeps the right-hand alignment.
          onChange(
            rank > value.length
              ? [...range(rank - value.length).map(() => 1), ...value]
              : value.slice(value.length - rank),
          );
        }}
      />
      <div className="grid grid-cols-3 gap-2">
        {value.map((d, k) => (
          <Select
            key={k}
            label={`${name} axis ${k - value.length}`}
            value={String(d)}
            options={sizes}
            onChange={(v) => onChange(value.map((old, i) => (i === k ? Number(v) : old)))}
          />
        ))}
      </div>
    </ControlGroup>
  );
}

function Broadcasting({ config: c, set }: LabProps<Config>) {
  const modeSwitch = (
    <Segmented<Config['mode']>
      label="Mode"
      value={c.mode}
      options={[
        { value: 'explore', label: 'Explore' },
        { value: 'exercise', label: 'Exercise' },
      ]}
      onChange={(mode) => set({ mode })}
    />
  );
  return c.mode === 'explore' ? (
    <Explore c={c} set={set} modeSwitch={modeSwitch} />
  ) : (
    <Exercise key={c.seed} c={c} set={set} modeSwitch={modeSwitch} />
  );
}

type ModeProps = LabProps<Config>['set'];
interface PartProps {
  c: Config;
  set: ModeProps;
  modeSwitch: React.ReactNode;
}

function Explore({ c, set, modeSwitch }: PartProps) {
  const [picked, setPicked] = useState(5);
  const r = useMemo(() => {
    const a = operand(c.shapeA, 1);
    const b = operand(c.shapeB, 10);
    const compared = broadcastShapes(c.shapeA, c.shapeB);
    if (!compared.ok) return { a, b, compared, combined: null };
    const combine = c.op === 'add' ? addTensors : multiplyTensors;
    return {
      a,
      b,
      compared,
      combined: {
        ...combine(a, b),
        stretchedA: broadcastTo(a, compared.shape).tensor,
        stretchedB: broadcastTo(b, compared.shape).tensor,
      },
    };
  }, [c.shapeA, c.shapeB, c.op]);
  const { a, b, compared, combined } = r;
  const selected = combined ? Math.min(picked, combined.tensor.data.length - 1) : 0;
  const fromA = combined ? at(combined.sourceA, selected) : null;
  const fromB = combined ? at(combined.sourceB, selected) : null;
  const sign = c.op === 'add' ? '+' : '×';

  usePublish(
    useMemo(() => {
      const named = (
        id: string,
        t: Tensor,
        role: NamedTensor['role'],
        operationId: string,
        note?: string,
      ): NamedTensor => ({
        id,
        name: id,
        shape: t.shape,
        axes: axisNames(t.shape.length),
        data: t.data,
        role,
        operationId,
        note,
      });
      return {
        symbols: {
          a: formatShape(a.shape),
          b: formatShape(b.shape),
          size: compared.ok ? formatShape(compared.shape) : 'error',
        },
        tensors: [
          named('A', a, 'input', 'align'),
          named('B', b, 'param', 'align'),
          ...(combined
            ? [
                named('A stretched', combined.stretchedA, 'input', 'stretch', 'A read repeatedly.'),
                named('B stretched', combined.stretchedB, 'param', 'stretch', 'B read repeatedly.'),
                named('Result', combined.tensor, 'output', 'combine'),
              ]
            : []),
        ],
      };
    }, [a, b, compared, combined]),
  );

  const stretched = (
    name: 'A' | 'B',
    original: Tensor,
    t: Tensor,
    sources: number[],
    role: 'input' | 'param',
  ) => {
    // The first output position that reads each stored value is the original; the rest are copies.
    const first = new Set(range(original.data.length).map((i) => sources.indexOf(i)));
    return (
      <div className="min-w-0 space-y-1">
        <h4 className="text-base font-semibold">
          {name} stretched to <span className="font-mono">{formatShape(t.shape)}</span>
        </h4>
        <TensorSlices
          label={`${name} stretched`}
          tensor={t}
          axes={axisNames(t.shape.length)}
          role={role}
          marked={(i) => i === selected}
          repeated={(i) => !first.has(i)}
        />
      </div>
    );
  };

  const original = (name: 'A' | 'B', t: Tensor, role: 'input' | 'param', source: number | null) => (
    <div className="min-w-0 space-y-1">
      <h4 className="text-base font-semibold">
        {name}, shape{' '}
        <span className={`font-mono ${role === 'input' ? 'text-input' : 'text-param'}`}>
          {formatShape(t.shape)}
        </span>
      </h4>
      <TensorSlices
        label={name}
        tensor={t}
        axes={axisNames(t.shape.length)}
        role={role}
        marked={(i) => i === source}
      />
    </div>
  );

  return (
    <LabLayout
      controls={
        <>
          {modeSwitch}
          <ShapePicker name="A" value={c.shapeA} onChange={(shapeA) => set({ shapeA })} />
          <ShapePicker name="B" value={c.shapeB} onChange={(shapeB) => set({ shapeB })} />
          <Segmented<Config['op']>
            label="Operation"
            value={c.op}
            options={[
              { value: 'add', label: 'Add' },
              { value: 'multiply', label: 'Multiply' },
            ]}
            onChange={(op) => set({ op })}
          />
        </>
      }
    >
      <Alignment axes={compared.axes} />
      <div className="flex flex-wrap items-start gap-x-8 gap-y-4">
        {original('A', a, 'input', fromA)}
        {original('B', b, 'param', fromB)}
      </div>
      {!compared.ok && (
        <Callout tone="error" title="These shapes cannot be combined">
          {compared.reason}
        </Callout>
      )}
      {combined && compared.ok && (
        <>
          <p className="text-sm text-muted">
            {axisNote(axisNames(compared.shape.length))} Dashed cells are copies that are read
            again, not stored.
          </p>
          <div className="flex flex-wrap items-start gap-x-8 gap-y-4 border-t border-line pt-4">
            {stretched('A', a, combined.stretchedA, combined.sourceA, 'input')}
            {stretched('B', b, combined.stretchedB, combined.sourceB, 'param')}
          </div>
          <div className="space-y-1">
            <h4 className="text-base font-semibold">
              Result, shape{' '}
              <span className="font-mono text-output">{formatShape(compared.shape)}</span>
            </h4>
            <TensorSlices
              label="Result"
              tensor={combined.tensor}
              axes={axisNames(compared.shape.length)}
              role="output"
              selected={selected}
              onSelect={setPicked}
            />
          </div>
          <p className="font-mono text-sm" aria-live="polite">
            result{formatShape(unravel(combined.tensor.shape, selected))} = A
            {formatShape(unravel(a.shape, fromA ?? 0))} {sign} B
            {formatShape(unravel(b.shape, fromB ?? 0))} = {at(a.data, fromA ?? 0)} {sign}{' '}
            {at(b.data, fromB ?? 0)} = {at(combined.tensor.data, selected)}
          </p>
        </>
      )}
    </LabLayout>
  );
}

function Exercise({ c, set, modeSwitch }: PartProps) {
  const questions = useMemo(() => {
    const rng = createRng(c.seed);
    return range(QUESTIONS).map(() => randomShapePair(rng));
  }, [c.seed]);
  const [number, setNumber] = useState(0);
  const [draft, setDraft] = useState('');
  const [answer, setAnswer] = useState<number[] | 'incompatible' | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [score, setScore] = useState({ right: 0, asked: 0 });
  const { a, b } = at(questions, number);
  const truth = useMemo(() => broadcastShapes(a, b), [a, b]);
  const isRight = (guess: number[] | 'incompatible') =>
    guess === 'incompatible'
      ? !truth.ok
      : truth.ok && formatShape(guess) === formatShape(truth.shape);
  usePublish(useMemo(() => ({}), []));

  const submit = (guess: number[] | 'incompatible') => {
    setAnswer(guess);
    setProblem(null);
    setScore((s) => ({ right: s.right + (isRight(guess) ? 1 : 0), asked: s.asked + 1 }));
  };
  const check = () => {
    try {
      submit(parseShape(draft));
    } catch (error) {
      if (!(error instanceof EngineError)) throw error;
      setProblem(error.message);
    }
  };
  const next = () => {
    setNumber((n) => (n + 1) % QUESTIONS);
    setAnswer(null);
    setDraft('');
    setProblem(null);
  };

  return (
    <LabLayout
      controls={
        <>
          {modeSwitch}
          <SeedControl value={c.seed} onChange={(v) => set({ seed: v })} />
          <p className="text-sm">
            Score: {score.right} of {score.asked}
          </p>
        </>
      }
    >
      <p className="text-sm text-muted">
        Question {number + 1} of {QUESTIONS}
      </p>
      <p className="text-lg">
        What shape do you get from combining{' '}
        <span className="font-mono text-input">{formatShape(a)}</span> with{' '}
        <span className="font-mono text-param">{formatShape(b)}</span>?
      </p>
      {answer === null ? (
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault();
            check();
          }}
        >
          <div className="max-w-60">
            <TextInput
              label="Result shape"
              value={draft}
              maxLength={40}
              onChange={setDraft}
              hint="Sizes separated by commas."
            />
          </div>
          {problem && (
            <p role="alert" className="text-sm text-loss">
              {problem}
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <Button type="submit" variant="primary">
              Check shape
            </Button>
            <Button onClick={() => submit('incompatible')}>Incompatible</Button>
          </div>
        </form>
      ) : (
        <div className="space-y-4" aria-live="polite">
          <Callout title={isRight(answer) ? 'Correct' : 'Not quite'}>
            {truth.ok ? `The result has shape ${formatShape(truth.shape)}.` : truth.reason}
          </Callout>
          <Alignment axes={truth.axes} />
          <Button variant="primary" onClick={next}>
            {number + 1 === QUESTIONS ? 'Start again' : 'Next question'}
          </Button>
        </div>
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'broadcasting',
  title: 'Broadcasting',
  summary: 'Line up two shapes from the right and see which values are reused.',
  config,
  Component: Broadcasting,
  presets: [
    { id: 'outer', label: 'Column plus row', config: { shapeA: [3, 1], shapeB: [4] } },
    { id: 'bias', label: 'Add a bias to each row', config: { shapeA: [3, 4], shapeB: [4] } },
    {
      id: 'per-batch',
      label: 'One value per batch',
      config: { shapeA: [2, 3, 4], shapeB: [2, 1, 1], op: 'multiply' },
    },
    { id: 'clash', label: 'Incompatible', config: { shapeA: [3, 4], shapeB: [3] } },
    { id: 'exercise', label: 'Practise', config: { mode: 'exercise' } },
  ],
  equations: broadcastEquations,
  code: [
    {
      language: 'steps',
      code: `
Line the two shapes up from the right, treating a missing axis as 1  #@align
At each position the sizes must match, or one of them must be 1  #@align
Read each size-1 axis repeatedly until the shapes match  #@stretch
Add or multiply matching elements  #@combine`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

a = np.arange(1, 4).reshape(3, 1)  # shape (3, 1)
b = np.arange(1, 5) * 10  # shape (4,)

shape = np.broadcast_shapes(a.shape, b.shape)  # (3, 4)  #@align
a_full = np.broadcast_to(a, shape)  # a view, no copy  #@stretch
b_full = np.broadcast_to(b, shape)  #@stretch
result = a + b  # same as a_full + b_full  #@combine`,
    },
    {
      language: 'pytorch',
      code: `
import torch

a = torch.arange(1, 4).reshape(3, 1)
b = torch.arange(1, 5) * 10

shape = torch.broadcast_shapes(a.shape, b.shape)  #@align
a_full = a.expand(shape)  # a view, no copy  #@stretch
b_full = b.expand(shape)  #@stretch
result = a + b  #@combine`,
    },
  ],
  simplifications: [
    'Sizes are limited to 4 and rank to 3 so that every value fits on screen.',
    'Libraries do not build the stretched arrays in memory. They reread the same values.',
  ],
});
