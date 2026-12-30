import { useMemo } from 'react';
import { ParameterSlider, PlaybackControls, Select } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { ChartData, DragHandle, Line, Plot } from '@/components/plot/Plot';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { discreteSsmEquations } from '@/content/equations/ssm';
import {
  discreteStability,
  discretize,
  EXAMPLES,
  INPUT_PATTERNS,
  memoryAt,
  runSsm,
  SEQUENCE_LENGTH,
  type ExampleId,
} from '@/engine/ssm';
import { choice, defineConfig, num, vec } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { Guide, Marker, MarkerKey, Stem, symmetric, type Shape } from './linear/marks';

const LIMIT = 2;
const SYSTEM_IDS = Object.keys(EXAMPLES) as ExampleId[];
interface Config {
  system: ExampleId;
  x: number[];
  dt: number;
  d: number;
}
const config = defineConfig<Config>({
  system: choice(SYSTEM_IDS, 'two-speeds'),
  x: vec(INPUT_PATTERNS.impulse.values, { min: -LIMIT, max: LIMIT }),
  dt: num(0.5, { min: 0.05, max: 1 }),
  d: num(0, { min: 0, max: 1 }),
});

/** One marker shape and line style per state component. */
const STYLES: { shape: Shape; line: 'solid' | 'dashed' | 'dotted'; hollow: boolean }[] = [
  { shape: 'circle', line: 'solid', hollow: false },
  { shape: 'square', line: 'dashed', hollow: false },
  { shape: 'triangle', line: 'dotted', hollow: false },
  { shape: 'circle', line: 'dashed', hollow: true },
];

const TICKS: [number, number] = [0.4, SEQUENCE_LENGTH + 0.6];

function StateEvolution({ config: { system, x, dt, d }, set }: LabProps<Config>) {
  const example = EXAMPLES[system];
  const r = useMemo(() => {
    const discrete = discretize({ ...example.system, D: d }, dt, 'zoh');
    return {
      discrete,
      trace: runSsm(discrete, x),
      stability: discreteStability(discrete.Abar),
    };
  }, [example, x, dt, d]);
  const playback = usePlayback(r.trace.steps.length, { stepMs: 1200 });
  const t = playback.index;
  const step = r.trace.steps[t];
  const memory = useMemo(() => memoryAt(r.discrete, x, t), [r, x, t]);
  const [activeOp] = useActiveOp();
  const n = r.discrete.Bbar.length;
  const names = Array.from({ length: n }, (_, i) => `h${i + 1}`);

  usePublish(
    useMemo(() => {
      const symbols: Record<string, string> = step
        ? {
            h: step.after.map((v) => fmt(v, 3)).join(', '),
            prev: step.before.map((v) => fmt(v, 3)).join(', '),
            x: fmt(step.x, 2),
            y: fmt(step.y, 3),
            Abar: `${n}×${n}`,
            Bbar: r.discrete.Bbar.map((v) => fmt(v, 3)).join(', '),
            C: r.discrete.C.map((v) => fmt(v, 2)).join(', '),
            D: fmt(r.discrete.D, 2),
            K: memory.map((m) => fmt(m.k, 3)).join(', '),
          }
        : {};
      return {
        symbols,
        tensors: [
          {
            id: 'Abar',
            name: 'Abar',
            shape: [n, n],
            axes: ['to', 'from'],
            data: r.discrete.Abar.flat(),
            role: 'param' as const,
            operationId: 'carry',
            note: 'exp(ΔA), the zero-order hold.',
          },
          {
            id: 'Bbar',
            name: 'Bbar',
            shape: [n],
            axes: ['state'],
            data: r.discrete.Bbar,
            role: 'param' as const,
            operationId: 'write',
          },
          {
            id: 'h',
            name: 'h',
            shape: [r.trace.steps.length, n],
            axes: ['step', 'state'],
            data: r.trace.steps.flatMap((s) => s.after),
            role: 'hidden' as const,
            operationId: 'add',
            note: 'The state after every step.',
          },
          {
            id: 'y',
            name: 'y',
            shape: [r.trace.steps.length],
            axes: ['step'],
            data: r.trace.y,
            role: 'output' as const,
            operationId: 'read',
          },
        ],
      };
    }, [r, step, memory, n]),
  );

  if (!step) return null;
  const column = { carry: 1, write: 2, add: 3, read: 4 }[activeOp ?? ''];
  const table = step.after.map((after, i) => [
    step.before[i] ?? 0,
    step.carried[i] ?? 0,
    step.written[i] ?? 0,
    after,
    step.read[i] ?? 0,
  ]);
  const growing = r.stability.radius > 1 + 1e-9;
  const stateDomain = symmetric(r.trace.steps.flatMap((s) => s.after));
  const panel = (on: boolean) => cx('rounded-md', on && 'bg-raised p-2');

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="System"
            value={system}
            options={SYSTEM_IDS.map((id) => ({ value: id, label: EXAMPLES[id].label }))}
            onChange={(v) => set({ system: v })}
          />
          <p className="text-sm text-muted">{example.note}</p>
          <ParameterSlider
            label="Step size Δ"
            value={dt}
            min={0.05}
            max={1}
            step={0.05}
            onChange={(v) => set({ dt: Number(v.toFixed(2)) })}
            hint="Longer steps let more time pass between two inputs."
          />
          <ParameterSlider
            label="Direct term D"
            value={d}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) => set({ d: Number(v.toFixed(2)) })}
          />
          <div className={panel(activeOp === 'carry' || activeOp === 'discretize')}>
            <p className="mb-1 text-sm font-semibold text-param">Ā, what one step keeps</p>
            <MatrixGrid
              label="Discrete transition matrix"
              data={r.discrete.Abar}
              role="param"
              rowLabels={names}
              colLabels={names}
            />
          </div>
          <div className={panel(activeOp === 'write' || activeOp === 'discretize')}>
            <p className="mb-1 text-sm font-semibold text-param">B̄, what one step writes</p>
            <MatrixGrid
              label="Discrete input map"
              data={r.discrete.Bbar.map((v) => [v])}
              role="param"
              rowLabels={names}
              colLabels={['B̄']}
            />
          </div>
        </>
      }
      footer={
        <>
          <div>
            <p className="mb-1 text-sm font-semibold">State over the sequence</p>
            <Plot
              title="Every state component after each step"
              x={TICKS}
              y={stateDomain}
              height={230}
              xLabel="step t"
              origin
            >
              <Guide at={t + 1} />
              {names.map((name, i) => {
                const style = STYLES[i]!;
                const points = r.trace.steps.map(
                  (s) => [s.index + 1, s.after[i] ?? 0] as [number, number],
                );
                return (
                  <g key={name}>
                    <Line points={points} role="hidden" style={style.line} />
                    {points.map((p) => (
                      <Marker
                        key={p[0]}
                        at={p}
                        shape={style.shape}
                        hollow={style.hollow}
                        color="var(--hidden)"
                      />
                    ))}
                  </g>
                );
              })}
            </Plot>
            <MarkerKey
              items={names.map((name, i) => ({
                label: name,
                color: 'var(--hidden)',
                shape: STYLES[i]!.shape,
                hollow: STYLES[i]!.hollow,
              }))}
            />
            <ChartData
              caption="State after each step"
              columns={['step', 'x', ...names, 'y']}
              rows={r.trace.steps.map((s) => [s.index + 1, s.x, ...s.after, s.y])}
            />
          </div>
          <div className={panel(activeOp === 'memory')}>
            <p className="text-sm font-semibold">
              How much each input still adds to the output at step {t + 1}
            </p>
            <p className="max-w-[68ch] text-sm text-muted">
              Input j contributes K × x_j, where K = C Ā^(t−j) B̄. Together with D × x at this step,
              the bars add up to y.
            </p>
            <Plot
              title={`Contribution of each past input to the output at step ${t + 1}`}
              x={TICKS}
              y={symmetric(
                memory.map((m) => m.output),
                0.5,
              )}
              height={190}
              xLabel="input position j"
              origin
            >
              {memory.map((m) => (
                <Stem key={m.j} at={[m.j + 1, m.output]} color="var(--hidden)" width={10} />
              ))}
              <Guide at={t + 1} />
            </Plot>
            <ChartData
              caption={`What remains of each input at step ${t + 1}`}
              columns={['input j', 'age', 'x_j', 'K', 'adds to y']}
              rows={memory.map((m) => [m.j + 1, m.age, m.x, m.k, m.output])}
            />
          </div>
        </>
      }
    >
      <div>
        <p className="text-sm font-semibold text-input">Input x</p>
        <Plot
          title="Input sequence; each point can be dragged up and down"
          x={TICKS}
          y={[-LIMIT - 0.3, LIMIT + 0.3]}
          height={200}
          origin
        >
          <Guide at={t + 1} />
          {x.map((v, i) => (
            <Stem key={i} at={[i + 1, v]} color="var(--input)" />
          ))}
          {x.map((v, i) => (
            <DragHandle
              key={i}
              at={[i + 1, v]}
              axis="y"
              role="input"
              label={`Input at step ${i + 1}`}
              bounds={[0, SEQUENCE_LENGTH, -LIMIT, LIMIT]}
              onMove={(p) => set({ x: x.map((old, j) => (j === i ? p[1] : old)) })}
            />
          ))}
        </Plot>
        <p className="text-sm text-muted">
          Drag a point, or focus it and use the up and down keys.
        </p>
      </div>
      <PlaybackControls
        playback={playback}
        describe={() =>
          `Step ${t + 1}: the input is ${fmt(step.x, 2)} and the output is ${fmt(step.y, 3)}.`
        }
      />
      <div>
        <p className="mb-1 text-sm font-semibold">Update at step {t + 1}</p>
        <MatrixGrid
          label={`State update at step ${t + 1}`}
          data={table}
          role="hidden"
          digits={3}
          rowLabels={names}
          colLabels={['before', 'Ā carries', 'B̄ x adds', 'after', 'C × after']}
          highlight={column === undefined ? undefined : (_, j) => j === column}
        />
        <p className="mt-1 text-sm text-muted">after = carried + added</p>
        <p
          className={cx('mt-2 font-mono text-sm break-words', panel(activeOp === 'read'))}
          data-testid="output-line"
        >
          y = {step.read.map((v) => fmt(v, 3)).join(' + ')} + D x ({fmt(step.direct, 3)}) ={' '}
          <strong className="text-output">{fmt(step.y, 3)}</strong>
        </p>
      </div>
      <div>
        <p className="text-sm font-semibold text-output">Output y</p>
        <Plot
          title="Output sequence"
          x={TICKS}
          y={symmetric(r.trace.y)}
          height={170}
          xLabel="step t"
          origin
        >
          <Guide at={t + 1} />
          {r.trace.steps.map((s) => (
            <Stem
              key={s.index}
              at={[s.index + 1, s.y]}
              color="var(--output)"
              width={8}
              opacity={s.index > t ? 0.3 : 1}
            />
          ))}
        </Plot>
      </div>
      <Readouts>
        <Readout label="Output now" value={fmt(step.y, 3)} role="output" />
        <Readout label="Largest |eigenvalue| of Ā" value={fmt(r.stability.radius, 3)} />
        <Readout label="Stability" value={r.stability.status} />
      </Readouts>
      {growing && (
        <Callout tone="warning" title="This system is unstable">
          <p>
            One eigenvalue of Ā has magnitude {fmt(r.stability.radius, 3)}. Each step multiplies
            part of the state by that factor, so it grows even while the input is 0. Over longer
            sequences the values would leave the range a computer can represent.
          </p>
        </Callout>
      )}
      {r.trace.divergedAt !== null && (
        <Callout tone="error" title="The values diverged">
          <p>Step {r.trace.divergedAt + 1} passed one million, so the run stops before it.</p>
        </Callout>
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'state-evolution',
  title: 'State evolution',
  summary: 'Feed a short sequence into a small state-space model and follow every state component.',
  config,
  Component: StateEvolution,
  presets: [
    { id: 'impulse', label: 'Impulse', config: { x: INPUT_PATTERNS.impulse.values } },
    { id: 'step', label: 'Step', config: { x: INPUT_PATTERNS.step.values } },
    { id: 'two-pulses', label: 'Two pulses', config: { x: INPUT_PATTERNS['two-pulses'].values } },
    {
      id: 'oscillation',
      label: 'Oscillation',
      config: { x: INPUT_PATTERNS.oscillation.values },
    },
    { id: 'unstable', label: 'Unstable system', config: { system: 'unstable', dt: 1 } },
  ],
  equations: discreteSsmEquations,
  code: [
    {
      language: 'steps',
      code: `
Turn the continuous A and B into one-step matrices  #@discretize
Start with a state of zeros
For each input in order:
  Transform the old state with A bar  #@carry
  Scale B bar by the input  #@write
  Add the two to get the new state  #@add
  Read the output with C and D  #@read
The effect of an input l steps later is C (A bar)^l B bar  #@memory`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

# Two decay speeds, zero-order hold. A is diagonal, so exp is elementwise.
a = np.array([-0.2, -2.0])
B = np.array([1.0, 1.0])
C = np.array([1.0, 1.0])
D, dt = 0.0, 0.5
Abar = np.diag(np.exp(dt * a))  #@discretize
Bbar = (np.exp(dt * a) - 1) / a * B  #@discretize

x = np.array([1.0] + [0.0] * 11)
h = np.zeros(2)
y = []
for x_t in x:
    carried = Abar @ h  #@carry
    written = Bbar * x_t  #@write
    h = carried + written  #@add
    y.append(C @ h + D * x_t)  #@read

# The same outputs as a causal convolution with the kernel.
K = np.array([C @ np.linalg.matrix_power(Abar, l) @ Bbar for l in range(len(x))])  #@memory
conv = [K[: t + 1][::-1] @ x[: t + 1] + D * x[t] for t in range(len(x))]  #@memory
assert np.allclose(y, conv)`,
    },
  ],
  simplifications: [
    'One input number and one output number per step, with a state of 2 to 4 components.',
    'A, B and C are chosen by hand and are the same at every step. Nothing here is trained.',
    'The discretization rule is the zero-order hold.',
    'Selective models such as Mamba change Δ, B and C with the input.',
  ],
});
