import { useMemo, useState } from 'react';
import {
  ControlGroup,
  NumberInput,
  ParameterSlider,
  PlaybackControls,
  SeedControl,
  Segmented,
  Toggle,
} from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { ScrollX } from '@/components/ui/ScrollX';
import { selectiveParameterEquations, selectiveScanEquations } from '@/content/equations/mamba';
import { memoryAt, scanDemo } from '@/engine/mamba';
import type { Matrix } from '@/engine/linear-algebra';
import { bool, choice, custom, defineConfig, num, seed, vec } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { NumberTable, SignedBar, type Row } from './mamba/parts';
import { ParallelView } from './mamba/parallel-view';

interface Config {
  words: string[];
  values: number[];
  /** Positions of the tokens to remember, only used to mark them. */
  marked: number[];
  width: '1' | '2';
  stateSize: '2' | '3' | '4';
  deltaWeight: number;
  deltaBias: number;
  inputBC: boolean;
  override: boolean;
  overrideDelta: number[];
  bRule: 'euler' | 'zoh';
  seed: number;
}

const WORDS = ['um', 'PIN', 'uh', 'well', 'so', 'ok'];
const VALUES = [0.1, 2, -0.2, 0.1, -0.1, 0.2];

const list = <T,>(def: T[], ok: (v: unknown) => boolean, max = 8) =>
  custom<T[]>(def, (v) => (Array.isArray(v) && v.length <= max && v.every(ok) ? v : undefined));

const config = defineConfig<Config>({
  words: list(WORDS, (v) => typeof v === 'string' && v.length <= 12),
  values: vec(VALUES, { min: -3, max: 3, minLength: 4, maxLength: 8 }),
  marked: list([1], (v) => Number.isInteger(v)),
  width: choice(['1', '2'], '1'),
  stateSize: choice(['2', '3', '4'], '2'),
  deltaWeight: num(3, { min: -6, max: 6 }),
  deltaBias: num(-3, { min: -6, max: 4 }),
  inputBC: bool(true),
  override: bool(false),
  overrideDelta: list<number>([], (v) => typeof v === 'number' && v >= 0 && v <= 8),
  bRule: choice(['euler', 'zoh'], 'euler'),
  seed: seed(1),
});

const n3 = (x: number) => fmt(x, 3);
const n2 = (x: number) => fmt(x, 2);
/** Negative numbers in brackets, so a product reads unambiguously. */
const term = (x: number) => (x < 0 ? `(${n3(x)})` : n3(x));
const get = (m: Matrix, i: number, j: number) => m[i]?.[j] ?? 0;

function SelectiveScanLab({ config: c, set }: LabProps<Config>) {
  const width = Number(c.width);
  const N = Number(c.stateSize);
  const [channelRaw, setChannel] = useState(0);
  const channel = Math.min(channelRaw, width - 1);
  const [componentRaw, setComponent] = useState(0);
  const component = Math.min(componentRaw, N - 1);
  const [showAll, setShowAll] = useState(false);
  const L = c.values.length;
  const word = (t: number) => c.words[t] ?? `token ${t + 1}`;

  const demo = useMemo(() => {
    const base = {
      values: c.values,
      width,
      stateSize: N,
      deltaWeight: c.deltaWeight,
      deltaBias: c.deltaBias,
      inputBC: c.inputBC,
      bRule: c.bRule,
      seed: c.seed,
    };
    const projected = scanDemo(base);
    if (!c.override) return projected;
    const deltaOverride = c.values.map((_, t) => c.overrideDelta[t] ?? get(projected.delta, t, 0));
    return scanDemo({ ...base, deltaOverride });
  }, [c, width, N]);

  const playback = usePlayback(L, { stepMs: 1600 });
  const t = playback.index;
  const step = demo.trace.steps[t]!;
  const [activeOp] = useActiveOp();
  const memory = useMemo(() => memoryAt(demo.trace, channel, t), [demo, channel, t]);

  usePublish(
    useMemo(() => {
      const tensor = (
        id: string,
        name: string,
        data: Matrix,
        role: NamedTensor['role'],
        axes: [string, string],
        operationId?: string,
      ): NamedTensor => ({
        id,
        name,
        shape: [data.length, data[0]?.length ?? 0],
        axes,
        data: data.flat(),
        role,
        operationId,
      });
      return {
        symbols: {
          delta: step.delta.map(n3).join(', '),
          low: n3(demo.projected.feature[t] ?? 0),
          B: step.B.map(n2).join(', '),
          C: step.C.map(n2).join(', '),
          u: step.u.map(n2).join(', '),
          D: demo.D.map(n2).join(', '),
          h: (step.after[channel] ?? []).map(n3).join(', '),
          Abar: (step.Abar[channel] ?? []).map(n3).join(', '),
          Bbar: (step.Bbar[channel] ?? []).map(n3).join(', '),
        },
        tensors: [
          tensor('u', 'u', demo.u, 'input', ['token', 'channel']),
          tensor('delta', 'Δ', demo.delta, 'hidden', ['token', 'channel'], 'params'),
          tensor('A', 'A', demo.A, 'param', ['channel', 'state']),
          tensor('B', 'B', demo.projected.B, 'param', ['token', 'state'], 'params'),
          tensor('C', 'C', demo.projected.C, 'param', ['token', 'state'], 'read'),
          tensor('Abar', 'Ā at this step', step.Abar, 'hidden', ['channel', 'state'], 'keep'),
          tensor('h', 'h after this step', step.after, 'hidden', ['channel', 'state'], 'update'),
          tensor('y', 'y', demo.trace.y, 'output', ['token', 'channel'], 'skip'),
        ],
      };
    }, [demo, step, t, channel]),
  );

  const components = Array.from({ length: N }, (_, k) => k);
  const scale = Math.max(
    1e-9,
    ...demo.trace.steps.flatMap((s) =>
      [s.before, s.written, s.after].flatMap((m) => (m[channel] ?? []).map(Math.abs)),
    ),
  );

  const setValue = (i: number, v: number) =>
    set({ values: c.values.map((x, k) => (k === i ? v : x)) });

  const timeline: Row[] = [
    {
      id: 'u',
      label: width === 2 ? 'u, channel 1' : 'u (input)',
      cells: c.values.map((v, i) => (
        <NumberInput
          key={i}
          label={`Input of token ${i + 1}, ${word(i)}`}
          hideLabel
          value={v}
          min={-3}
          max={3}
          onChange={(x) => setValue(i, x)}
          className="ml-auto w-16"
        />
      )),
    },
    ...(width === 2
      ? [
          {
            id: 'u2',
            label: 'u, channel 2',
            cells: demo.u.map((r) => n2(r[1] ?? 0)),
          },
        ]
      : []),
    {
      id: 'delta',
      label: c.override ? 'Δ (typed by hand)' : 'Δ (step size)',
      cells: demo.delta.map((r) => n3(r[channel] ?? 0)),
      ops: ['params'],
      tone: 'text-hidden',
    },
    {
      id: 'Abar',
      label: `Ā of h${component + 1}`,
      cells: demo.trace.steps.map((s) => n3(get(s.Abar, channel, component))),
      ops: ['keep'],
    },
    ...components.map((k) => ({
      id: `B${k}`,
      label: `B${k + 1}`,
      cells: demo.projected.B.map((r) => n2(r[k] ?? 0)),
      ops: ['params'],
      tone: 'text-param',
    })),
    ...components.map((k) => ({
      id: `C${k}`,
      label: `C${k + 1}`,
      cells: demo.projected.C.map((r) => n2(r[k] ?? 0)),
      ops: ['params', 'read'],
      tone: 'text-param',
    })),
    {
      id: 'y',
      label: 'y (output)',
      cells: demo.trace.y.map((r) => n3(r[channel] ?? 0)),
      ops: ['skip'],
      tone: 'text-output',
    },
  ];

  const arithmetic: Row[] = [
    {
      id: 'A',
      label: 'A, fixed',
      cells: components.map((k) => n2(get(demo.A, channel, k))),
      tone: 'text-param',
    },
    {
      id: 'Abar',
      label: 'Ā = exp(ΔA)',
      cells: components.map((k) => n3(get(step.Abar, channel, k))),
      ops: ['keep'],
    },
    {
      id: 'Bbar',
      label: c.bRule === 'euler' ? 'B̄ = ΔB' : 'B̄ = (Ā − 1)B / A',
      cells: components.map((k) => n3(get(step.Bbar, channel, k))),
      ops: ['write', 'discretize'],
    },
    {
      id: 'C',
      label: 'C',
      cells: components.map((k) => n3(step.C[k] ?? 0)),
      ops: ['read'],
      tone: 'text-param',
    },
    {
      id: 'Ch',
      label: 'C × h after',
      cells: components.map((k) => n3(get(step.read, channel, k))),
      ops: ['read'],
    },
  ];

  const params = demo.projections;
  const fixedY = demo.fixed.channels[channel]?.y ?? [];
  const gap = Math.max(
    ...demo.trace.y.map((r, i) => Math.abs((r[channel] ?? 0) - (fixedY[i] ?? 0))),
  );
  const tokenLabels = c.values.map((_, i) => `${i + 1} ${word(i)}`);

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Step size Δ from the input">
            <ParameterSlider
              label="Weight on u"
              value={c.deltaWeight}
              min={-6}
              max={6}
              step={0.1}
              digits={1}
              disabled={c.override}
              onChange={(deltaWeight) => set({ deltaWeight })}
            />
            <ParameterSlider
              label="Bias"
              value={c.deltaBias}
              min={-6}
              max={4}
              step={0.1}
              digits={1}
              disabled={c.override}
              onChange={(deltaBias) => set({ deltaBias })}
            />
          </ControlGroup>
          <ControlGroup title="Layer">
            <Toggle
              label="B and C depend on the input"
              checked={c.inputBC}
              onChange={(inputBC) => set({ inputBC })}
            />
            <Segmented
              label="State size N"
              value={c.stateSize}
              options={['2', '3', '4'].map((v) => ({ value: v as Config['stateSize'], label: v }))}
              onChange={(stateSize) => set({ stateSize })}
            />
            <Segmented
              label="Inner channels"
              value={c.width}
              options={[
                { value: '1', label: '1' },
                { value: '2', label: '2' },
              ]}
              onChange={(w) => set({ width: w })}
            />
            {width === 2 && (
              <Segmented
                label="Channel shown"
                value={String(channel)}
                options={[
                  { value: '0', label: '1' },
                  { value: '1', label: '2' },
                ]}
                onChange={(v) => setChannel(Number(v))}
              />
            )}
            <Segmented
              label="Discretization of B"
              value={c.bRule}
              options={[
                { value: 'euler', label: 'ΔB (official)' },
                { value: 'zoh', label: 'Exact hold' },
              ]}
              onChange={(bRule) => set({ bRule })}
            />
            <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
          </ControlGroup>
          <ControlGroup title="Explore">
            <Toggle
              label="Override Δ by hand"
              hint="Replaces the projection. A trained layer cannot do this."
              checked={c.override}
              onChange={(override) =>
                set({
                  override,
                  overrideDelta: override
                    ? demo.projected.delta.map((r) =>
                        Math.min(8, Math.round((r[0] ?? 0) * 100) / 100),
                      )
                    : [],
                })
              }
            />
            {c.override &&
              c.values.map((_, i) => (
                <ParameterSlider
                  key={i}
                  label={`Δ of token ${i + 1}, ${word(i)}`}
                  value={get(demo.delta, i, 0)}
                  min={0}
                  max={8}
                  step={0.01}
                  onChange={(v) =>
                    set({
                      overrideDelta: c.values.map((_, k) => (k === i ? v : get(demo.delta, k, 0))),
                    })
                  }
                />
              ))}
          </ControlGroup>
        </>
      }
      footer={
        <>
          <section aria-label="Memory" className="space-y-2">
            <h3 className="text-base font-semibold">What the state still remembers</h3>
            <p className="max-w-[68ch] text-sm">
              After step {t + 1}. On the left, the fraction of each earlier write that survives: the
              product of every Ā since that token. On the right, what that leaves in the state now.
              Each column on the right adds up to the hidden state.
            </p>
            <div className="flex flex-wrap items-start gap-x-8 gap-y-4">
              <div className="max-w-full min-w-0">
                <p className="mb-1 text-sm font-semibold">Fraction surviving</p>
                <MatrixGrid
                  label="Fraction of each input surviving in the state"
                  data={memory.survival}
                  domain={1}
                  digits={3}
                  rowLabels={tokenLabels.slice(0, t + 1)}
                  colLabels={components.map((k) => `h${k + 1}`)}
                />
              </div>
              <div className="max-w-full min-w-0">
                <p className="mb-1 text-sm font-semibold">Amount in the state</p>
                <MatrixGrid
                  label="Amount each input contributes to the state"
                  data={memory.amount}
                  role="input"
                  digits={3}
                  rowLabels={tokenLabels.slice(0, t + 1)}
                  colLabels={components.map((k) => `h${k + 1}`)}
                />
              </div>
            </div>
          </section>

          <section aria-label="Every step" className="space-y-2">
            <Toggle label="Show all steps" checked={showAll} onChange={setShowAll} />
            {showAll && (
              <NumberTable
                label="All steps"
                head={[
                  'Step',
                  'Token',
                  'u',
                  'Δ',
                  ...components.map((k) => `h${k + 1} before`),
                  ...components.map((k) => `h${k + 1} after`),
                  'y',
                ]}
                rows={demo.trace.steps.map((s, i) => ({
                  id: String(i),
                  label: i + 1,
                  cells: [
                    word(i),
                    n2(s.u[channel] ?? 0),
                    n3(s.delta[channel] ?? 0),
                    ...components.map((k) => n3(get(s.before, channel, k))),
                    ...components.map((k) => n3(get(s.after, channel, k))),
                    n3(s.y[channel] ?? 0),
                  ],
                }))}
              />
            )}
          </section>

          <section aria-label="Time-invariant comparison" className="space-y-2">
            <h3 className="text-base font-semibold">Against a time-invariant layer</h3>
            <p className="max-w-[68ch] text-sm" aria-live="polite">
              The second row keeps only the biases: Δ = {n3(demo.fixed.delta)}, B = 1 and C = 1 at
              every step. Because nothing changes over time, it can be computed without a state, as
              a convolution of the inputs with one kernel.{' '}
              {demo.timeInvariant
                ? `Here Δ, B and C do not depend on the input, so the layer is not selective: the two rows agree to within ${gap < 1e-12 ? '10⁻¹²' : n3(gap)}.`
                : `Here Δ, B or C changes from token to token, so no single kernel reproduces the scan. The rows differ by up to ${n3(gap)}.`}
            </p>
            <NumberTable
              label="Selective scan against time-invariant convolution"
              head={['Output y', ...tokenLabels]}
              column={t}
              rows={[
                {
                  id: 'scan',
                  label: 'This layer (recurrence)',
                  cells: demo.trace.y.map((r) => n3(r[channel] ?? 0)),
                  tone: 'text-output',
                },
                { id: 'lti', label: 'Time-invariant (convolution)', cells: fixedY.map(n3) },
              ]}
            />
          </section>

          <ParallelView
            trace={demo.trace}
            channel={channel}
            component={component}
            onComponent={setComponent}
          />
        </>
      }
    >
      <PlaybackControls
        playback={playback}
        describe={() =>
          `Token ${t + 1}, "${word(t)}"${c.marked.includes(t) ? ', marked to remember' : ''}: Δ = ${n3(step.delta[channel] ?? 0)}.`
        }
      />

      <ScrollX label="Inputs and parameters over time" className="relative">
        <table className="border-collapse text-sm tabular-nums">
          <caption className="sr-only">
            Input and input-dependent parameters at every position
          </caption>
          <thead>
            <tr>
              <th scope="col" className="pr-2 text-left font-medium text-muted">
                Token
              </th>
              {c.values.map((_, i) => (
                <th key={i} scope="col" className={cx('px-0.5', i === t && 'bg-raised')}>
                  <button
                    type="button"
                    aria-current={i === t ? 'step' : undefined}
                    aria-label={`Go to step ${i + 1}, ${word(i)}`}
                    onClick={() => playback.seek(i)}
                    className={cx(
                      'min-h-10 w-full min-w-14 rounded-md border px-1.5 font-medium',
                      i === t ? 'border-text' : 'border-line',
                    )}
                  >
                    {word(i)}
                    {c.marked.includes(i) && <span aria-hidden> ★</span>}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {timeline.map((r) => (
              <tr
                key={r.id}
                className={cx(
                  'border-t border-line',
                  activeOp && r.ops?.includes(activeOp) && 'bg-raised font-semibold',
                )}
              >
                <th scope="row" className="py-1 pr-2 text-left font-normal whitespace-nowrap">
                  {r.label}
                </th>
                {r.cells.map((cell, i) => (
                  <td
                    key={i}
                    className={cx(
                      'px-1.5 py-1 text-right font-mono',
                      r.tone,
                      i === t && 'bg-raised',
                    )}
                  >
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollX>
      {c.marked.length > 0 && <p className="text-sm text-muted">★ marks a token to remember.</p>}

      <section aria-label="Hidden state" className="space-y-3 rounded-lg border border-line p-3">
        <h3 className="text-base font-semibold">
          Hidden state<span className="font-normal text-muted">, after step {t + 1}</span>
        </h3>
        <p className="text-sm">kept = Ā × before. written = B̄ × u. after = kept + written.</p>
        {components.map((k) => (
          <div
            key={k}
            role="group"
            aria-label={`State component h${k + 1}`}
            className="space-y-0.5"
          >
            <p className="text-sm font-semibold text-hidden">h{k + 1}</p>
            <SignedBar
              label="before"
              value={get(step.before, channel, k)}
              scale={scale}
              color="var(--muted)"
            />
            <SignedBar
              label="kept"
              value={get(step.kept, channel, k)}
              scale={scale}
              color="var(--hidden)"
              emphasis={activeOp === 'keep'}
            />
            <SignedBar
              label="written"
              value={get(step.written, channel, k)}
              scale={scale}
              color="var(--input)"
              emphasis={activeOp === 'write'}
            />
            <SignedBar
              label="after"
              value={get(step.after, channel, k)}
              scale={scale}
              color="var(--hidden)"
              emphasis={activeOp === 'update'}
            />
          </div>
        ))}
      </section>

      <NumberTable
        label="Parameters at this step, one column per state component"
        head={[`Step ${t + 1}`, ...components.map((k) => `h${k + 1}`)]}
        rows={arithmetic}
        activeOp={activeOp}
      />

      <p
        className={cx(
          'rounded-md px-3 py-2 font-mono text-sm break-words',
          (activeOp === 'read' || activeOp === 'skip') && 'bg-raised',
        )}
      >
        y = Σ C h + D u = {components.map((k) => term(get(step.read, channel, k))).join(' + ')} +{' '}
        {term(demo.D[channel] ?? 1)}×{term(step.u[channel] ?? 0)} ={' '}
        <strong className="text-output">{n3(step.y[channel] ?? 0)}</strong>
      </p>

      <section
        aria-label="Projections"
        className={cx('space-y-1 text-sm', activeOp === 'params' && 'rounded-md bg-raised p-2')}
      >
        <h3 className="text-base font-semibold">Where Δ, B and C come from</h3>
        <p className="font-mono break-words">
          {c.override ? (
            <>Δ = {n3(step.delta[channel] ?? 0)}, typed by hand</>
          ) : (
            <>
              Δ = softplus({term(c.deltaWeight)}×{term(step.u[0] ?? 0)} + {term(c.deltaBias)}) ={' '}
              {n3(step.delta[channel] ?? 0)}
            </>
          )}
        </p>
        {(['B', 'C'] as const).map((name) => {
          const weight = name === 'B' ? params.bWeight : params.cWeight;
          return (
            <ul key={name} className="font-mono">
              {components.map((k) => (
                <li key={k} className="break-words">
                  {name}
                  {k + 1} ={' '}
                  {(weight[k] ?? [])
                    .map((w, d) => `${term(w)}×${term(step.u[d] ?? 0)}`)
                    .join(' + ')}{' '}
                  + 1 = {n3(step[name][k] ?? 0)}
                </li>
              ))}
            </ul>
          );
        })}
        <p className="text-muted">
          {width === 2
            ? 'Δ reads channel 1 only here. B and C read both channels and are shared by them; each channel has its own state.'
            : 'The weights of B and C come from the seed.'}
        </p>
      </section>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'selective-scan',
  title: 'Selective scan',
  summary:
    'Step through the recurrence that decides, token by token, what to keep and what to write.',
  config,
  Component: SelectiveScanLab,
  presets: [
    { id: 'remember', label: 'Remember through filler', config: {} },
    {
      id: 'two',
      label: 'Two tokens to keep',
      config: {
        words: ['um', 'red', 'uh', 'well', 'blue', 'ok'],
        values: [0.1, 1.8, -0.2, 0.1, 1.6, -0.1],
        marked: [1, 4],
      },
    },
    { id: 'forget', label: 'Forget quickly', config: { deltaWeight: 0, deltaBias: 1.5 } },
    {
      id: 'constant',
      label: 'Not selective',
      config: { deltaWeight: 0, deltaBias: -1, inputBC: false },
    },
    {
      id: 'numbers',
      label: 'Numbers',
      config: {
        words: ['3', '1', '2', '0', '1'],
        values: [3, 1, 2, 0, 1],
        marked: [],
        deltaWeight: 1,
        deltaBias: -2,
      },
    },
  ],
  equations: [...selectiveScanEquations, ...selectiveParameterEquations],
  code: [
    {
      language: 'steps',
      code: `
Compute Δ, B and C from the input  #@params
Discretize: Ā = exp(ΔA), and B̄ = ΔB  #@discretize
Keep: multiply the old state by Ā  #@keep
Write: multiply the input by B̄  #@write
Add the two to get the new state  #@update
Read the state with C  #@read
Add the direct term D u  #@skip`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

u = np.array([0.1, 2.0, -0.2, 0.1, -0.1, 0.2])
A = np.array([-1.0, -2.0])  # fixed and negative
W_B, W_C = np.array([0.2, -0.3]), np.array([-0.1, 0.4])  # example weights
D = 1.0

delta = np.logaddexp(0.0, 3.0 * u - 3.0)  # softplus  #@params
B = np.outer(u, W_B) + 1.0  # [L, N]  #@params
C = np.outer(u, W_C) + 1.0  # [L, N]  #@params

h = np.zeros(2)
for t in range(len(u)):
    Abar = np.exp(delta[t] * A)  #@keep
    Bbar = delta[t] * B[t]  # the official code's choice  #@write
    exact = np.expm1(delta[t] * A) / A * B[t]  # exact hold, not used  #@discretize
    h = Abar * h + Bbar * u[t]  #@update
    y = C[t] @ h  #@read
    y += D * u[t]  #@skip
    print(t + 1, h.round(3), round(float(y), 3))`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

def selective_scan(u, delta, A, B, C, D):  # u, delta: [L, D_inner]
    h = torch.zeros_like(A)  # [D_inner, N]
    ys = []
    for t in range(u.shape[0]):
        Abar = torch.exp(delta[t, :, None] * A)  #@keep
        Bbar = delta[t, :, None] * B[t]  #@write
        h = Abar * h + Bbar * u[t, :, None]  #@update
        ys.append(h @ C[t] + D * u[t])  #@read
    return torch.stack(ys)`,
    },
  ],
  simplifications: [
    'The inputs are hand-picked numbers standing in for token features. Nothing here is trained.',
    'One sequence, 4 to 8 tokens, 1 or 2 inner channels, float64.',
    'B and C have a bias of 1 so that they can be made constant. The reference x_proj has none.',
    'The step-size projection reads only the first channel, with a scale of 1.',
    'The loop is sequential. The published CUDA kernel is not reproduced.',
  ],
});
