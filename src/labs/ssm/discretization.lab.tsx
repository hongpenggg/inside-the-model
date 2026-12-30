import { useMemo } from 'react';
import { ParameterSlider, Segmented, Select } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { ChartData, Line, Plot } from '@/components/plot/Plot';
import { Callout } from '@/components/ui/misc';
import { discretizationEquations } from '@/content/equations/ssm';
import {
  COMPARE_EXAMPLES,
  compareDiscretizations,
  continuousStability,
  errorVsStep,
  METHOD_NAMES,
  METHODS,
  type CompareId,
  type Method,
  type Signal,
} from '@/engine/ssm';
import { choice, defineConfig, num } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { Guide, Marker, MarkerKey, type Shape } from './linear/marks';

const HORIZON = 6;
const MIN_DT = 0.02;
const MAX_DT = 1;
const SYSTEM_IDS = Object.keys(COMPARE_EXAMPLES) as CompareId[];

interface Config {
  system: CompareId;
  signal: Signal;
  dt: number;
}
const config = defineConfig<Config>({
  system: choice(SYSTEM_IDS, 'two-speeds'),
  signal: choice(['step', 'sine'], 'step'),
  dt: num(0.25, { min: MIN_DT, max: MAX_DT }),
});

const LOOK: Record<Method, { shape: Shape; hollow: boolean; assumes: string }> = {
  zoh: { shape: 'circle', hollow: false, assumes: 'The input is constant during each step.' },
  euler: {
    shape: 'triangle',
    hollow: false,
    assumes: 'The rate measured with the old state holds for the whole step.',
  },
  bilinear: {
    shape: 'square',
    hollow: true,
    assumes: 'The state moves at the average of the rates at both ends of the step.',
  },
};
const COLOR = 'var(--output)';
/** On a narrow lab the assumption moves under the method name. */
const WIDE = 'hidden @lg:table-cell';
/** Errors below this are rounding noise; they are drawn on the floor of the chart. */
const FLOOR = 1e-6;
const CEILING = 1e3;
const STEPS = Array.from({ length: 18 }, (_, i) => MIN_DT * (MAX_DT / MIN_DT) ** (i / 17));
const logError = (e: number) => Math.log10(Math.min(CEILING, Math.max(FLOOR, e)));
const errorText = (e: number) =>
  !Number.isFinite(e) ? 'diverged' : e < 1e-9 ? 'below 1e−9' : e.toPrecision(3);
const complex = (z: { re: number; im: number }) =>
  Math.abs(z.im) < 1e-9
    ? fmt(z.re, 3)
    : `${fmt(z.re, 3)} ${z.im < 0 ? '−' : '+'} ${fmt(Math.abs(z.im), 3)}i`;

const CIRCLE = Array.from({ length: 73 }, (_, i) => {
  const a = (i / 72) * 2 * Math.PI;
  return [Math.cos(a), Math.sin(a)] as [number, number];
});

function Discretization({ config: { system, signal, dt }, set }: LabProps<Config>) {
  const sys = COMPARE_EXAMPLES[system].system;
  const r = useMemo(() => compareDiscretizations(sys, dt, HORIZON, signal), [sys, dt, signal]);
  const sweep = useMemo(() => errorVsStep(sys, signal, HORIZON, STEPS), [sys, signal]);
  const continuous = useMemo(() => continuousStability(sys.A), [sys]);
  const [activeOp] = useActiveOp();

  usePublish(
    useMemo(
      () => ({
        symbols: {
          dt: fmt(dt, 3),
          A: sys.A.map((row) => row.map((v) => fmt(v, 2)).join(', ')).join('; '),
          B: sys.B.map((v) => fmt(v, 2)).join(', '),
          Abar: 'one matrix per method',
          Bbar: 'one vector per method',
        },
        tensors: METHODS.flatMap((m) => [
          {
            id: `Abar-${m}`,
            name: `Abar ${METHOD_NAMES[m]}`,
            shape: [2, 2],
            axes: ['to', 'from'],
            data: r.methods[m].system.Abar.flat(),
            role: 'param' as const,
            operationId: m,
          },
          {
            id: `Bbar-${m}`,
            name: `Bbar ${METHOD_NAMES[m]}`,
            shape: [2],
            axes: ['state'],
            data: r.methods[m].system.Bbar,
            role: 'param' as const,
            operationId: m,
          },
        ]),
      }),
      [r, sys, dt],
    ),
  );

  // Scale to the true curve, so a diverging method leaves the chart instead of flattening it.
  const ys = r.reference.map((p) => p.y);
  const lo = Math.min(0, ...ys);
  const hi = Math.max(0, ...ys);
  const pad = Math.max(0.2, (hi - lo) * 0.35);
  const curve = r.reference.filter((_, i, all) => i % Math.ceil(all.length / 400) === 0);
  const last = r.reference[r.reference.length - 1];
  if (last) curve.push(last);
  const dim = (m: Method) =>
    activeOp && METHODS.includes(activeOp as Method) && activeOp !== m ? 0.2 : 1;
  const euler = r.methods.euler;

  return (
    <LabLayout
      controls={
        <>
          <Select
            label="System"
            value={system}
            options={SYSTEM_IDS.map((id) => ({ value: id, label: COMPARE_EXAMPLES[id].label }))}
            onChange={(v) => set({ system: v })}
          />
          <Segmented
            label="Input"
            value={signal}
            options={[
              { value: 'step', label: 'Constant 1' },
              { value: 'sine', label: 'sin 2t' },
            ]}
            onChange={(v) => set({ signal: v })}
          />
          <ParameterSlider
            label="Step size Δ"
            value={dt}
            min={MIN_DT}
            max={MAX_DT}
            digits={3}
            log
            onChange={(v) => set({ dt: v })}
          />
          <p className="text-sm text-muted">
            Each method sees one input value per step, taken at the start of the step.
          </p>
          <div>
            <p className="text-sm font-semibold">Continuous system</p>
            <p className="text-sm">
              Eigenvalues of A: {continuous.eigenvalues.map(complex).join(' and ')}.{' '}
              {continuous.status === 'stable'
                ? 'All real parts are negative, so it is stable.'
                : continuous.status === 'marginal'
                  ? 'One real part is 0, so it neither fades nor grows there.'
                  : 'A real part is positive, so it is unstable.'}
            </p>
          </div>
        </>
      }
      footer={
        <>
          <div className="grid gap-6 @2xl:grid-cols-2">
            <div className={cx('min-w-0 rounded-md', activeOp === 'error' && 'bg-raised')}>
              <p className="text-sm font-semibold">Largest error against step size</p>
              <p className="text-sm text-muted">
                Both axes are powers of ten. Errors below 10⁻⁶ sit on the floor.
              </p>
              <Plot
                title="Largest output error of each method for step sizes from 0.02 to 1"
                x={[Math.log10(MIN_DT) - 0.05, 0.05]}
                y={[-6.5, 3.3]}
                height={260}
                xLabel="log10 Δ"
                yLabel="log10 error"
              >
                <Guide at={Math.log10(dt)} />
                {METHODS.map((m) => (
                  <g key={m} opacity={dim(m)}>
                    <Line
                      points={sweep.map((p) => [Math.log10(p.dt), logError(p.error[m])])}
                      color={COLOR}
                      width={1.5}
                    />
                    {sweep.map((p) => (
                      <Marker
                        key={p.dt}
                        at={[Math.log10(p.dt), logError(p.error[m])]}
                        shape={LOOK[m].shape}
                        hollow={LOOK[m].hollow}
                        color={COLOR}
                      />
                    ))}
                  </g>
                ))}
              </Plot>
              <ChartData
                caption="Largest error against step size"
                columns={['Δ', ...METHODS.map((m) => METHOD_NAMES[m])]}
                rows={sweep.map((p) => [
                  p.dt.toPrecision(3),
                  ...METHODS.map((m) => errorText(p.error[m])),
                ])}
              />
            </div>
            <div className="min-w-0">
              <p className="text-sm font-semibold">Eigenvalues of Ā</p>
              <p className="text-sm text-muted">
                Stable means every one lies inside the unit circle.
              </p>
              <Plot
                title="Eigenvalues of each discrete transition matrix and the unit circle"
                x={[-1.7, 1.7]}
                y={[-1.25, 1.25]}
                height={260}
                square
                origin
              >
                <Line points={CIRCLE} color="var(--muted)" width={1.5} />
                {METHODS.map((m) => (
                  <g key={m} opacity={dim(m)}>
                    {r.methods[m].eigenvalues.map((z, i) => (
                      <Marker
                        key={i}
                        at={[z.re, z.im]}
                        shape={LOOK[m].shape}
                        hollow={LOOK[m].hollow}
                        color={COLOR}
                      />
                    ))}
                  </g>
                ))}
              </Plot>
              <ChartData
                caption="Eigenvalues of each discrete transition matrix"
                columns={['method', 'eigenvalues']}
                rows={METHODS.map((m) => [
                  METHOD_NAMES[m],
                  r.methods[m].eigenvalues.map(complex).join(', '),
                ])}
              />
            </div>
          </div>
          <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Method comparison">
            <table className="w-full text-sm">
              <caption className="sr-only">Assumption, stability and error of each method</caption>
              <thead className="text-left text-muted">
                <tr>
                  {['Method', 'Assumes', 'Largest |eigenvalue|', 'Largest error'].map((h, k) => (
                    <th
                      key={h}
                      scope="col"
                      className={cx('py-1 pr-4 align-bottom font-medium', k === 1 && WIDE)}
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {METHODS.map((m) => (
                  <tr
                    key={m}
                    data-testid={`row-${m}`}
                    className={cx('border-t border-line align-top', activeOp === m && 'bg-raised')}
                  >
                    <th scope="row" className="py-1.5 pr-4 text-left font-medium">
                      {METHOD_NAMES[m]}
                      <span className="block font-normal text-muted @lg:hidden">
                        {LOOK[m].assumes}
                      </span>
                    </th>
                    <td className={cx('min-w-52 py-1.5 pr-4', WIDE)}>{LOOK[m].assumes}</td>
                    <td className="py-1.5 pr-4 font-mono tabular-nums">
                      {fmt(r.methods[m].radius, 3)}
                      {r.methods[m].status === 'unstable' && ', unstable'}
                    </td>
                    <td className="py-1.5 font-mono tabular-nums">
                      {errorText(r.methods[m].maxError)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      }
    >
      <p className="text-sm font-semibold">
        Output from t = 0 to {fmt(r.horizon, 2)}, {r.count} steps of Δ = {fmt(dt, 3)}
      </p>
      <Plot
        title="Continuous output and the samples of each discretization method"
        x={[0, HORIZON]}
        y={[lo - pad, hi + pad]}
        height={340}
        xLabel="time t"
        origin
      >
        <g opacity={activeOp === 'reference' ? 1 : 0.7}>
          <Line points={curve.map((p) => [p.t, p.y])} color="var(--text)" width={2} />
        </g>
        {METHODS.map((m) => (
          <g key={m} opacity={dim(m)}>
            <Line
              points={r.methods[m].points.map((p) => [p.t, p.y])}
              color={COLOR}
              width={1}
              style={m === 'euler' ? 'dashed' : m === 'bilinear' ? 'dotted' : 'solid'}
            />
            {r.methods[m].points.map((p) => (
              <Marker
                key={p.t}
                at={[p.t, p.y]}
                shape={LOOK[m].shape}
                hollow={LOOK[m].hollow}
                color={COLOR}
              />
            ))}
          </g>
        ))}
      </Plot>
      <MarkerKey
        items={[
          { label: 'Fine-step reference', color: 'var(--text)' },
          ...METHODS.map((m) => ({
            label: METHOD_NAMES[m],
            color: COLOR,
            shape: LOOK[m].shape,
            hollow: LOOK[m].hollow,
          })),
        ]}
      />
      <ChartData
        caption="Output samples of each method and the reference"
        columns={['t', 'reference', ...METHODS.map((m) => METHOD_NAMES[m])]}
        rows={r.methods.zoh.points.map((p, i) => [
          fmt(p.t, 3),
          p.exact,
          ...METHODS.map((m) => r.methods[m].points[i]?.y ?? 'diverged'),
        ])}
      />
      <div aria-live="polite">
        {euler.status === 'unstable' && (
          <Callout tone="warning" title="Forward Euler is unstable at this step size">
            <p>
              An eigenvalue of I + ΔA has magnitude {fmt(euler.radius, 3)}, above 1, although the
              continuous system does not grow. The computed values swing or grow step by step and
              leave the chart. A smaller Δ fixes it.
            </p>
          </Callout>
        )}
      </div>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'discretization',
  title: 'Discretization',
  summary: 'Compare three ways of stepping a continuous system against a fine-step solution.',
  config,
  Component: Discretization,
  presets: [
    { id: 'default', label: 'Small step', config: { dt: 0.1 } },
    { id: 'coarse', label: 'Coarse step', config: { dt: 0.4 } },
    { id: 'euler-unstable', label: 'Euler unstable', config: { dt: 0.6 } },
    { id: 'oscillation', label: 'Oscillating system', config: { system: 'oscillator', dt: 0.1 } },
    { id: 'not-held', label: 'Input not held', config: { signal: 'sine', dt: 0.25 } },
    { id: 'singular', label: 'Singular A', config: { system: 'integrator' } },
  ],
  equations: discretizationEquations,
  code: [
    {
      language: 'steps',
      code: `
Solve the continuous system with a very small step as a reference  #@reference
Zero-order hold: take the exponential of the block [[dt A, dt B], [0, 0]]  #@zoh
Forward Euler: I + dt A and dt B  #@euler
Bilinear: solve with (I - dt A / 2)  #@bilinear
Run each recurrence and compare at the sample times  #@error
Check the eigenvalues of each discrete A against the unit circle  #@poles`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

A = np.array([[-1.0, 0.0], [0.0, -4.0]])
B = np.array([1.0, 4.0])
C = np.array([1.0, 1.0])
dt, T, n = 0.25, 6.0, len(B)
I = np.eye(n)

def expm(M):  # scaling and squaring with a Taylor series
    k = max(0, int(np.ceil(np.log2(max(np.abs(M).sum(1).max(), 0.5) / 0.5))))
    S, term, total = M / 2**k, np.eye(len(M)), np.eye(len(M))
    for i in range(1, 19):
        term = term @ S / i
        total = total + term
    for _ in range(k):
        total = total @ total
    return total

block = np.zeros((n + 1, n + 1))
block[:n, :n], block[:n, n] = dt * A, dt * B
E = expm(block)
zoh = E[:n, :n], E[:n, n]  #@zoh
euler = I + dt * A, dt * B  #@euler
half = I - dt / 2 * A
bilinear = np.linalg.solve(half, I + dt / 2 * A), np.linalg.solve(half, dt * B)  #@bilinear

t = dt * np.arange(1, round(T / dt) + 1)
exact = (1 - np.exp(-t)) + (1 - np.exp(-4 * t))  # solution for x(t) = 1  #@reference
for name, (Abar, Bbar) in {"zoh": zoh, "euler": euler, "bilinear": bilinear}.items():
    h, y = np.zeros(n), []
    for _ in t:
        h = Abar @ h + Bbar * 1.0
        y.append(C @ h)
    print(name, np.abs(np.array(y) - exact).max())  #@error
    print(name, np.abs(np.linalg.eigvals(Abar)).max())  #@poles`,
    },
  ],
  simplifications: [
    'Two state components, one input and one output, with D = 0.',
    'The reference is a fourth-order Runge–Kutta solution with many small steps per Δ.',
    'The bilinear rule here holds the input constant within a step and leaves C and D unchanged. Some libraries average the input at both ends instead and also change C and D.',
  ],
});
