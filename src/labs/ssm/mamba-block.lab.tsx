import { useMemo, useState, type ReactNode } from 'react';
import { Link } from 'react-router';
import {
  ControlGroup,
  PlaybackControls,
  SeedControl,
  Segmented,
  Select,
} from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { mambaBlockEquations } from '@/content/equations/mamba';
import { createRng, range } from '@/engine/core';
import { transpose, type Matrix } from '@/engine/linear-algebra';
import {
  DEFAULT_MAMBA_CONFIG,
  initMambaParams,
  initMambaState,
  mambaForward,
  mambaParameterCount,
  mambaStep,
  type MambaState,
} from '@/engine/mamba';
import { choice, defineConfig, seed } from '@/lib/config';
import { cx, fmt, fmtVec } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { NumberTable } from './mamba/parts';

interface Config {
  dState: '2' | '3' | '4';
  dConv: '2' | '3' | '4';
  seed: number;
}

const config = defineConfig<Config>({
  dState: choice(['2', '3', '4'], '4'),
  dConv: choice(['2', '3', '4'], '4'),
  seed: seed(7),
});

const L = 5;
const STAGES = [
  { op: 'in-proj', name: 'Input projection' },
  { op: 'split', name: 'Split' },
  { op: 'conv', name: 'Causal convolution' },
  { op: 'silu', name: 'SiLU' },
  { op: 'params', name: 'Parameter projections' },
  { op: 'delta', name: 'Step size Δ' },
  { op: 'scan', name: 'Selective scan' },
  { op: 'skip', name: 'Skip term' },
  { op: 'gate', name: 'Gate' },
  { op: 'out-proj', name: 'Output projection' },
] as const;

const n3 = (x: number) => fmt(x, 3);
const term = (x: number) => (x < 0 ? `(${n3(x)})` : n3(x));
const get = (m: Matrix, i: number, j: number) => m[i]?.[j] ?? 0;
const names = (prefix: string, n: number) => range(n).map((i) => `${prefix}${i + 1}`);

/** A sequence tensor [positions, features], drawn with positions as columns. */
function Sequence({
  title,
  data,
  role,
  position,
  rows,
  rowTitle = 'channel',
}: {
  title: string;
  data: Matrix;
  role?: 'input' | 'param' | 'hidden' | 'output';
  position: number;
  rows?: string[];
  rowTitle?: string;
}) {
  return (
    <div className="max-w-full min-w-0">
      <p className="mb-1 text-sm font-semibold">
        {title}{' '}
        <span className="font-mono font-normal text-muted">
          [{data.length}, {data[0]?.length}]
        </span>
      </p>
      <MatrixGrid
        label={title}
        data={transpose(data)}
        role={role}
        rowLabels={rows ?? names('', data[0]?.length ?? 0)}
        colLabels={names('t', data.length)}
        rowTitle={rowTitle}
        highlight={(_, j) => j === position}
      />
    </div>
  );
}

function Weights({
  title,
  data,
  rows,
  cols,
  role = 'param',
}: {
  title: string;
  data: Matrix;
  rows?: string[];
  cols?: string[];
  role?: 'param' | 'hidden';
}) {
  return (
    <div className="max-w-full min-w-0">
      <p
        className={cx(
          'mb-1 text-sm font-semibold',
          role === 'param' ? 'text-param' : 'text-hidden',
        )}
      >
        {title}{' '}
        <span className="font-mono font-normal text-muted">
          [{data.length}, {data[0]?.length}]
        </span>
      </p>
      <MatrixGrid
        label={title}
        data={data}
        role={role}
        rowLabels={rows ?? names('', data.length)}
        colLabels={cols ?? names('', data[0]?.length ?? 0)}
      />
    </div>
  );
}

const Grids = ({ children }: { children: ReactNode }) => (
  <div className="flex flex-wrap items-start gap-x-6 gap-y-4">{children}</div>
);
const Sum = ({ children }: { children: ReactNode }) => (
  <p className="rounded-md bg-raised px-3 py-2 font-mono text-sm break-words">{children}</p>
);
const Wire = () => <span aria-hidden className="mx-auto block h-3 w-px bg-line-strong" />;

function MambaBlockLab({ config: c, set }: LabProps<Config>) {
  const [position, setPosition] = useState(2);
  const [channel, setChannel] = useState(0);
  const r = useMemo(() => {
    const cfg = { ...DEFAULT_MAMBA_CONFIG, dState: Number(c.dState), dConv: Number(c.dConv) };
    const params = initMambaParams(cfg, c.seed);
    const rng = createRng(c.seed + 1);
    const x = range(L).map(() =>
      range(cfg.dModel).map(() => Math.round(rng.uniform(-2, 2) * 10) / 10),
    );
    const trace = mambaForward(params, x);
    // The same sequence again, one token at a time with stored state.
    const stepped: { y: number[]; state: MambaState }[] = [];
    let state = initMambaState(params);
    for (const token of x) {
      const s = mambaStep(params, token, state);
      stepped.push(s);
      state = s.state;
    }
    return { params, x, trace, stepped, counts: mambaParameterCount(params) };
  }, [c.dState, c.dConv, c.seed]);

  const playback = usePlayback(STAGES.length, { stepMs: 1800 });
  const stage = playback.index;
  const [activeOp] = useActiveOp();
  const { trace: tr, params: p } = r;
  const D = p.D.length;
  const N = Number(c.dState);
  const K = Number(c.dConv);
  const dModel = tr.x[0]?.length ?? 0;
  const t = position;
  const d = channel;
  const stepped = r.stepped[t]!;
  const shapes = [
    `[${L}, ${2 * D}]`,
    `two of [${L}, ${D}]`,
    `[${L}, ${D}]`,
    `[${L}, ${D}]`,
    `[${L}, ${1 + 2 * N}]`,
    `[${L}, ${D}]`,
    `[${L}, ${D}]`,
    `[${L}, ${D}]`,
    `[${L}, ${D}]`,
    `[${L}, ${dModel}]`,
  ];

  usePublish(
    useMemo(() => {
      const tensor = (
        id: string,
        name: string,
        data: Matrix,
        role: NamedTensor['role'],
        operationId: string,
        axes: [string, string] = ['position', 'channel'],
      ): NamedTensor => ({
        id,
        name,
        shape: [data.length, data[0]?.length ?? 0],
        axes,
        data: data.flat(),
        role,
        operationId,
      });
      const at = `position ${t + 1}`;
      return {
        symbols: {
          x: `${at}: ${fmtVec(tr.x[t] ?? [])}`,
          xb: `${at}: ${fmtVec(tr.xBranch[t] ?? [])}`,
          z: `${at}: ${fmtVec(tr.z[t] ?? [])}`,
          uu: `${at}: ${fmtVec(tr.u[t] ?? [])}`,
          ssm: `${at}: ${fmtVec(tr.ssmOut[t] ?? [])}`,
          gate: `${at}: ${fmtVec(tr.gate[t] ?? [])}`,
        },
        tensors: [
          tensor('x', 'x', tr.x, 'input', 'in-proj', ['position', 'model feature']),
          tensor('xz', 'in_proj output', tr.xz, 'hidden', 'in-proj'),
          tensor('z', 'z', tr.z, 'input', 'split'),
          tensor('conv', 'convolution output', tr.conv, 'hidden', 'conv'),
          tensor('u', 'u', tr.u, 'hidden', 'silu'),
          tensor('B', 'B', tr.B, 'param', 'params', ['position', 'state']),
          tensor('C', 'C', tr.C, 'param', 'params', ['position', 'state']),
          tensor('delta', 'Δ', tr.delta, 'hidden', 'delta'),
          tensor('ssm', 'SSM output', tr.ssmOut, 'hidden', 'scan'),
          tensor('y', 'y', tr.y, 'output', 'out-proj', ['position', 'model feature']),
        ],
      };
    }, [tr, t]),
  );

  const node = (i: number) => {
    const s = STAGES[i]!;
    return (
      <button
        type="button"
        aria-pressed={stage === i}
        onClick={() => playback.seek(i)}
        className={cx(
          'block w-full rounded-md border px-2 py-1.5 text-left text-sm',
          stage === i ? 'border-2 border-text bg-raised font-semibold' : 'border-line-strong',
          activeOp === s.op && 'bg-raised outline-2 outline-text',
        )}
      >
        {s.name}
        <span className="block font-mono font-normal text-muted">{shapes[i]}</span>
      </button>
    );
  };
  const context = (text: string) => (
    <p className="rounded-md border border-dashed border-line px-2 py-1 text-sm text-muted">
      {text}
    </p>
  );

  const taps = range(K).map((k) => {
    const at = t - K + 1 + k;
    return { at, value: at < 0 ? 0 : get(tr.xBranch, at, d), weight: get(p.convWeight, d, k) };
  });
  const stateRows = range(N).map((n) => ({
    id: String(n),
    label: `h${n + 1}`,
    cells: tr.scan.steps.map((s) => n3(get(s.after, d, n))),
  }));
  const difference = Math.max(...stepped.y.map((v, i) => Math.abs(v - get(tr.y, t, i))));
  const channelNames = names('', D);

  const details: ReactNode[] = [
    <>
      <p>
        One matrix multiplies every position's {dModel} features into {2 * D} numbers, which is two
        times the inner width {D} (expand 2). There is no bias.
      </p>
      <Grids>
        <Sequence title="Input x" data={tr.x} role="input" position={t} rowTitle="feature" />
        <Sequence title="in_proj output" data={tr.xz} role="hidden" position={t} />
      </Grids>
    </>,
    <>
      <p>
        The first {D} channels form the content branch. The last {D} form z, which only returns at
        the gate.
      </p>
      <Grids>
        <Sequence title="Content branch" data={tr.xBranch} role="input" position={t} />
        <Sequence title="Gate branch z" data={tr.z} role="input" position={t} />
      </Grids>
    </>,
    <>
      <p>
        Each channel has its own filter of {K} weights and a bias. The output at t reads inputs t −{' '}
        {K - 1} to t only: {K - 1} zeros are padded on the left.
      </p>
      <Sum>
        channel {d + 1}, t{t + 1}:{' '}
        {taps
          .map((w) => `${term(w.weight)}×${w.at < 0 ? '0 (padding)' : term(w.value)}`)
          .join(' + ')}{' '}
        + {term(p.convBias[d] ?? 0)} = <strong>{n3(get(tr.conv, t, d))}</strong>
      </Sum>
      <Grids>
        <Weights title="Filters" data={p.convWeight} rows={channelNames} />
        <Sequence title="Convolution output" data={tr.conv} role="hidden" position={t} />
      </Grids>
    </>,
    <>
      <p>SiLU is x times the logistic sigmoid of x. Its output u is the input of the scan.</p>
      <Sum>
        SiLU({n3(get(tr.conv, t, d))}) = <strong>{n3(get(tr.u, t, d))}</strong>
      </Sum>
      <Sequence title="u" data={tr.u} role="hidden" position={t} />
    </>,
    <>
      <p>
        x_proj maps the {D} channels of u to 1 + {N} + {N} numbers per position: the step-size
        feature (dt_rank = ceil({dModel} / 16) = 1), then B, then C. It has no bias. B and C are
        shared by all {D} channels.
      </p>
      <Sequence
        title="x_proj output"
        data={tr.xDbl}
        role="param"
        position={t}
        rowTitle="output"
        rows={['dt', ...names('B', N), ...names('C', N)]}
      />
    </>,
    <>
      <p>
        dt_proj turns the one feature into a step size for each channel, adds a bias and applies
        softplus, so every Δ is positive. The bias starts so that Δ is between 0.001 and 0.1 when
        the feature is 0.
      </p>
      <Sum>
        channel {d + 1}, t{t + 1}: softplus({term(get(p.dtProjWeight, d, 0))}×
        {term(get(tr.dtLow, t, 0))} + {term(p.dtProjBias[d] ?? 0)}) ={' '}
        <strong>{n3(get(tr.delta, t, d))}</strong>
      </Sum>
      <Grids>
        <Weights
          title="dt_proj weight and bias"
          data={p.dtProjWeight.map((row, i) => [...row, p.dtProjBias[i] ?? 0])}
          rows={channelNames}
          cols={['weight', 'bias']}
        />
        <Sequence title="Δ" data={tr.delta} role="hidden" position={t} />
      </Grids>
    </>,
    <>
      <p>
        Each channel keeps {N} state values with A = −1 to −{N} at initialisation. At every position
        h = exp(ΔA) h + ΔB u, and the output is Σ C h. The state of the whole layer is [{D}, {N}].{' '}
        <Link to="/playground/mamba?lab=selective-scan" className="underline">
          Step through one update in the selective scan lab
        </Link>
        .
      </p>
      <p className="text-sm font-semibold">State of channel {d + 1} after each position</p>
      <NumberTable
        label={`State of channel ${d + 1} over the sequence`}
        head={['State', ...names('t', L)]}
        rows={stateRows}
        column={t}
      />
      <Grids>
        <Sequence title="Σ C h" data={tr.stateOut} role="hidden" position={t} />
      </Grids>
    </>,
    <>
      <p>
        The parameter D weighs u and adds it to the state output, a path around the state. It starts
        at 1. The reference does this inside the scan function.
      </p>
      <Sum>
        channel {d + 1}, t{t + 1}: {term(get(tr.stateOut, t, d))} + {term(p.D[d] ?? 0)}×
        {term(get(tr.u, t, d))} = <strong>{n3(get(tr.ssmOut, t, d))}</strong>
      </Sum>
      <Sequence title="Scan output plus D u" data={tr.ssmOut} role="hidden" position={t} />
    </>,
    <>
      <p>
        The other branch comes back: each value is multiplied by SiLU(z). SiLU is not limited to 0
        to 1, so the gate can also enlarge or flip a channel.
      </p>
      <Sum>
        channel {d + 1}, t{t + 1}: {term(get(tr.ssmOut, t, d))} × SiLU({n3(get(tr.z, t, d))}) ={' '}
        {term(get(tr.ssmOut, t, d))} × {term(get(tr.gate, t, d))} ={' '}
        <strong>{n3(get(tr.gated, t, d))}</strong>
      </Sum>
      <Grids>
        <Sequence title="SiLU(z)" data={tr.gate} role="hidden" position={t} />
        <Sequence title="Gated output" data={tr.gated} role="hidden" position={t} />
      </Grids>
    </>,
    <>
      <p>
        A last matrix, without bias, maps {D} channels back to the model width {dModel}.
      </p>
      <Grids>
        <Weights title="out_proj" data={p.outProj} cols={channelNames} />
        <Sequence title="Output y" data={tr.y} role="output" position={t} rowTitle="feature" />
      </Grids>
      <section aria-label="One token at a time" className="space-y-2 border-t border-line pt-3">
        <h3 className="text-base font-semibold">One token at a time</h3>
        <p>
          During generation the block does not reread earlier tokens. It keeps the last {K} inputs
          of the convolution [{K}, {D}] and the scan state [{D}, {N}]. After token {t + 1}, step()
          gives y = <span className="font-mono">{fmtVec(stepped.y, 3)}</span>. The full-sequence
          forward differs from it by {difference < 1e-12 ? 'less than 10⁻¹²' : n3(difference)}.
        </p>
        <Grids>
          <Weights
            title="Convolution state"
            role="hidden"
            data={transpose(stepped.state.conv)}
            rows={channelNames}
            cols={range(K).map((k) => (k === K - 1 ? 'now' : `${K - 1 - k} ago`))}
          />
          <Weights
            title="Scan state"
            role="hidden"
            data={stepped.state.ssm}
            rows={channelNames}
            cols={names('h', N)}
          />
        </Grids>
      </section>
    </>,
  ];

  return (
    <LabLayout
      controls={
        <ControlGroup title="Block">
          <Segmented
            label="State size d_state"
            value={c.dState}
            options={['2', '3', '4'].map((v) => ({ value: v as Config['dState'], label: v }))}
            onChange={(dState) => set({ dState })}
          />
          <Segmented
            label="Convolution width d_conv"
            value={c.dConv}
            options={['2', '3', '4'].map((v) => ({ value: v as Config['dConv'], label: v }))}
            onChange={(dConv) => set({ dConv })}
          />
          <SeedControl value={c.seed} onChange={(s) => set({ seed: s })} />
          <p className="text-sm text-muted">
            d_model 4, expand 2, inner width {D}, {L} positions, dt_rank 1. The seed draws the
            weights and the input vectors.
          </p>
        </ControlGroup>
      }
      footer={
        <section aria-label="Parameters" className="space-y-2">
          <h3 className="text-base font-semibold">
            Parameters by component: {r.counts.total} in total
          </h3>
          <NumberTable
            label="Parameter count by component"
            head={['Component', 'Shape', 'Count']}
            rows={r.counts.rows.map((row) => ({
              id: row.component,
              label: row.component,
              cells: [row.shape, row.count],
            }))}
          />
        </section>
      }
    >
      <PlaybackControls
        playback={playback}
        unit="Stage"
        describe={(i) => `${STAGES[i]!.name}: output shape ${shapes[i]}.`}
      />
      <div className="grid grid-cols-2 gap-3">
        <Segmented
          label="Position"
          value={String(position)}
          options={range(L).map((i) => ({ value: String(i), label: `${i + 1}` }))}
          onChange={(v) => setPosition(Number(v))}
        />
        <Select
          label="Inner channel"
          value={String(channel)}
          options={range(D).map((i) => ({ value: String(i), label: `Channel ${i + 1}` }))}
          onChange={(v) => setChannel(Number(v))}
        />
      </div>

      <div className="grid items-start gap-5 @3xl:grid-cols-[14rem_minmax(0,1fr)]">
        <div role="group" aria-label="Data flow" className="mx-auto w-full max-w-sm">
          {context('Normalization before the block (not computed)')}
          <Wire />
          {node(0)}
          <Wire />
          {node(1)}
          <div className="grid grid-cols-[minmax(0,2fr)_minmax(0,1fr)] gap-2">
            <div role="group" aria-label="Content branch">
              <Wire />
              <p className="text-sm text-muted">Content</p>
              {[2, 3, 4, 5, 6, 7].map((i, k) => (
                <div key={i}>
                  {k > 0 && <Wire />}
                  {node(i)}
                </div>
              ))}
              <Wire />
            </div>
            <div role="group" aria-label="Gate branch" className="flex flex-col items-center">
              <span aria-hidden className="block h-3 w-px bg-line-strong" />
              <p className="text-sm text-muted">Gate</p>
              <span aria-hidden className="block w-px flex-1 bg-line-strong" />
              <p className="bg-surface py-1 text-center text-sm">z waits, then SiLU(z)</p>
              <span aria-hidden className="block w-px flex-1 bg-line-strong" />
            </div>
          </div>
          {node(8)}
          <Wire />
          {node(9)}
          <Wire />
          {context('Add the block input back, the residual (not computed)')}
        </div>
        <section aria-label={`Stage: ${STAGES[stage]!.name}`} className="min-w-0 space-y-3 text-sm">
          <h3 className="text-base font-semibold">{STAGES[stage]!.name}</h3>
          {details[stage]}
        </section>
      </div>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'mamba-block',
  title: 'Mamba block',
  summary: 'Follow a short sequence through every stage of a small Mamba v1 block.',
  config,
  Component: MambaBlockLab,
  presets: [
    { id: 'default', label: 'd_state 4, d_conv 4', config: {} },
    { id: 'small', label: 'd_state 2, d_conv 2', config: { dState: '2', dConv: '2' } },
  ],
  equations: mambaBlockEquations,
  code: [
    {
      language: 'steps',
      code: `
Project each input to twice the inner width  #@in-proj
Split into the content branch and z  #@split
Convolve each content channel with past positions only  #@conv
Apply SiLU  #@silu
Project to the step-size feature, B and C  #@params
Make Δ with dt_proj, its bias and softplus  #@delta
Run the selective scan  #@scan
Add D times u  #@skip
Multiply by SiLU(z)  #@gate
Project back to the model width  #@out-proj`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
L, d_model, d_inner, N, K, R = 5, 4, 8, 4, 4, 1
u_ = lambda b, *s: rng.uniform(-b, b, s)
W_in = u_(0.5, 2 * d_inner, d_model)
W_conv, b_conv = u_(0.5, d_inner, K), u_(0.5, d_inner)
W_x = u_(d_inner**-0.5, R + 2 * N, d_inner)
W_dt = u_(1.0, d_inner, R)
dt = np.exp(rng.uniform(np.log(0.001), np.log(0.1), d_inner))
b_dt = dt + np.log(-np.expm1(-dt))  # softplus(b_dt) == dt
A = -np.tile(np.arange(1.0, N + 1), (d_inner, 1))
D = np.ones(d_inner)
W_out = u_(d_inner**-0.5, d_model, d_inner)
silu = lambda v: v / (1 + np.exp(-v))

x = rng.uniform(-2, 2, (L, d_model))
xz = x @ W_in.T  #@in-proj
xb, z = xz[:, :d_inner], xz[:, d_inner:]  #@split
pad = np.vstack([np.zeros((K - 1, d_inner)), xb])
conv = np.stack([(pad[t:t + K].T * W_conv).sum(1) + b_conv for t in range(L)])  #@conv
u = silu(conv)  #@silu
dt_low, B, C = np.split(u @ W_x.T, [R, R + N], axis=1)  #@params
delta = np.logaddexp(0.0, dt_low @ W_dt.T + b_dt)  #@delta
h = np.zeros((d_inner, N))
y = np.zeros((L, d_inner))
for t in range(L):
    h = np.exp(delta[t, :, None] * A) * h + delta[t, :, None] * B[t] * u[t, :, None]  #@scan
    y[t] = h @ C[t]
y = y + D * u  #@skip
y = y * silu(z)  #@gate
out = y @ W_out.T  #@out-proj
print(out.round(3))`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

def mamba_forward(x, m):  # x: [L, d_model]; m holds the layers of the reference module
    L = x.shape[0]
    xz = m.in_proj(x)  #@in-proj
    xb, z = xz.chunk(2, dim=-1)  #@split
    conv = m.conv1d(xb.T[None])[0, :, :L].T  # padding=d_conv - 1, then cut  #@conv
    u = F.silu(conv)  #@silu
    R, N = m.dt_proj.in_features, m.A_log.shape[1]
    dt, B, C = m.x_proj(u).split([R, N, N], dim=-1)  #@params
    delta = F.softplus(m.dt_proj(dt))  #@delta
    A = -torch.exp(m.A_log)
    h, ys = torch.zeros_like(A), []
    for t in range(L):
        h = torch.exp(delta[t, :, None] * A) * h + delta[t, :, None] * B[t] * u[t, :, None]  #@scan
        ys.append(h @ C[t])
    y = torch.stack(ys) + m.D * u  #@skip
    y = y * F.silu(z)  #@gate
    return m.out_proj(y)  #@out-proj`,
      note: 'Needs the layers of a Mamba module to be passed in; it is not a complete program.',
    },
  ],
  simplifications: [
    'One sequence of 5 positions, no batch, float64, d_model 4. Real models use hundreds or thousands of channels.',
    'No CUDA kernel and no fused scan: the loop is written out.',
    'Weights are randomly initialised with the reference distributions, not trained, and the inputs are random vectors rather than embeddings.',
    'Normalization and the residual connection around the block are shown as context and not computed.',
  ],
});
