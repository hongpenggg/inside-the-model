import { describe, expect, it } from 'vitest';
import { createRng, range, softplus } from '../core';
import type { Matrix } from '../linear-algebra';
import {
  composeAffine,
  DEFAULT_MAMBA_CONFIG,
  discreteB,
  initMambaParams,
  initMambaState,
  inverseSoftplus,
  mambaForward,
  mambaParameterCount,
  mambaStep,
  memoryAt,
  parallelScan,
  s4dRealA,
  scanAffineMaps,
  scanDemo,
  scanStep,
  selectiveScan,
  timeInvariantSsm,
  type ScanDemoConfig,
} from '.';
import { blockFixture, scanFixture } from './reference-fixtures';

function close(actual: unknown, expected: unknown, tol = 1e-9) {
  if (Array.isArray(expected)) {
    expect(actual).toHaveLength(expected.length);
    expected.forEach((e, i) => close((actual as unknown[])[i], e, tol));
  } else expect(Math.abs((actual as number) - (expected as number))).toBeLessThan(tol);
}

describe('selective scan', () => {
  it('matches a case worked by hand', () => {
    // One channel, one state component: A = -1, Δ = ln 2 then ln 4, B = 3, C = 2, D = 1.
    const trace = selectiveScan({
      u: [[1], [2]],
      delta: [[Math.LN2], [Math.log(4)]],
      A: [[-1]],
      B: [[3], [3]],
      C: [[2], [2]],
      D: [1],
    });
    const [first, second] = trace.steps;
    expect(first!.Abar[0]![0]).toBeCloseTo(0.5, 14);
    expect(first!.written[0]![0]).toBeCloseTo(3 * Math.LN2, 14);
    expect(first!.y[0]).toBeCloseTo(6 * Math.LN2 + 1, 14);
    expect(second!.Abar[0]![0]).toBeCloseTo(0.25, 14);
    expect(second!.kept[0]![0]).toBeCloseTo(0.75 * Math.LN2, 14);
    expect(second!.written[0]![0]).toBeCloseTo(6 * Math.log(4), 14);
    expect(trace.finalState[0]![0]).toBeCloseTo(12.75 * Math.LN2, 13);
    expect(trace.y[1]![0]).toBeCloseTo(25.5 * Math.LN2 + 2, 13);
  });

  it('matches the NumPy port of selective_scan_ref', () => {
    const f = scanFixture;
    const delta = f.dtRaw.map((r) => r.map((v, d) => softplus(v + f.bias[d]!)));
    close(delta, f.delta);
    const trace = selectiveScan({
      u: f.u,
      delta,
      A: f.aLog.map((r) => r.map((v) => -Math.exp(v))),
      B: f.B,
      C: f.C,
      D: f.D,
    });
    close(trace.y, f.y);
    close(trace.finalState, f.finalState);
  });

  it('keeps Abar strictly between 0 and 1 for positive Δ', () => {
    for (const delta of [1e-12, 1e-6, 0.03, 1, 20, 100])
      for (const a of s4dRealA(4)) {
        const step = scanStep([[1]], { u: [1], delta: [delta], A: [[a]], B: [1], C: [1], D: [0] });
        expect(step.Abar[0]![0]).toBeGreaterThan(0);
        expect(step.Abar[0]![0]).toBeLessThan(1);
      }
  });

  const step = (delta: number, bRule: 'euler' | 'zoh' = 'euler') =>
    scanStep([[5]], { u: [2], delta: [delta], A: [[-3]], B: [4], C: [1], D: [1], bRule });

  it('leaves the state alone and writes nothing as Δ goes to 0', () => {
    for (const rule of ['euler', 'zoh'] as const) {
      const zero = step(0, rule);
      expect(zero.after[0]![0]).toBe(5);
      expect(zero.written[0]![0]).toBe(0);
      expect(step(1e-12, rule).after[0]![0]).toBeCloseTo(5, 9);
    }
  });

  it('forgets for large Δ, where the two rules for B differ', () => {
    expect(step(50).kept[0]![0]).toBeLessThan(1e-60);
    expect(step(50).written[0]![0]).toBeCloseTo(50 * 4 * 2, 9);
    // The exact hold saturates at −B u / A instead of growing with Δ.
    expect(step(50, 'zoh').written[0]![0]).toBeCloseTo((4 * 2) / 3, 9);
  });

  it('stays finite for huge and tiny Δ', () => {
    for (const delta of [1e-300, 1e-18, 1e4, 1e12])
      for (const rule of ['euler', 'zoh'] as const)
        expect(Number.isFinite(step(delta, rule).y[0])).toBe(true);
    expect(discreteB(1e-20, -3, 4, 'zoh') / 4e-20).toBeCloseTo(1, 12);
    expect(discreteB(0.5, 0, 4, 'zoh')).toBe(2);
  });

  it('gets the exact hold right against fine numerical integration of h′ = a h + b u', () => {
    const [a, b, u, delta] = [-2, 0.7, 1.3, 0.9];
    let h = 0.4;
    const n = 20000;
    const dt = delta / n;
    const f = (x: number) => a * x + b * u;
    for (let i = 0; i < n; i++) h += dt * f(h + (dt / 2) * f(h));
    expect(Math.exp(a * delta) * 0.4 + discreteB(delta, a, b, 'zoh') * u).toBeCloseTo(h, 8);
  });

  it('rejects a positive A and mismatched lengths in words', () => {
    expect(() => scanStep([[0]], { u: [1], delta: [1], A: [[1]], B: [1], C: [1], D: [1] })).toThrow(
      /zero or negative/,
    );
    expect(() =>
      selectiveScan({ u: [[1]], delta: [], A: [[-1]], B: [[1]], C: [[1]], D: [1] }),
    ).toThrow(/positions/);
  });

  it('splits the state into what each earlier input still contributes', () => {
    const f = scanFixture;
    const trace = selectiveScan({
      u: f.u,
      delta: f.delta,
      A: f.aLog.map((r) => r.map((v) => -Math.exp(v))),
      B: f.B,
      C: f.C,
      D: f.D,
    });
    const m = memoryAt(trace, 1, 3);
    expect(m.survival[3]).toEqual([1, 1, 1]);
    close(
      m.survival[1],
      range(3).map((n) => trace.steps[2]!.Abar[1]![n]! * trace.steps[3]!.Abar[1]![n]!),
      1e-12,
    );
    range(3).forEach((n) =>
      expect(m.amount.reduce((s, r) => s + r[n]!, 0)).toBeCloseTo(trace.finalState[1]![n]!, 12),
    );
  });
});

describe('parallel scan', () => {
  it('composes affine maps associatively', () => {
    const [p, q, r] = [
      { a: 0.5, b: 1 },
      { a: 2, b: -3 },
      { a: -1.5, b: 0.25 },
    ];
    expect(composeAffine(q, p)).toEqual({ a: 1, b: -1 });
    const left = composeAffine(r, composeAffine(q, p));
    const right = composeAffine(composeAffine(r, q), p);
    expect(left.a).toBeCloseTo(right.a, 14);
    expect(left.b).toBeCloseTo(right.b, 14);
  });

  it('gives the sequential states for every length, in ceil(log2 L) levels', () => {
    const rng = createRng(3);
    for (let L = 1; L <= 9; L++) {
      const maps = range(L).map(() => ({ a: rng.next(), b: rng.uniform(-1, 1) }));
      let h = 0.7;
      const sequential = maps.map((m) => (h = m.a * h + m.b));
      const result = parallelScan(maps, 0.7);
      close(result.states, sequential, 1e-12);
      expect(result.depth).toBe(Math.ceil(Math.log2(L)));
    }
    expect(parallelScan(range(8).map(() => ({ a: 1, b: 1 }))).compositions).toBe(7 + 6 + 4);
  });

  it('reproduces one component of a selective scan', () => {
    const demo = scanDemo(base);
    const states = parallelScan(scanAffineMaps(demo.trace, 0, 1)).states;
    close(
      states,
      demo.trace.steps.map((s) => s.after[0]![1]!),
      1e-12,
    );
  });
});

const base: ScanDemoConfig = {
  values: [0.1, 2, -0.2, 0.1, -0.1, 0.2],
  width: 1,
  stateSize: 2,
  deltaWeight: 3,
  deltaBias: -3,
  inputBC: true,
  bRule: 'euler',
  seed: 1,
};

describe('scan demonstration', () => {
  it('projects the step size from the input', () => {
    const demo = scanDemo(base);
    expect(demo.delta[1]![0]).toBeCloseTo(Math.log1p(Math.exp(3)), 12);
    expect(demo.delta[0]![0]).toBeCloseTo(Math.log1p(Math.exp(-2.7)), 12);
    const { bWeight, bBias } = demo.projections;
    expect(demo.trace.steps[1]!.B[0]).toBeCloseTo(bWeight[0]![0]! * 2 + bBias[0]!, 12);
    expect(demo.timeInvariant).toBe(false);
  });

  it('keeps the marked token through the filler', () => {
    const demo = scanDemo(base);
    const survival = memoryAt(demo.trace, 0, 5).survival;
    expect(survival[1]![0]).toBeGreaterThan(0.75);
    expect(survival[0]![0]).toBeGreaterThan(0);
  });

  it('equals the convolutional form of a time-invariant SSM when nothing reads the input', () => {
    const demo = scanDemo({ ...base, deltaWeight: 0, inputBC: false, width: 2, stateSize: 4 });
    expect(demo.timeInvariant).toBe(true);
    demo.fixed.channels.forEach((channel, d) =>
      close(
        demo.trace.y.map((r) => r[d]!),
        channel.y,
        1e-12,
      ),
    );
  });

  it('applies a hand-typed Δ in place of the projection', () => {
    const demo = scanDemo({ ...base, deltaOverride: [1, 0, 0, 0, 0, 0] });
    expect(demo.delta).toEqual([[1], [0], [0], [0], [0], [0]]);
    expect(demo.trace.finalState).toEqual(demo.trace.steps[0]!.after);
  });

  it('computes a convolution kernel by hand', () => {
    const r = timeInvariantSsm({ u: [1, 0, 0], delta: Math.LN2, a: [-1], B: [1], C: [1], D: 0 });
    close(r.kernel, [Math.LN2, Math.LN2 / 2, Math.LN2 / 4], 1e-14);
    close(r.y, r.kernel, 1e-14);
  });
});

describe('Mamba block', () => {
  const params = initMambaParams(DEFAULT_MAMBA_CONFIG, 7);
  const rng = createRng(11);
  const x: Matrix = range(6).map(() => range(4).map(() => rng.uniform(-1, 1)));

  it('matches the NumPy port of the reference forward', () => {
    const t = mambaForward(blockFixture.params, blockFixture.x);
    close(t.u, blockFixture.u);
    close(t.delta, blockFixture.delta);
    close(t.scan.finalState, blockFixture.finalState);
    close(t.y, blockFixture.y);
  });

  it('matches it one token at a time', () => {
    let state = initMambaState(blockFixture.params);
    blockFixture.x.forEach((token, i) => {
      const r = mambaStep(blockFixture.params, token, state);
      close(r.y, blockFixture.y[i]);
      state = r.state;
    });
    close(state.ssm, blockFixture.finalState);
  });

  it('gives the same outputs from step() as from the full sequence', () => {
    for (const bRule of ['euler', 'zoh'] as const) {
      const full = mambaForward(params, x, { bRule });
      let state = initMambaState(params);
      x.forEach((token, t) => {
        const before = JSON.stringify(state);
        const r = mambaStep(params, token, state, { bRule });
        expect(JSON.stringify(state)).toBe(before);
        close(r.y, full.y[t], 1e-12);
        state = r.state;
      });
      close(state.ssm, full.scan.finalState, 1e-12);
    }
  });

  it('is causal', () => {
    const before = mambaForward(params, x).y;
    const changed = x.map((r, t) => (t === 3 ? r.map((v) => v + 1) : r));
    const after = mambaForward(params, changed).y;
    expect(after.slice(0, 3)).toEqual(before.slice(0, 3));
    expect(after[3]).not.toEqual(before[3]);
  });

  it('pads the convolution on the left with zeros', () => {
    const t = mambaForward(params, x);
    expect(t.conv[0]![2]).toBeCloseTo(
      params.convWeight[2]![3]! * t.xBranch[0]![2]! + params.convBias[2]!,
      14,
    );
  });

  it('initialises as the reference does', () => {
    expect(inverseSoftplus(softplus(-4))).toBeCloseTo(-4, 12);
    params.aLog.forEach((r) =>
      close(
        r.map((v) => -Math.exp(v)),
        [-1, -2, -3, -4],
        1e-12,
      ),
    );
    expect(params.D).toEqual(new Array(8).fill(1));
    params.dtProjBias.forEach((b) => {
      expect(softplus(b)).toBeGreaterThanOrEqual(0.001 - 1e-12);
      expect(softplus(b)).toBeLessThanOrEqual(0.1 + 1e-12);
    });
    expect(params.dtProjWeight.every((r) => r.length === 1 && Math.abs(r[0]!) <= 1)).toBe(true);
    expect(initMambaParams(DEFAULT_MAMBA_CONFIG, 7)).toEqual(params);
    expect(initMambaParams(DEFAULT_MAMBA_CONFIG, 8)).not.toEqual(params);
  });

  it('counts parameters as worked out by hand', () => {
    // d_model 4, D_inner 8, N 4, d_conv 4, dt_rank 1.
    const { rows, total } = mambaParameterCount(params);
    expect(rows.map((r) => r.count)).toEqual([64, 32, 8, 72, 8, 8, 32, 8, 32]);
    expect(total).toBe(264);
  });

  it('records shapes and rejects a wrong input width', () => {
    const t = mambaForward(params, x);
    expect([t.xz.length, t.xz[0]!.length]).toEqual([6, 16]);
    expect([t.xDbl[0]!.length, t.delta[0]!.length, t.y[0]!.length]).toEqual([9, 8, 4]);
    expect(() => mambaForward(params, [[1, 2]])).toThrow(/d_model = 4/);
  });
});
