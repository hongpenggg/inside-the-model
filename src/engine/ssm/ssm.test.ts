import { describe, expect, it } from 'vitest';
import { createRng } from '../core';
import { identity, matmul, type Matrix } from '../linear-algebra';
import {
  causalSoftmaxAttention,
  compareDiscretizations,
  COMPARE_EXAMPLES,
  continuousStability,
  convolve,
  decayMatrix,
  diagonalSystem,
  discreteStability,
  discretize,
  eigenvalues,
  entryBreakdown,
  errorVsStep,
  EXAMPLES,
  expm,
  impulseResponse,
  INPUT_PATTERNS,
  kernel,
  memoryAt,
  runSsm,
  ssdMatrix,
  ssdRecurrence,
  type DualityInput,
} from '.';

/** NumPy 2.5.3 and SciPy 1.18.1 computed the reference values below. */
const closeMatrix = (a: Matrix, b: Matrix, digits = 12) => {
  expect(a.length).toBe(b.length);
  a.forEach((row, i) => row.forEach((v, j) => expect(v).toBeCloseTo(b[i]![j]!, digits)));
};
const closeList = (a: readonly number[], b: readonly number[], digits = 12) => {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => expect(v).toBeCloseTo(b[i]!, digits));
};

describe('matrix exponential', () => {
  it('handles the zero, diagonal and nilpotent cases', () => {
    closeMatrix(
      expm([
        [0, 0],
        [0, 0],
      ]),
      identity(2),
    );
    closeMatrix(
      expm([
        [1, 0],
        [0, -30],
      ]),
      [
        [Math.E, 0],
        [0, Math.exp(-30)],
      ],
    );
    closeMatrix(
      expm([
        [0, 3],
        [0, 0],
      ]),
      [
        [1, 3],
        [0, 1],
      ],
    );
  });
  it('matches scipy.linalg.expm on a dense matrix that needs squaring', () => {
    const m = [
      [0.6, 4, -2],
      [-3, -1.4, 0.8],
      [0.4, 2.2, -5],
    ];
    closeMatrix(expm(m), [
      [-0.6171144414755135, 0.033981545584813797, 0.2052791786087141],
      [-0.10626231225877383, -0.6243470212795785, 0.071850929039242],
      [-0.20260814186206974, -0.2062907104929018, 0.08777649847344458],
    ]);
  });
  it('satisfies exp(M) exp(−M) = I', () => {
    const rng = createRng(3);
    const m = [0, 1, 2].map(() => [0, 1, 2].map(() => rng.uniform(-2, 2)));
    closeMatrix(matmul(expm(m), expm(m.map((r) => r.map((v) => -v)))), identity(3), 9);
  });
});

describe('discretization', () => {
  const integrator = COMPARE_EXAMPLES.integrator.system;
  it('uses the three formulas for a scalar, checked by hand', () => {
    const sys = diagonalSystem([-2], [3], [1]);
    const zoh = discretize(sys, 0.5, 'zoh');
    expect(zoh.Abar[0]![0]).toBeCloseTo(Math.exp(-1), 14);
    expect(zoh.Bbar[0]).toBeCloseTo(((Math.exp(-1) - 1) / -2) * 3, 14);
    const euler = discretize(sys, 0.5, 'euler');
    expect([euler.Abar[0]![0], euler.Bbar[0]]).toEqual([0, 1.5]);
    const tustin = discretize(sys, 0.5, 'bilinear');
    expect(tustin.Abar[0]![0]).toBeCloseTo(0.5 / 1.5, 14);
    expect(tustin.Bbar[0]).toBeCloseTo(1.5 / 1.5, 14);
  });
  it('matches scipy cont2discrete when A is singular', () => {
    const zoh = discretize(integrator, 0.5, 'zoh');
    closeMatrix(zoh.Abar, [
      [1, 0.39346934028736663],
      [0, 0.6065306597126334],
    ]);
    closeList(zoh.Bbar, [0.10653065971263344, 0.3934693402873666]);
    const tustin = discretize(integrator, 0.5, 'bilinear');
    closeMatrix(tustin.Abar, [
      [1, 0.4],
      [0, 0.6],
    ]);
    closeList(tustin.Bbar, [0.1, 0.4]);
  });
  it('matches scipy for a non-diagonal oscillator', () => {
    const sys = COMPARE_EXAMPLES.oscillator.system;
    const zoh = discretize(sys, 0.25, 'zoh');
    closeMatrix(zoh.Abar, [
      [0.66205946691744, 0.6167722556527466],
      [-0.6167722556527467, 0.66205946691744],
    ]);
    closeList(zoh.Bbar, [0.6502706267001956, -0.2512377828558673]);
    closeList(discretize(sys, 0.25, 'bilinear').Bbar, [0.6334841628959276, -0.22624434389140266]);
  });
  it('rejects a step that is not positive', () => {
    expect(() => discretize(integrator, 0, 'zoh')).toThrow(/greater than 0/);
  });
});

describe('eigenvalues and stability', () => {
  it('reads triangular matrices off the diagonal and finds complex pairs', () => {
    expect(eigenvalues(EXAMPLES.chain.system.A).map((v) => v.re)).toEqual([-1, -1, -1]);
    const rot = eigenvalues(EXAMPLES.rotation.system.A);
    expect(rot.map((v) => v.re)).toEqual([-0.3, -0.3].map((v) => expect.closeTo(v, 12)));
    expect(rot.map((v) => v.im)).toEqual([2, -2].map((v) => expect.closeTo(v, 12)));
  });
  it('matches numpy.linalg.eigvals on a dense 4×4 matrix', () => {
    const values = eigenvalues([
      [1, 2, 0.5, 0],
      [-1, 0, 1, 0.3],
      [0.2, -0.5, -1, 2],
      [0, 0.4, -2, -0.5],
    ]);
    closeList(
      values.map((v) => v.re),
      [0.6118479430804894, 0.6118479430804894, -0.8618479430804898, -0.8618479430804898],
      9,
    );
    closeList(
      values.map((v) => v.im),
      [1.220271629910615, -1.220271629910615, 2.1870246755990634, -2.1870246755990634],
      9,
    );
  });
  it('classifies continuous and discrete systems', () => {
    expect(continuousStability(EXAMPLES.rotation.system.A).status).toBe('stable');
    expect(continuousStability(EXAMPLES.unstable.system.A).status).toBe('unstable');
    expect(continuousStability(COMPARE_EXAMPLES.integrator.system.A).status).toBe('marginal');
    // Forward Euler on rate −4 is stable only for Δ < 0.5.
    const sys = diagonalSystem([-4], [1], [1]);
    expect(discreteStability(discretize(sys, 0.49, 'euler').Abar).status).toBe('stable');
    expect(discreteStability(discretize(sys, 0.51, 'euler').Abar).status).toBe('unstable');
    expect(discreteStability(discretize(sys, 5, 'zoh').Abar).status).toBe('stable');
    expect(discreteStability(discretize(sys, 5, 'bilinear').Abar).status).toBe('stable');
  });
});

describe('recurrence, kernel and memory', () => {
  const half = { Abar: [[0.5]], Bbar: [1], C: [2], D: 0.5 };
  it('records each part of a step, checked by hand', () => {
    const { steps, y } = runSsm(half, [4, 0, 2]);
    expect(steps[2]).toMatchObject({
      before: [2],
      carried: [1],
      written: [2],
      after: [3],
      direct: 1,
      y: 7,
    });
    expect(y).toEqual([10, 4, 7]);
  });
  it('has kernel C Ā^l B̄ and an impulse response that includes D', () => {
    expect(kernel(half, 4)).toEqual([2, 1, 0.5, 0.25]);
    expect(impulseResponse(half, 3)).toEqual([2.5, 1, 0.5]);
    expect(runSsm(half, [1, 0, 0]).y).toEqual([2.5, 1, 0.5]);
  });
  it.each(Object.keys(EXAMPLES) as (keyof typeof EXAMPLES)[])(
    'gives the same output by recurrence and by causal convolution (%s)',
    (id) => {
      const rng = createRng(11);
      const xs = Array.from({ length: 12 }, () => rng.uniform(-2, 2));
      const d = discretize({ ...EXAMPLES[id].system, D: 0.7 }, 0.5, 'zoh');
      closeList(convolve(kernel(d, xs.length), d.D, xs), runSsm(d, xs).y, 9);
    },
  );
  it('splits the state into what remains of each past input', () => {
    const d = discretize(EXAMPLES.rotation.system, 0.5, 'zoh');
    const xs = INPUT_PATTERNS['two-pulses'].values;
    const trace = runSsm(d, xs);
    const parts = memoryAt(d, xs, 9);
    expect(parts).toHaveLength(10);
    [0, 1].forEach((n) =>
      expect(parts.reduce((s, p) => s + p.state[n]!, 0)).toBeCloseTo(trace.steps[9]!.after[n]!, 12),
    );
    expect(parts.reduce((s, p) => s + p.output, 0)).toBeCloseTo(trace.steps[9]!.stateOutput, 12);
  });
  it('stops and reports divergence instead of returning huge or non-finite values', () => {
    const trace = runSsm({ Abar: [[1000]], Bbar: [1], C: [1], D: 0 }, [1, 0, 0, 0, 0]);
    expect(trace.divergedAt).toBe(3);
    expect(trace.y).toEqual([1, 1000, 1e6]);
  });
});

describe('comparison with a fine-step solution', () => {
  const two = COMPARE_EXAMPLES['two-speeds'].system;
  it('finds the zero-order hold exact for a step input and the others not', () => {
    const r = compareDiscretizations(two, 0.25, 6, 'step');
    expect(r.methods.zoh.maxError).toBeLessThan(1e-9);
    expect(r.methods.euler.maxError).toBeCloseTo(0.3966802242428472, 8);
    expect(r.methods.bilinear.maxError).toBeCloseTo(0.03556911313173605, 8);
  });
  it('shows forward Euler diverging in oscillation while the others stay bounded', () => {
    const r = compareDiscretizations(two, 0.6, 6, 'step');
    expect(r.methods.euler.status).toBe('unstable');
    expect(r.methods.euler.radius).toBeCloseTo(1.4, 12);
    expect(r.methods.euler.maxError).toBeCloseTo(28.92309160298556, 6);
    expect(r.methods.zoh.maxError).toBeLessThan(1e-9);
  });
  it('shows that the zero-order hold has an error when the input is not held', () => {
    const r = compareDiscretizations(COMPARE_EXAMPLES.oscillator.system, 0.1, 6, 'sine');
    // Against scipy solve_ivp at tight tolerance.
    expect(r.methods.zoh.maxError).toBeCloseTo(0.1716328800316634, 6);
    expect(r.methods.euler.maxError).toBeCloseTo(1.6095881205761127, 6);
    expect(r.methods.bilinear.maxError).toBeCloseTo(0.19781194138082975, 6);
  });
  it('has errors that fall with the step: first order for Euler, second for bilinear', () => {
    const [coarse, fine] = errorVsStep(two, 'step', 6, [0.02, 0.01]);
    expect(coarse!.error.euler / fine!.error.euler).toBeCloseTo(2, 1);
    expect(coarse!.error.bilinear / fine!.error.bilinear).toBeCloseTo(4, 1);
  });
});

describe('state space duality', () => {
  const fixed: DualityInput = {
    a: [0.9, 0.5, 0.8, 0.25, 0.6],
    B: [
      [1, 0, 2],
      [0, 1, -1],
      [1, 1, 0],
      [-1, 2, 1],
      [0.5, 0, 1],
    ],
    C: [
      [1, 1, 0],
      [2, 0, 1],
      [0, -1, 1],
      [1, 0.5, 0],
      [1, 2, -1],
    ],
    x: [1, -2, 0.5, 3, 1],
  };
  const numpy = [1.0, 4.0, 3.5, 0.0875, 2.545];

  it('builds L from the products a_{j+1} … a_i', () => {
    closeMatrix(decayMatrix([0.9, 0.5, 0.8]), [
      [1, 0, 0],
      [0.5, 1, 0],
      [0.4, 0.8, 1],
    ]);
  });
  it('gives NumPy’s output by recurrence and by matrix', () => {
    closeList(ssdRecurrence(fixed).y, numpy);
    closeList(ssdMatrix(fixed).y, numpy);
    expect(ssdMatrix(fixed).M[3]![0]).toBeCloseTo(0.1, 12);
  });
  it.each(['constant', 'varying'])('agrees to 1e-12 on random inputs with %s a', (kind) => {
    const rng = createRng(29);
    for (let trial = 0; trial < 50; trial++) {
      const T = 1 + rng.int(24);
      const N = 1 + rng.int(4);
      const shared = rng.next();
      const rows = () =>
        Array.from({ length: T }, () => Array.from({ length: N }, () => rng.normal()));
      const input = {
        a: Array.from({ length: T }, () => (kind === 'constant' ? shared : rng.next())),
        B: rows(),
        C: rows(),
        x: Array.from({ length: T }, () => rng.normal()),
      };
      const linear = ssdRecurrence(input).y;
      ssdMatrix(input).y.forEach((v, i) => expect(Math.abs(v - linear[i]!)).toBeLessThan(1e-12));
    }
  });
  it('is masked linear attention when a = 1', () => {
    const { M, scores, y } = ssdMatrix({ ...fixed, a: [1, 1, 1, 1, 1] });
    M.forEach((row, i) => row.forEach((v, j) => expect(v).toBe(j <= i ? scores[i]![j] : 0)));
    closeList(ssdRecurrence({ ...fixed, a: [1, 1, 1, 1, 1] }).y, y);
  });
  it('breaks one entry into its decay factors and its dot product', () => {
    const e = entryBreakdown(fixed, 3, 0);
    expect(e.factors).toEqual([0.5, 0.8, 0.25]);
    expect(e.decay).toBeCloseTo(0.1, 14);
    expect(e.terms).toEqual([1, 0, 0]);
    expect(e.value).toBeCloseTo(ssdMatrix(fixed).M[3]![0]!, 14);
    expect(entryBreakdown(fixed, 0, 3)).toMatchObject({ causal: false, value: 0 });
    expect(entryBreakdown(fixed, 2, 2)).toMatchObject({ factors: [], decay: 1 });
  });
  it('differs from causal softmax attention, whose rows sum to 1', () => {
    const attention = causalSoftmaxAttention(fixed);
    closeList(
      attention.y,
      [1.0, 0.8415628277245994, 0.6972182521734, 0.508317798829752, 0.14894105439266728],
    );
    attention.weights.forEach((row, i) => {
      expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12);
      row.forEach((w, j) => expect(j > i ? w === 0 : w > 0).toBe(true));
    });
  });
});
