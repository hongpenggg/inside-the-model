import { describe, expect, it } from 'vitest';
import { causalMask, decodeWithCache, initAttention, multiHeadAttention } from '../attention';
import type { Matrix } from '../linear-algebra';
import { at, createRng, range, sigmoid, softmax, softplus } from '../core';
import {
  DEFAULT_MAMBA_CONFIG,
  initMambaParams,
  initMambaState,
  mambaForward,
  mambaParameterCount,
  mambaStep,
} from '../mamba';
import {
  assumptions,
  autoDtRank,
  crossoverLength,
  heldInTraining,
  keptAtInference,
  lastTokenWork,
  logLengths,
  mambaTokenParts,
  mambaWork,
  parameterCounts,
  scalingExponent,
  sideBySide,
  totals,
  transformerWork,
  type Dimensions,
} from '.';

const toy: Dimensions = {
  length: 3,
  batch: 1,
  dModel: 4,
  heads: 2,
  dFF: 16,
  dState: 4,
  expand: 2,
  dConv: 4,
  dtRank: 1,
  mambaBlocks: 2,
  bytesPerNumber: 2,
};
const paper: Dimensions = {
  ...toy,
  length: 1024,
  dModel: 256,
  heads: 8,
  dFF: 1024,
  dState: 16,
  dtRank: 16,
};

/** A dense layer that counts each multiply-add it performs. */
function counter() {
  const state = { count: 0 };
  const dot = (a: readonly number[], b: (i: number) => number) =>
    a.reduce((s, v, i) => {
      state.count++;
      return s + v * b(i);
    }, 0);
  /** x [out, in] weight, one row. */
  const linear = (row: readonly number[], weight: Matrix) =>
    weight.map((w) => dot(w, (i) => at(row, i)));
  return { state, dot, linear };
}

describe('counts by hand', () => {
  it('counts one Transformer layer for L = 3, d = 4, d_ff = 16', () => {
    // projections 4·3·16 = 192, FFN 2·3·4·16 = 384; scores 2·9·4 = 72 dense, 3·4·4 = 48 causal.
    expect(transformerWork(toy, 'training').total).toBe(192 + 72 + 384);
    expect(transformerWork(toy, 'inference').total).toBe(192 + 48 + 384);
  });

  it('counts one Mamba block per token', () => {
    // 64 + 32 + 72 + 8 + 160 + 16 + 32
    expect(mambaTokenParts(toy).reduce((s, p) => s + p.count, 0)).toBe(384);
    expect(mambaWork(toy).total).toBe(384 * 3 * 2);
    expect(lastTokenWork(toy)).toEqual({ transformer: 3 * 16 + 2 * 3 * 4 + 16 + 128, mamba: 768 });
  });

  it('counts what generation keeps', () => {
    const { transformer, mamba } = keptAtInference(toy);
    expect(transformer.numbers).toBe(2 * 3 * 4);
    expect(mamba.numbers).toBe(2 * (8 * 4 + 8 * 4));
    expect(mamba.bytes).toBe(256);
    expect(keptAtInference({ ...toy, length: 1000 }).mamba.numbers).toBe(128);
    expect(keptAtInference({ ...toy, batch: 5 }).transformer.numbers).toBe(120);
  });

  it('matches the engine parameter counts, 264 per toy block', () => {
    const block = mambaParameterCount(initMambaParams(DEFAULT_MAMBA_CONFIG, 1)).total;
    expect(block).toBe(264);
    expect(parameterCounts(toy)).toEqual({ transformer: 64 + 148, mamba: 528 });
  });

  it('two Mamba blocks come near one Transformer layer in parameters when E = 2 and d_ff = 4d', () => {
    // Gu and Dao, section 3.4: 12 d² on both sides, leaving out the smaller terms.
    const d = { ...paper, dModel: 2048, dFF: 8192, dtRank: autoDtRank(2048) };
    const p = parameterCounts(d);
    expect(p.transformer / (12 * d.dModel ** 2)).toBeCloseTo(1, 2);
    expect(p.mamba / (12 * d.dModel ** 2)).toBeGreaterThan(1);
    expect(p.mamba / p.transformer).toBeLessThan(1.1);
  });

  it('adds up the intermediates of a training pass', () => {
    const all = heldInTraining(toy, true);
    const some = heldInTraining(toy, false);
    // scores 2·9 = 18; states 2·3·8·4 = 192, convolved input 2·3·8 = 48.
    expect(all.transformer.numbers - some.transformer.numbers).toBe(18);
    expect(all.mamba.numbers - some.mamba.numbers).toBe(240);
    expect(some.transformer.numbers).toBe(36 + 12 + 12 + 48 + 12);
  });
});

describe('counts against instrumented runs', () => {
  const rng = createRng(3);
  const L = 5;
  const d = { ...toy, length: L, dModel: 6, heads: 3, dFF: 24, dState: 3, dtRank: 2, dConv: 3 };
  const x = range(L).map(() => range(d.dModel).map(() => rng.normal()));

  it('matches the counters inside decodeWithCache, token by token', () => {
    const steps = decodeWithCache(x, initAttention(d.dModel, 1), d.heads);
    const ffn = 2 * d.dModel * d.dFF;
    expect(steps.reduce((s, t) => s + t.count.total + ffn, 0)).toBe(
      transformerWork(d, 'inference').total,
    );
    expect(at(steps, L - 1).count.total + ffn).toBe(lastTokenWork(d).transformer);
    expect(2 * d.dModel * L).toBe(keptAtInference(d).transformer.numbers);
    expect(at(steps, L - 1).keys.flat().length * 2).toBe(keptAtInference(d).transformer.numbers);
  });

  it('matches a counted copy of whole-sequence attention and FFN', () => {
    const params = initAttention(d.dModel, 1);
    const { state, dot } = counter();
    const times = (rows: Matrix, w: Matrix) =>
      rows.map((r) => range(at(w, 0).length).map((j) => dot(r, (i) => at(at(w, i), j))));
    const [q, k, v] = [times(x, params.wq), times(x, params.wk), times(x, params.wv)];
    const width = d.dModel / d.heads;
    const concat = range(L).map((): number[] => []);
    for (let h = 0; h < d.heads; h++) {
      const cols = (m: Matrix) => m.map((r) => r.slice(h * width, (h + 1) * width));
      const [qh, kh, vh] = [cols(q), cols(k), cols(v)];
      qh.forEach((row, i) => {
        const scores = kh.map((key) => dot(row, (c) => at(key, c)) / Math.sqrt(width));
        const weights = softmax(scores.map((s, j) => (j <= i ? s : -Infinity)));
        at(concat, i).push(...range(width).map((c) => dot(weights, (j) => at(at(vh, j), c))));
      });
    }
    const out = times(concat, params.wo);
    const engine = multiHeadAttention(x, params, d.heads, { mask: causalMask(L) });
    out.forEach((r, i) =>
      r.forEach((n, j) => expect(n).toBeCloseTo(at(at(engine.output, i), j), 12)),
    );
    const ffn = 2 * L * d.dModel * d.dFF;
    expect(state.count + ffn).toBe(transformerWork(d, 'training').total);
  });

  it('matches a counted copy of the Mamba block that reproduces mambaStep', () => {
    const p = initMambaParams({ ...DEFAULT_MAMBA_CONFIG, ...d, dtRank: d.dtRank }, 9);
    const { state, dot, linear } = counter();
    const mul = (a: number, b: number) => {
      state.count++;
      return a * b;
    };
    const D = d.expand * d.dModel;
    let window = range(d.dConv).map(() => new Array<number>(D).fill(0));
    let h = range(D).map(() => new Array<number>(d.dState).fill(0));
    let engineState = initMambaState(p);
    for (const token of x) {
      const xz = linear(token, p.inProj);
      window = [...window.slice(1), xz.slice(0, D)];
      const u = range(D).map((c) => {
        const v = dot(at(p.convWeight, c), (k) => at(at(window, k), c)) + at(p.convBias, c);
        return v * sigmoid(v);
      });
      const xDbl = linear(u, p.xProj);
      const delta = linear(xDbl.slice(0, d.dtRank), p.dtProjWeight).map((v, c) =>
        softplus(v + at(p.dtProjBias, c)),
      );
      const B = xDbl.slice(d.dtRank, d.dtRank + d.dState);
      const C = xDbl.slice(d.dtRank + d.dState);
      h = h.map((row, c) =>
        row.map((old, n) => {
          const a = -Math.exp(at(at(p.aLog, c), n));
          return (
            mul(Math.exp(mul(at(delta, c), a)), old) + mul(mul(at(delta, c), at(B, n)), at(u, c))
          );
        }),
      );
      const gated = range(D).map((c) => {
        const read = at(h, c).reduce((s, v, n) => s + mul(at(C, n), v), 0);
        const y = read + mul(at(p.D, c), at(u, c));
        const z = at(xz, D + c);
        return mul(y, z * sigmoid(z));
      });
      const y = linear(gated, p.outProj);
      const engine = mambaStep(p, token, engineState);
      engineState = engine.state;
      y.forEach((v, j) => expect(v).toBeCloseTo(at(engine.y, j), 12));
    }
    expect(state.count).toBe(mambaWork({ ...d, mambaBlocks: 1 }).total);
    expect(engineState.ssm.flat().length + engineState.conv.flat().length).toBe(
      keptAtInference({ ...d, mambaBlocks: 1 }).mamba.numbers,
    );
    // The block form does the same arithmetic as the token-by-token form.
    expect(mambaForward(p, x).y).toHaveLength(L);
  });
});

describe('cross-check with an independent NumPy script', () => {
  it('gives the same counts at L = 1024, d = 256', () => {
    expect(totals(paper, 'inference', 'work')).toEqual({
      transformer: 1_074_003_968,
      mamba: 962_592_768,
    });
    expect(transformerWork(paper, 'training').total).toBe(1_342_177_280);
    expect(keptAtInference(paper).transformer.numbers).toBe(524_288);
    expect(keptAtInference(paper).mamba.numbers).toBe(20_480);
    expect(crossoverLength(paper, 'inference', 'work')).toBe(600);
    expect(crossoverLength(paper, 'training', 'work')).toBe(301);
    expect(parameterCounts(paper)).toEqual({ transformer: 787_712, mamba: 875_520 });
  });
});

describe('how the counts grow', () => {
  const at_ =
    (mode: 'inference' | 'training', metric: 'work' | 'memory', who: 'transformer' | 'mamba') =>
    (length: number) =>
      totals({ ...paper, length }, mode, metric, true)[who];

  it('has the expected exponents in L', () => {
    for (const mode of ['inference', 'training'] as const) {
      expect(scalingExponent(at_(mode, 'work', 'mamba'), 1000, 1_000_000)).toBeCloseTo(1, 10);
      expect(scalingExponent(at_(mode, 'work', 'transformer'), 1e5, 1e6)).toBeCloseTo(2, 1);
      // Short sequences: the linear terms dominate.
      expect(scalingExponent(at_(mode, 'work', 'transformer'), 1, 4)).toBeLessThan(1.05);
    }
    expect(scalingExponent(at_('inference', 'memory', 'transformer'), 10, 1000)).toBeCloseTo(1, 10);
    expect(scalingExponent(at_('inference', 'memory', 'mamba'), 10, 1000)).toBeCloseTo(0, 10);
    expect(scalingExponent(at_('training', 'memory', 'transformer'), 1e5, 1e6)).toBeCloseTo(2, 1);
  });

  it('finds the length where the Transformer count becomes the larger one', () => {
    for (const mode of ['inference', 'training'] as const)
      for (const metric of ['work', 'memory'] as const) {
        const L = crossoverLength(paper, mode, metric);
        if (L === null) continue;
        const t = totals({ ...paper, length: L }, mode, metric);
        expect(t.transformer).toBeGreaterThan(t.mamba);
        if (L > 1) {
          const before = totals({ ...paper, length: L - 1 }, mode, metric);
          expect(before.transformer).toBeLessThanOrEqual(before.mamba);
        }
      }
    // Cache 2·L·256 against a state of 2 blocks · 512 · (16 + 4) = 20480 numbers.
    expect(crossoverLength(paper, 'inference', 'memory')).toBe(41);
    // With one block the Mamba count per token is below even the Transformer's first token.
    expect(crossoverLength({ ...paper, mambaBlocks: 1 }, 'inference', 'work')).toBe(1);
    // Without the recomputed tensors both grow linearly and no crossover need exist.
    expect(crossoverLength({ ...paper, dState: 4096 }, 'training', 'memory')).toBeNull();
  });

  it('gives whole, increasing lengths for a logarithmic axis', () => {
    const xs = logLengths(65536);
    expect(xs[0]).toBe(1);
    expect(xs.at(-1)).toBe(65536);
    expect(xs.every((v, i) => Number.isInteger(v) && (i === 0 || v > at(xs, i - 1)))).toBe(true);
  });

  it('refuses a width that the heads cannot share, and lists its assumptions', () => {
    expect(() => transformerWork({ ...toy, heads: 3 }, 'training')).toThrow(/split evenly/);
    expect(assumptions(paper, 'inference', false).join(' ')).toContain('key-value cache');
    expect(assumptions(paper, 'training', false).join(' ')).toContain('FlashAttention');
  });
});

describe('the two architectures side by side', () => {
  const input = {
    tokens: 'the cat sat on the mat'.split(' '),
    dModel: 4,
    heads: 2,
    dState: 4,
    seed: 42,
  };

  it('grows the cache by one row per token and keeps the state the same size', () => {
    const r = sideBySide(input);
    expect(r.transformer.map((s) => s.stored)).toEqual([8, 16, 24, 32, 40, 48]);
    expect(r.mamba.map((s) => s.stored)).toEqual([64, 64, 64, 64, 64, 64]);
    expect(r.x[0]).toEqual(r.x[4]);
  });

  it('gives the same outputs token by token as all at once', () => {
    const r = sideBySide(input);
    r.transformer.forEach((s, i) =>
      s.output.forEach((v, j) =>
        expect(v).toBeCloseTo(at(at(r.training.transformerOutput, i), j), 10),
      ),
    );
    r.mamba.forEach((s, i) =>
      s.result.y.forEach((v, j) => expect(v).toBeCloseTo(at(at(r.training.mamba.y, i), j), 10)),
    );
    expect(at(r.training.tree.states, 5)).toBeCloseTo(
      at(at(r.training.mamba.scan.finalState, 0), 0),
      10,
    );
    expect(r.training.tree.depth).toBe(3);
  });

  it('refuses empty and over-long sequences', () => {
    expect(() => sideBySide({ ...input, tokens: [] })).toThrow(/at least one/);
    expect(() => sideBySide({ ...input, tokens: range(13).map(String) })).toThrow(/at most 12/);
  });
});
