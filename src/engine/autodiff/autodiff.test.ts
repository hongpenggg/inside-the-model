import { describe, expect, it } from 'vitest';
import { numericalGradient } from '../calculus';
import {
  add,
  backward,
  exp,
  log,
  mul,
  pow,
  relu,
  scale,
  sigmoid,
  sub,
  tanh,
  topologicalOrder,
  value,
  Value,
} from './value';

type Build = (v: Value[]) => Value;

const check = (build: Build, at: number[]) => {
  const leaves = at.map((x, i) => value(x, `x${i}`));
  backward(build(leaves));
  const numeric = numericalGradient((p) => build(p.map((x) => value(x))).data, at);
  leaves.forEach((leaf, i) => expect(leaf.grad).toBeCloseTo(numeric[i]!, 7));
};

describe('reverse-mode autodiff', () => {
  it('differentiates a neuron by hand-checkable steps', () => {
    const [w, x, b, y] = [0.5, 2, -1, 1].map((v) => value(v));
    const z = add(mul(w!, x!), b!);
    const e = sub(z, y!);
    const L = scale(pow(e, 2), 0.5);
    expect(L.data).toBeCloseTo(0.5, 12);
    const steps = backward(L);
    // z = 0, e = -1, so dL/de = -1, dL/dw = -1 * x = -2 and dL/db = -1.
    expect([w!.grad, x!.grad, b!.grad, y!.grad]).toEqual([-2, -0.5, -1, 1]);
    for (const s of steps) expect(s.contribution).toBe(s.upstream * s.local);
    expect(steps[0]).toMatchObject({ node: L, upstream: 1, local: 0.5 });
  });

  it('matches finite differences on several expressions', () => {
    check(([a, b]) => mul(tanh(a!), sigmoid(b!)), [0.3, -1.2]);
    check(([a, b]) => log(add(exp(a!), pow(b!, 2))), [0.7, 1.4]);
    check(([a, b]) => pow(sub(relu(a!), b!), 3), [2, 0.5]);
    check(([a, b]) => scale(add(relu(a!), mul(a!, b!)), -2), [-1, 3]);
  });

  it('adds up the gradient of a value used more than once', () => {
    const a = value(3);
    const doubled = add(a, a);
    const steps = backward(mul(doubled, a));
    expect(a.grad).toBe(12); // d(2a^2)/da = 4a
    expect(steps.filter((s) => s.parent === a).map((s) => s.contribution)).toEqual([6, 3, 3]);
    check(([x, y]) => add(mul(x!, y!), tanh(mul(x!, x!))), [0.4, 2]);
  });

  it('does not double-count when called twice', () => {
    const a = value(2);
    const out = mul(a, a);
    backward(out);
    backward(out);
    expect(a.grad).toBe(4);
  });

  it('orders parents before children and handles long chains', () => {
    let v = value(1);
    for (let i = 0; i < 20_000; i++) v = add(v, value(1));
    const order = topologicalOrder(v);
    expect(order).toHaveLength(40_001);
    expect(order.at(-1)).toBe(v);
  });

  it('detects a cycle', () => {
    const a = value(1);
    const b = add(a, value(2));
    (a as unknown as { parents: Value[] }).parents = [b];
    expect(() => topologicalOrder(b)).toThrow(/cycle/);
  });

  it('refuses values outside a domain', () => {
    expect(() => log(value(0))).toThrow(/positive/);
    expect(() => exp(value(1e4))).toThrow(/finite/);
    expect(() => pow(value(0), 0.5)).toThrow(/finite/);
  });
});
