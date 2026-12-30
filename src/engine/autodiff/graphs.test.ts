import { describe, expect, it } from 'vitest';
import { numericalGradient } from '../calculus';
import { graphActivations, graphKinds, gradientStep, lossGraph } from './graphs';
import { backward } from './value';

const p = { w: 0.5, x: 2, b: -0.5, y: 1, activation: 'tanh' } as const;

describe('loss graphs', () => {
  it('computes the neuron by hand', () => {
    const { loss, nodes } = lossGraph('neuron', p);
    // z = 0.5, a = tanh(0.5), L = (a - 1)^2 / 2.
    expect(nodes.z?.data).toBe(0.5);
    expect(loss.data).toBeCloseTo(0.5 * (Math.tanh(0.5) - 1) ** 2, 14);
    backward(loss);
    const delta = (Math.tanh(0.5) - 1) * (1 - Math.tanh(0.5) ** 2);
    expect(nodes.b?.grad).toBeCloseTo(delta, 14);
    expect(nodes.w?.grad).toBeCloseTo(2 * delta, 14);
  });

  it('adds both paths through the shared weight', () => {
    const { loss, nodes } = lossGraph('shared', p);
    const steps = backward(loss);
    const toW = steps.filter((s) => s.parent === nodes.w);
    expect(toW).toHaveLength(2);
    expect(nodes.w?.grad).toBeCloseTo(toW[0]!.contribution + toW[1]!.contribution, 14);
  });

  it('matches finite differences for every graph and activation', () => {
    for (const kind of graphKinds)
      for (const activation of graphActivations) {
        const { loss, nodes } = lossGraph(kind, { ...p, w: 0.8, activation });
        backward(loss);
        const [dw, db] = numericalGradient(
          ([w = 0, b = 0]) => lossGraph(kind, { ...p, activation, w, b }).loss.data,
          [0.8, p.b],
        );
        expect(nodes.w?.grad).toBeCloseTo(dw!, 8);
        expect(nodes.b?.grad).toBeCloseTo(db!, 8);
      }
  });

  it('takes a step downhill', () => {
    const r = gradientStep('neuron', p, 0.5);
    expect(r.w).toBeCloseTo(p.w - 0.5 * r.gradW, 14);
    expect(r.lossAfter).toBeLessThan(r.lossBefore);
  });
});
