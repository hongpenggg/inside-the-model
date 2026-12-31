import { describe, expect, it } from 'vitest';
import { centralDifference } from '../calculus';
import { erf, erfc } from './erf';
import { activationIds, getActivation } from './index';

describe('erf', () => {
  // Values from Python's math.erf and math.erfc.
  it.each([
    [0, 0],
    [0.3, 0.3286267594591274],
    [1, 0.8427007929497149],
    [2.4999, 0.9995928300996666],
    [2.6, 0.9997639655834707],
    [-2, -0.9953222650189527],
    [-6, -1],
  ])('erf(%f)', (x, expected) => expect(erf(x)).toBeCloseTo(expected, 14));

  it('keeps relative precision in the tail', () => {
    expect(erfc(4) / 1.541725790028002e-8).toBeCloseTo(1, 12);
  });
});

describe('activations', () => {
  // Values computed independently with Python: [z, f(z), f'(z)].
  it.each([
    ['sigmoid', -1, 0.2689414213699951, 0.19661193324148185],
    ['tanh', 2, 0.9640275800758169, 0.07065082485316443],
    ['gelu', -1, -0.15865525393145707, -0.08331547058768629],
    ['gelu', 2, 1.9544997361036416, 1.085231801078197],
    ['gelu-tanh', -1, -0.15880800939172324, null],
    ['gelu-tanh', 1, 0.8411919906082768, null],
    ['silu', 1, 0.7310585786300049, 0.9276705118714867],
    ['relu', -3, 0, 0],
    ['relu', 3, 3, 1],
    ['leaky-relu', -3, -0.03, 0.01],
    ['identity', -3, -3, 1],
  ] as const)('%s at %f', (id, z, f, d) => {
    const phi = getActivation(id);
    expect(phi.f(z)).toBeCloseTo(f, 12);
    if (d !== null) expect(phi.derivative(z)).toBeCloseTo(d, 12);
  });

  it('has derivatives that match finite differences away from the kink', () => {
    for (const id of activationIds)
      for (const z of [-5, -2.3, -0.7, 0.4, 1.9, 6]) {
        const phi = getActivation(id);
        expect(phi.derivative(z), `${id} at ${z}`).toBeCloseTo(
          centralDifference(phi.f, z, 1e-5),
          7,
        );
      }
  });

  it('uses the left slope at 0 and accepts another leak slope', () => {
    expect(getActivation('relu').derivative(0)).toBe(0);
    expect(getActivation('leaky-relu').derivative(0)).toBe(0.01);
    expect(getActivation('leaky-relu', { slope: 0.2 }).f(-5)).toBeCloseTo(-1, 12);
    expect(() => getActivation('leaky-relu', { slope: 1.5 })).toThrow(/slope/);
  });

  it('stays finite for large inputs', () => {
    for (const id of activationIds)
      for (const z of [-1000, 1000]) {
        const phi = getActivation(id);
        expect(Number.isFinite(phi.f(z)), id).toBe(true);
        expect(Number.isFinite(phi.derivative(z)), id).toBe(true);
      }
  });

  it('keeps the tanh form of GELU within 0.001 of the exact one', () => {
    for (let z = -6; z <= 6; z += 0.05)
      expect(Math.abs(getActivation('gelu').f(z) - getActivation('gelu-tanh').f(z))).toBeLessThan(
        0.001,
      );
  });
});
