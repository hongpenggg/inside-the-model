/** The small systems shown in the labs. Every value is chosen by hand; none of them is trained. */
import { diagonalSystem, type ContinuousSystem } from './system';

export type ExampleId = 'two-speeds' | 'rotation' | 'chain' | 'four-speeds' | 'unstable';

export const EXAMPLES: Record<
  ExampleId,
  { label: string; note: string; system: ContinuousSystem }
> = {
  'two-speeds': {
    label: 'Two decay speeds (2 states)',
    note: 'Diagonal A: h1 fades slowly and h2 fades quickly.',
    system: diagonalSystem([-0.2, -2], [1, 1], [1, 1]),
  },
  rotation: {
    label: 'Damped rotation (2 states)',
    note: 'A mixes the two components, so what is stored swings from one to the other while fading.',
    system: {
      A: [
        [-0.3, 2],
        [-2, -0.3],
      ],
      B: [1, 0],
      C: [1, 0],
      D: 0,
    },
  },
  chain: {
    label: 'Chain (3 states)',
    note: 'The input enters h1, which feeds h2, which feeds h3. The output reads h3, so it reacts late.',
    system: {
      A: [
        [-1, 0, 0],
        [1, -1, 0],
        [0, 1, -1],
      ],
      B: [1, 0, 0],
      C: [0, 0, 1],
      D: 0,
    },
  },
  'four-speeds': {
    label: 'Four decay speeds (4 states)',
    note: 'Diagonal A with a different fading speed in every component.',
    system: diagonalSystem([-0.1, -0.5, -1.5, -4], [1, 1, 1, 1], [0.25, 0.25, 0.25, 0.25]),
  },
  unstable: {
    label: 'Unstable (2 states)',
    note: 'One rate of A is positive, so that component grows at every step.',
    system: diagonalSystem([0.5, -1], [1, 1], [1, 1]),
  },
};

export type CompareId = 'two-speeds' | 'oscillator' | 'integrator';

export const COMPARE_EXAMPLES: Record<CompareId, { label: string; system: ContinuousSystem }> = {
  'two-speeds': {
    label: 'Two decays, rates −1 and −4',
    system: diagonalSystem([-1, -4], [1, 4], [1, 1]),
  },
  oscillator: {
    label: 'Damped oscillation',
    system: {
      A: [
        [-0.4, 3],
        [-3, -0.4],
      ],
      B: [3, 0],
      C: [1, 0],
      D: 0,
    },
  },
  integrator: {
    label: 'Singular A (position and velocity)',
    system: {
      A: [
        [0, 1],
        [0, -1],
      ],
      B: [0, 1],
      C: [1, 0],
      D: 0,
    },
  },
};

export type PatternId = 'impulse' | 'step' | 'two-pulses' | 'oscillation';

export const SEQUENCE_LENGTH = 12;

export const INPUT_PATTERNS: Record<PatternId, { label: string; values: number[] }> = {
  impulse: { label: 'Impulse', values: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  step: { label: 'Step', values: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] },
  'two-pulses': { label: 'Two pulses', values: [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0] },
  oscillation: { label: 'Oscillation', values: [0, 1, 1.4, 1, 0, -1, -1.4, -1, 0, 1, 1.4, 1] },
};
