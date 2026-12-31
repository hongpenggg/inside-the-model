/**
 * Activation functions with their derivatives.
 *
 * Convention at the kink: ReLU and leaky ReLU are not differentiable at 0. This module uses the
 * left-hand slope there (0 for ReLU, the leak slope for leaky ReLU), as PyTorch does.
 */
import { sigmoid } from '../core/numeric';
import { assert } from '../core/validation';
import { erfc } from './erf';

export * from './erf';

export const activationIds = [
  'sigmoid',
  'tanh',
  'relu',
  'leaky-relu',
  'gelu',
  'gelu-tanh',
  'silu',
  'identity',
] as const;
export type ActivationId = (typeof activationIds)[number];

export const DEFAULT_LEAKY_SLOPE = 0.01;

export interface Activation {
  id: ActivationId;
  label: string;
  latex: string;
  derivativeLatex: string;
  /** Where the slope dies and what that does to learning. */
  note: string;
  f(x: number): number;
  derivative(x: number): number;
}

const normalCdf = (x: number) => 0.5 * erfc(-x / Math.SQRT2);
const normalPdf = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);

const GELU_C = Math.sqrt(2 / Math.PI);
const geluArgument = (x: number) => GELU_C * (x + 0.044715 * x * x * x);

type Definition = Omit<Activation, 'id'>;

const fixed: Record<Exclude<ActivationId, 'leaky-relu'>, Definition> = {
  sigmoid: {
    label: 'Sigmoid',
    latex: '\\sigma(z) = \\frac{1}{1 + e^{-z}}',
    derivativeLatex: "\\sigma'(z) = \\sigma(z)\\,(1 - \\sigma(z))",
    note: 'Saturates on both sides. The slope is never above 0.25 and is almost 0 once |z| is large, so little gradient gets through.',
    f: sigmoid,
    derivative: (x) => sigmoid(x) * sigmoid(-x),
  },
  tanh: {
    label: 'Tanh',
    latex: '\\tanh(z) = \\frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}',
    derivativeLatex: "\\tanh'(z) = 1 - \\tanh^2(z)",
    note: 'Saturates on both sides like sigmoid, but the output is centred on 0 and the slope reaches 1 at the origin.',
    f: Math.tanh,
    derivative: (x) => 1 / Math.cosh(x) ** 2,
  },
  relu: {
    label: 'ReLU',
    latex: '\\mathrm{ReLU}(z) = \\max(0, z)',
    derivativeLatex: "\\mathrm{ReLU}'(z) = \\begin{cases}1 & z > 0\\\\ 0 & z \\le 0\\end{cases}",
    note: 'No saturation for positive inputs. For negative inputs the slope is exactly 0: a neuron that is negative for every example stops learning (a dead ReLU).',
    f: (x) => Math.max(0, x),
    derivative: (x) => (x > 0 ? 1 : 0),
  },
  gelu: {
    label: 'GELU (exact, erf)',
    latex:
      '\\mathrm{GELU}(z) = z\\,\\Phi(z) = \\frac{z}{2}\\left(1 + \\mathrm{erf}\\frac{z}{\\sqrt{2}}\\right)',
    derivativeLatex: "\\mathrm{GELU}'(z) = \\Phi(z) + z\\,\\varphi(z)",
    note: 'A smooth relative of ReLU. It dips slightly below 0 for negative inputs and its slope fades to 0 only far to the left.',
    f: (x) => x * normalCdf(x),
    derivative: (x) => normalCdf(x) + x * normalPdf(x),
  },
  'gelu-tanh': {
    label: 'GELU (tanh approximation)',
    latex:
      '\\frac{z}{2}\\left(1 + \\tanh\\left[\\sqrt{2/\\pi}\\,(z + 0.044715 z^3)\\right]\\right)',
    derivativeLatex:
      '\\frac{1 + \\tanh u}{2} + \\frac{z}{2}(1 - \\tanh^2 u)\\sqrt{2/\\pi}\\,(1 + 0.134145 z^2)',
    note: 'A cheaper formula that stays within 0.001 of the exact GELU. Models trained with one form should be run with the same one.',
    f: (x) => 0.5 * x * (1 + Math.tanh(geluArgument(x))),
    derivative: (x) => {
      const u = geluArgument(x);
      const sech2 = 1 / Math.cosh(u) ** 2;
      const slope = sech2 === 0 ? 0 : 0.5 * x * sech2 * GELU_C * (1 + 3 * 0.044715 * x * x);
      return 0.5 * (1 + Math.tanh(u)) + slope;
    },
  },
  silu: {
    label: 'SiLU (swish)',
    latex: '\\mathrm{SiLU}(z) = z\\,\\sigma(z)',
    derivativeLatex: "\\mathrm{SiLU}'(z) = \\sigma(z) + z\\,\\sigma(z)\\,(1 - \\sigma(z))",
    note: 'Smooth, unbounded above and slightly negative for negative inputs. The slope fades to 0 only far to the left.',
    f: (x) => x * sigmoid(x),
    derivative: (x) => sigmoid(x) + x * sigmoid(x) * sigmoid(-x),
  },
  identity: {
    label: 'Identity (none)',
    latex: 'a = z',
    derivativeLatex: "a' = 1",
    note: 'No nonlinearity. Any stack of identity layers computes a single linear map, so depth adds nothing.',
    f: (x) => x,
    derivative: () => 1,
  },
};

function leakyRelu(slope: number): Definition {
  return {
    label: 'Leaky ReLU',
    latex: `\\mathrm{LeakyReLU}(z) = \\max(z,\\, ${slope} z)`,
    derivativeLatex: `\\mathrm{LeakyReLU}'(z) = \\begin{cases}1 & z > 0\\\\ ${slope} & z \\le 0\\end{cases}`,
    note: 'A ReLU with a small slope for negative inputs, so some gradient always gets through and neurons cannot die completely.',
    f: (x) => (x > 0 ? x : slope * x),
    derivative: (x) => (x > 0 ? 1 : slope),
  };
}

/** `slope` applies only to leaky ReLU. */
export function getActivation(
  id: ActivationId,
  { slope = DEFAULT_LEAKY_SLOPE }: { slope?: number } = {},
): Activation {
  assert(activationIds.includes(id), `There is no activation called "${id}".`);
  if (id !== 'leaky-relu') return { id, ...fixed[id] };
  assert(
    Number.isFinite(slope) && slope >= 0 && slope < 1,
    `The leaky ReLU slope must be from 0 up to 1 (got ${slope}).`,
  );
  return { id, ...leakyRelu(slope) };
}

export const activations: Activation[] = activationIds.map((id) => getActivation(id));

/** The factor a gradient is multiplied by on passing through `layers` activations with this slope. */
export const compoundSlope = (slope: number, layers: number) => slope ** layers;
