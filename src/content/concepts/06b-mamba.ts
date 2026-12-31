import type { Concept } from '../types';

const c = (
  slug: string,
  title: string,
  definition: string,
  prerequisites: string[],
  related: string[],
  topics: string[],
): Concept => ({
  slug,
  title,
  definition,
  group: 'State-space models',
  prerequisites,
  related,
  topics,
});

export const concepts: Concept[] = [
  c(
    'selective-state-space',
    'Selective state-space model',
    'A state-space model whose step size $\\Delta$, input map $B$ and readout $C$ are computed from the input, so that what is kept, written and read can differ at every position. The paper calls it S6.',
    ['state-space-model', 'discretization'],
    ['selective-scan', 'step-size-delta', 'mamba'],
    ['selective-state-space-models'],
  ),
  c(
    'selective-scan',
    'Selective scan',
    'The recurrence $h_t = e^{\\Delta_t A} h_{t-1} + \\Delta_t B_t u_t$, $y_t = C_t h_t + D u_t$, run along a sequence with a diagonal $A$. The parameters change with $t$, so it cannot be computed as one convolution.',
    ['selective-state-space'],
    ['parallel-scan', 'step-size-delta', 'recurrence', 'state-transition'],
    ['selective-scan'],
  ),
  c(
    'step-size-delta',
    'Step size Δ',
    'The positive number that says how far the continuous system advances at one position. Near 0 the state is kept and the input barely enters; large values clear the old state. Mamba computes it from the input and passes it through softplus.',
    ['discretization'],
    ['selective-scan', 'gating'],
    ['selective-state-space-models', 'selective-scan'],
  ),
  c(
    'mamba',
    'Mamba',
    'A sequence model built by stacking blocks whose core is a selective state-space model, introduced by Gu and Dao in 2023. Each block expands the input, filters one branch with a short causal convolution and a selective scan, and gates it with the other.',
    ['selective-scan'],
    ['gating', 'causal-convolution', 'state-space-duality'],
    ['mamba-block'],
  ),
  c(
    'causal-convolution',
    'Causal convolution',
    'A convolution along a sequence in which the output at position $t$ uses only positions up to $t$, obtained by padding zeros on the left. Depthwise means that every channel has its own filter.',
    [],
    ['mamba'],
    ['mamba-block'],
  ),
  c(
    'gating',
    'Gating',
    'Multiplying one signal, element by element, by another computed from the input, which scales each channel up or down. In the Mamba block the gate is $\\operatorname{SiLU}(z)$; SiLU is not limited to the range 0 to 1.',
    ['activation-function'],
    ['mamba', 'step-size-delta'],
    ['mamba-block'],
  ),
  c(
    'parallel-scan',
    'Parallel scan',
    'Computing every prefix of an associative operation in a tree of rounds, about $\\log_2 L$ deep instead of $L$ steps. It applies to the selective scan because each step is an affine map $h \\mapsto a h + b$.',
    ['recurrence'],
    ['selective-scan'],
    ['selective-scan'],
  ),
];
