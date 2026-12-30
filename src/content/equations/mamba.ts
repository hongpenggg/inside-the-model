import type { EquationDefinition, SymbolDefinition } from '../types';

const delta: SymbolDefinition = {
  id: 'delta',
  label: 'Step size',
  latex: '\\Delta_t',
  role: 'hidden',
  shape: '[D_inner]',
  operationId: 'params',
  meaning: 'How far the system advances at position $t$. Positive, one per inner channel.',
};
const bm: SymbolDefinition = {
  id: 'B',
  label: 'Input map',
  latex: 'B_t',
  role: 'param',
  shape: '[N]',
  operationId: 'params',
  meaning: 'How the input at $t$ is written into each state component. Computed from the input.',
};
const cm: SymbolDefinition = {
  id: 'C',
  label: 'Readout',
  latex: 'C_t',
  role: 'param',
  shape: '[N]',
  operationId: 'read',
  meaning: 'How the state is read at $t$. Computed from the input.',
};
const u: SymbolDefinition = {
  id: 'u',
  label: 'Scan input',
  latex: 'u_t',
  role: 'input',
  shape: '[D_inner]',
  meaning: 'The signal entering the scan at position $t$.',
};
const h: SymbolDefinition = {
  id: 'h',
  label: 'Hidden state',
  latex: 'h_t',
  role: 'hidden',
  shape: '[D_inner, N]',
  operationId: 'update',
  meaning: 'What the layer carries forward. It starts at zero.',
};

export const selectiveParameterEquations: EquationDefinition[] = [
  {
    id: 'selective-parameters',
    title: 'Parameters that depend on the input',
    latex:
      '\\sym{delta}{\\Delta_t} = \\operatorname{softplus}\\!\\left(W_{dt}\\,\\sym{low}{\\ell_t} + b_{dt}\\right),\\quad (\\sym{low}{\\ell_t}, \\sym{B}{B_t}, \\sym{C}{C_t}) = W_x\\, \\sym{u}{u_t}',
    explanation:
      'One linear map of the input gives a low-rank feature, B and C. A second map, with a bias, turns the feature into one step size per channel. This is how the reference code computes them; its B and C have no bias.',
    symbols: [
      delta,
      {
        id: 'low',
        label: 'Step-size feature',
        latex: '\\ell_t',
        shape: '[dt_rank]',
        operationId: 'params',
        meaning:
          'A small number of values from which all step sizes are made. dt_rank is ceil(d_model / 16) by default.',
      },
      bm,
      cm,
      u,
    ],
  },
];

export const selectiveScanEquations: EquationDefinition[] = [
  {
    id: 'selective-recurrence',
    title: 'The selective scan',
    latex:
      '\\sym{h}{h_t} = \\sym{Abar}{e^{\\Delta_t A}} \\odot h_{t-1} + \\sym{Bbar}{\\Delta_t B_t}\\, \\sym{u}{u_t}, \\qquad y_t = \\sym{C}{C_t}\\, \\sym{h}{h_t} + \\sym{D}{D} \\odot \\sym{u}{u_t}',
    explanation:
      'Each state component is multiplied by a number between 0 and 1, then something is added. The output reads the state and adds the input directly.',
    symbols: [
      h,
      {
        id: 'Abar',
        label: 'Discrete transition',
        latex: '\\bar A_t = e^{\\Delta_t A}',
        role: 'hidden',
        shape: '[D_inner, N]',
        operationId: 'keep',
        meaning:
          'The fraction kept. A is fixed, diagonal and negative, so this lies between 0 and 1.',
      },
      {
        id: 'Bbar',
        label: 'Discrete input map',
        latex: '\\bar B_t = \\Delta_t B_t',
        role: 'param',
        shape: '[D_inner, N]',
        operationId: 'write',
        meaning:
          'The multiplier of the input. The official code uses the Euler form $\\Delta B$, not the zero-order hold.',
      },
      u,
      cm,
      {
        id: 'D',
        label: 'Direct term',
        latex: 'D',
        role: 'param',
        shape: '[D_inner]',
        operationId: 'skip',
        meaning: 'A learned weight on the input that bypasses the state. It is initialised to 1.',
      },
    ],
  },
  {
    id: 'zero-order-hold',
    title: 'Discretization',
    latex:
      '\\sym{Abar}{\\bar A} = e^{\\Delta A}, \\qquad \\sym{zoh}{\\bar B_{\\mathrm{ZOH}}} = \\frac{e^{\\Delta A} - 1}{A}\\, B \\;\\approx\\; \\sym{Bbar}{\\Delta B}',
    explanation:
      'The zero-order hold solves h′ = A h + B u exactly while u is held constant for a time Δ. The official code uses it for A only. For B it uses the first-order approximation, which agrees when Δ A is small.',
    symbols: [
      {
        id: 'Abar',
        label: 'Discrete transition',
        latex: '\\bar A',
        role: 'hidden',
        operationId: 'keep',
        meaning: "The exact solution of $h' = A h$ over a time $\\Delta$.",
      },
      {
        id: 'zoh',
        label: 'Exact input map',
        latex: '\\bar B_{\\mathrm{ZOH}}',
        role: 'param',
        operationId: 'discretize',
        meaning: 'Saturates at $-B/A$ as $\\Delta$ grows.',
      },
      {
        id: 'Bbar',
        label: 'Euler input map',
        latex: '\\Delta B',
        role: 'param',
        operationId: 'write',
        meaning: 'Grows in proportion to $\\Delta$. This is what the reference code computes.',
      },
    ],
  },
];

export const mambaBlockEquations: EquationDefinition[] = [
  {
    id: 'mamba-block',
    title: 'The Mamba block',
    latex:
      "(\\sym{xb}{x'}, \\sym{z}{z}) = W_{in}\\, \\sym{x}{x}, \\quad \\sym{uu}{u} = \\operatorname{SiLU}(\\operatorname{conv}(\\sym{xb}{x'})), \\quad y = W_{out}\\left(\\sym{ssm}{\\mathrm{SSM}(u)} \\odot \\sym{gate}{\\operatorname{SiLU}(z)}\\right)",
    explanation:
      'The input is projected to twice the inner width and split. One half is convolved, passed through SiLU and scanned; the other half gates the result.',
    symbols: [
      {
        id: 'x',
        label: 'Block input',
        latex: 'x',
        role: 'input',
        shape: '[L, d_model]',
        operationId: 'in-proj',
        meaning: 'One vector per position.',
      },
      {
        id: 'xb',
        label: 'Content branch',
        latex: "x'",
        role: 'input',
        shape: '[L, D_inner]',
        operationId: 'conv',
        meaning: 'The first half of the projection. $D_{inner} = E \\times d_{model}$.',
      },
      {
        id: 'z',
        label: 'Gate branch',
        latex: 'z',
        role: 'input',
        shape: '[L, D_inner]',
        operationId: 'split',
        meaning: 'The second half of the projection.',
      },
      {
        id: 'uu',
        label: 'Scan input',
        latex: 'u',
        role: 'hidden',
        shape: '[L, D_inner]',
        operationId: 'silu',
        meaning: 'What the selective scan reads, and what Δ, B and C are computed from.',
      },
      {
        id: 'ssm',
        label: 'Selective state-space layer',
        latex: '\\mathrm{SSM}(u)',
        role: 'hidden',
        shape: '[L, D_inner]',
        operationId: 'scan',
        meaning: 'The scan output plus its direct term $D \\odot u$.',
      },
      {
        id: 'gate',
        label: 'Gate',
        latex: '\\operatorname{SiLU}(z)',
        role: 'hidden',
        shape: '[L, D_inner]',
        operationId: 'gate',
        meaning: 'Multiplies the other branch element by element.',
      },
    ],
  },
];
