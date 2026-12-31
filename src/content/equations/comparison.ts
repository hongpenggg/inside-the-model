import type { EquationDefinition, SymbolDefinition } from '../types';

const L: SymbolDefinition = {
  id: 'L',
  label: 'Sequence length',
  latex: 'L',
  role: 'input',
  meaning: 'Number of positions.',
};
const d: SymbolDefinition = {
  id: 'd',
  label: 'Model width',
  latex: 'd',
  meaning: 'Numbers per position, the same for both layers here.',
};

export const mixingEquations: EquationDefinition[] = [
  {
    id: 'attention-mixing',
    title: 'Attention: a weighted sum over earlier positions',
    latex: '\\sym{o}{o_t} = \\sum_{i \\le t} \\sym{a}{\\alpha_{ti}}\\, \\sym{v}{v_i}',
    explanation:
      'Every earlier value is available, and the weights say how much of each to take. Softmax over the scores of q_t with all keys up to t gives the weights.',
    symbols: [
      {
        id: 'o',
        label: 'Attention output',
        latex: 'o_t',
        role: 'output',
        operationId: 'read',
        meaning: 'The result at position $t$, before the output projection.',
      },
      {
        id: 'a',
        label: 'Attention weight',
        latex: '\\alpha_{ti}',
        role: 'hidden',
        operationId: 'compute',
        meaning: 'The share of position $i$ in the result at $t$.',
      },
      {
        id: 'v',
        label: 'Cached value',
        latex: 'v_i',
        role: 'hidden',
        operationId: 'store',
        meaning: 'The value vector of position $i$, kept in the cache with its key.',
      },
    ],
  },
  {
    id: 'state-mixing',
    title: 'Mamba: a state that is rewritten',
    latex: '\\sym{h}{h_t} = \\sym{keep}{\\bar A_t} \\odot h_{t-1} + \\sym{write}{\\bar B_t u_t}',
    explanation:
      'Earlier positions reach position t only through the state. It is scaled down and then written to.',
    symbols: [
      {
        id: 'h',
        label: 'State',
        latex: 'h_t',
        role: 'hidden',
        operationId: 'store',
        meaning: 'One block keeps D times N numbers, whatever t is.',
      },
      {
        id: 'keep',
        label: 'Fraction kept',
        latex: '\\bar A_t',
        role: 'hidden',
        operationId: 'compute',
        meaning: 'Between 0 and 1 for each state entry, computed from the input.',
      },
      {
        id: 'write',
        label: 'What is written',
        latex: '\\bar B_t u_t',
        role: 'input',
        operationId: 'read',
        meaning: 'The new input, mapped into the state.',
      },
    ],
  },
];

export const scalingEquations: EquationDefinition[] = [
  {
    id: 'transformer-work',
    title: 'Multiply-adds of one Transformer layer, all positions at once',
    latex:
      '\\sym{T}{T} = \\underbrace{4 \\sym{L}{L} \\sym{d}{d}^2}_{\\text{projections}} + \\underbrace{2 L^2 d}_{\\text{attention}} + \\underbrace{2 L d\\, \\sym{f}{d_{ff}}}_{\\text{feed-forward}}',
    explanation:
      'Only the middle term grows with the square of the length. Token by token with a cache, it is L(L + 1)d instead, because later positions are never scored.',
    symbols: [
      {
        id: 'T',
        label: 'Transformer multiply-adds',
        latex: 'T',
        operationId: 'transformer',
        meaning: 'For one sequence.',
      },
      L,
      d,
      { id: 'f', label: 'Feed-forward width', latex: 'd_{ff}', meaning: 'Set to 4d here.' },
    ],
  },
  {
    id: 'mamba-work',
    title: 'Multiply-adds of Mamba blocks',
    latex:
      '\\begin{aligned} \\sym{M}{M} = \\sym{n}{n}\\, \\sym{L}{L}\\, \\bigl(& 3 \\sym{D}{D} \\sym{d}{d} + D(d_{conv} + 2r + 2\\sym{N}{N}) \\\\ &+ 5 D N + 2 D\\bigr) \\end{aligned}',
    explanation:
      'Every term is proportional to L. Here r is dt_rank; its two projections cost 2Dr together.',
    symbols: [
      {
        id: 'M',
        label: 'Mamba multiply-adds',
        latex: 'M',
        operationId: 'mamba',
        meaning: 'For one sequence.',
      },
      {
        id: 'n',
        label: 'Number of blocks',
        latex: 'n',
        meaning: 'One or two, set in the controls.',
      },
      L,
      { id: 'D', label: 'Inner width', latex: 'D', meaning: 'The expansion factor E times d.' },
      d,
      {
        id: 'N',
        label: 'State size',
        latex: 'N',
        role: 'hidden',
        meaning: 'State entries per channel.',
      },
    ],
  },
  {
    id: 'kept-memory',
    title: 'Numbers kept between two tokens',
    latex: '\\sym{cache}{2 L d} \\quad\\text{against}\\quad \\sym{state}{n D (N + d_{conv})}',
    explanation: 'The cache has one key and one value per position. The state has no L in it.',
    symbols: [
      {
        id: 'cache',
        label: 'KV cache',
        latex: '2Ld',
        role: 'hidden',
        operationId: 'cache',
        meaning: 'Per sequence, for one layer.',
      },
      {
        id: 'state',
        label: 'Recurrent state',
        latex: 'nD(N + d_{conv})',
        role: 'hidden',
        operationId: 'state',
        meaning: 'The scan state and the recent convolution inputs, per sequence.',
      },
    ],
  },
];
