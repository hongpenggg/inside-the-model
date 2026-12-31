import type { EquationDefinition } from '../types';

export const flatIndexEquations: EquationDefinition[] = [
  {
    id: 'flat-index',
    title: 'Where an element is stored',
    latex: '\\sym{flat}{f} = \\sum_{\\sym{axis}{k}} \\sym{index}{i_k}\\, \\sym{stride}{s_k}',
    explanation:
      'A tensor is stored as one flat list. In row-major order the last axis moves fastest.',
    symbols: [
      {
        id: 'flat',
        label: 'Flat position',
        latex: 'f',
        shape: 'whole number',
        operationId: 'index',
        meaning: 'Where the element sits in the flat list, counting from 0.',
      },
      {
        id: 'axis',
        label: 'Axis k',
        latex: 'k',
        shape: '0 to rank − 1',
        meaning: 'Runs over the axes of the tensor.',
      },
      {
        id: 'index',
        label: 'Index on axis k',
        latex: 'i_k',
        role: 'input',
        operationId: 'index',
        meaning: 'The position chosen along axis $k$, counting from 0.',
      },
      {
        id: 'stride',
        label: 'Stride of axis k',
        latex: 's_k',
        role: 'hidden',
        operationId: 'index',
        meaning:
          'How far to move in the flat list for one step along axis $k$: the product of the sizes of all later axes.',
      },
    ],
  },
];

export const broadcastEquations: EquationDefinition[] = [
  {
    id: 'broadcast',
    title: 'Broadcasting rule',
    latex:
      '\\sym{size}{d_k} = \\begin{cases} \\sym{a}{a_k} & \\text{if } a_k = \\sym{b}{b_k} \\text{ or } b_k = 1 \\\\ b_k & \\text{if } a_k = 1 \\\\ \\text{error} & \\text{otherwise} \\end{cases}',
    explanation:
      'Line the two shapes up from the right. A missing axis counts as size 1. Apply the rule at every position.',
    symbols: [
      {
        id: 'size',
        label: 'Result size at axis k',
        latex: 'd_k',
        role: 'output',
        operationId: 'align',
        meaning: 'The size of the result along right-aligned axis $k$.',
      },
      {
        id: 'a',
        label: 'Size in A',
        latex: 'a_k',
        role: 'input',
        operationId: 'stretch',
        meaning: 'The size of the first operand at that position.',
      },
      {
        id: 'b',
        label: 'Size in B',
        latex: 'b_k',
        role: 'param',
        operationId: 'stretch',
        meaning: 'The size of the second operand at that position.',
      },
    ],
  },
];
