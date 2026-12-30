import type { EquationDefinition } from '../types';

export const dotAndCosineEquations: EquationDefinition[] = [
  {
    id: 'dot-product',
    title: 'Dot product',
    latex:
      '\\sym{dot}{\\mathbf{a}\\cdot\\mathbf{b}} = \\sum_{\\sym{i}{i}} \\sym{a}{a_i}\\, \\sym{b}{b_i}',
    explanation:
      'Multiply matching components and add the results. Two vectors in, one number out.',
    symbols: [
      {
        id: 'dot',
        label: 'Dot product',
        latex: '\\mathbf{a}\\cdot\\mathbf{b}',
        role: 'output',
        shape: 'scalar',
        operationId: 'dot',
        meaning: 'How far the vectors agree, scaled by both of their lengths.',
      },
      {
        id: 'a',
        label: 'Vector a',
        latex: '\\mathbf{a}',
        role: 'input',
        shape: '[n]',
        meaning: 'The first vector. $a_i$ is its component number $i$.',
      },
      {
        id: 'b',
        label: 'Vector b',
        latex: '\\mathbf{b}',
        role: 'param',
        shape: '[n]',
        meaning: 'The second vector. In a neural network this is often a row of weights.',
      },
      {
        id: 'i',
        label: 'Index i',
        latex: 'i',
        shape: '1 to n',
        meaning: 'Runs over the components. In this lab there are two: x and y.',
      },
    ],
  },
  {
    id: 'cosine-similarity',
    title: 'Cosine similarity',
    latex:
      '\\sym{cos}{\\cos\\theta} = \\frac{\\sym{dot}{\\mathbf{a}\\cdot\\mathbf{b}}}{\\sym{normA}{\\|\\mathbf{a}\\|}\\,\\sym{normB}{\\|\\mathbf{b}\\|}}',
    explanation:
      'Dividing by both lengths removes scale and leaves only direction. It is undefined if either vector is zero.',
    symbols: [
      {
        id: 'cos',
        label: 'Cosine of the angle',
        latex: '\\cos\\theta',
        shape: 'scalar from -1 to 1',
        operationId: 'cosine',
        meaning:
          '1 when the vectors point the same way, 0 when they are orthogonal, -1 when they are opposed.',
      },
      {
        id: 'dot',
        label: 'Dot product',
        latex: '\\mathbf{a}\\cdot\\mathbf{b}',
        role: 'output',
        shape: 'scalar',
        operationId: 'dot',
        meaning: 'The numerator: agreement, still scaled by length.',
      },
      {
        id: 'normA',
        label: 'Length of a',
        latex: '\\|\\mathbf{a}\\|',
        role: 'input',
        shape: 'scalar',
        operationId: 'norm',
        meaning: 'The Euclidean length $\\sqrt{\\sum_i a_i^2}$.',
      },
      {
        id: 'normB',
        label: 'Length of b',
        latex: '\\|\\mathbf{b}\\|',
        role: 'param',
        shape: 'scalar',
        operationId: 'norm',
        meaning: 'The Euclidean length $\\sqrt{\\sum_i b_i^2}$.',
      },
    ],
    steps: [
      {
        latex:
          '\\|\\mathbf{a}-\\mathbf{b}\\|^2 = \\|\\mathbf{a}\\|^2 + \\|\\mathbf{b}\\|^2 - 2\\|\\mathbf{a}\\|\\|\\mathbf{b}\\|\\cos\\theta',
        note: 'Start from the law of cosines for the triangle formed by the two vectors.',
      },
      {
        latex:
          '\\|\\mathbf{a}-\\mathbf{b}\\|^2 = \\|\\mathbf{a}\\|^2 + \\|\\mathbf{b}\\|^2 - 2\\,\\mathbf{a}\\cdot\\mathbf{b}',
        note: 'Expand the left side component by component.',
      },
      {
        latex: '\\mathbf{a}\\cdot\\mathbf{b} = \\|\\mathbf{a}\\|\\|\\mathbf{b}\\|\\cos\\theta',
        note: 'The two right sides are equal, so the last terms must be equal.',
      },
    ],
  },
];
