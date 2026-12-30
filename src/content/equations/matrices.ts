import type { EquationDefinition, SymbolDefinition } from '../types';

const w: SymbolDefinition = {
  id: 'w',
  label: 'Matrix W',
  latex: 'W',
  role: 'param',
  shape: '[2, 2]',
  operationId: 'transform',
  meaning: 'The transformation. Its columns are where the two basis vectors land.',
};

export const matrixTransformEquations: EquationDefinition[] = [
  {
    id: 'matrix-vector',
    title: 'Matrix times vector',
    latex:
      '\\sym{y}{\\mathbf{y}} = \\sym{m}{W}\\sym{x}{\\mathbf{x}} = \\sym{x1}{x_1}\\,\\sym{c1}{W\\mathbf{e}_1} + \\sym{x2}{x_2}\\,\\sym{c2}{W\\mathbf{e}_2}',
    explanation:
      'The output is a mix of the columns of W, and the components of x say how much of each.',
    symbols: [
      {
        id: 'y',
        label: 'Output y',
        latex: '\\mathbf{y}',
        role: 'output',
        shape: '[2]',
        operationId: 'transform',
        meaning: 'Where the point x lands.',
      },
      {
        ...w,
        id: 'm',
        meaning:
          'The transformation. Its columns are where the two basis vectors land. With two matrices selected in the lab, this is their product.',
      },
      {
        id: 'x',
        label: 'Input x',
        latex: '\\mathbf{x}',
        role: 'input',
        shape: '[2]',
        meaning: 'The point you drag.',
      },
      {
        id: 'x1',
        label: 'First component of x',
        latex: 'x_1',
        role: 'input',
        shape: 'scalar',
        meaning: 'How far along the first basis vector x goes.',
      },
      {
        id: 'c1',
        label: 'First column of W',
        latex: 'W\\mathbf{e}_1',
        role: 'param',
        shape: '[2]',
        meaning: 'The image of $\\mathbf{e}_1 = [1, 0]$.',
      },
      {
        id: 'x2',
        label: 'Second component of x',
        latex: 'x_2',
        role: 'input',
        shape: 'scalar',
        meaning: 'How far along the second basis vector x goes.',
      },
      {
        id: 'c2',
        label: 'Second column of W',
        latex: 'W\\mathbf{e}_2',
        role: 'param',
        shape: '[2]',
        meaning: 'The image of $\\mathbf{e}_2 = [0, 1]$.',
      },
    ],
  },
  {
    id: 'determinant',
    title: 'Determinant of a 2×2 matrix',
    latex:
      '\\sym{det}{\\det W} = \\sym{a}{a}\\,\\sym{d}{d} - \\sym{b}{b}\\,\\sym{c}{c}, \\quad W = \\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}',
    explanation:
      'The size of the determinant is the area of the transformed unit square. A negative sign means the plane was flipped over.',
    symbols: [
      {
        id: 'det',
        label: 'Determinant',
        latex: '\\det W',
        role: 'output',
        shape: 'scalar',
        operationId: 'det',
        meaning: 'The signed area scaling factor.',
      },
      {
        id: 'a',
        label: 'Entry a',
        latex: 'a',
        role: 'param',
        shape: 'scalar',
        meaning: 'Row 1, column 1.',
      },
      {
        id: 'd',
        label: 'Entry d',
        latex: 'd',
        role: 'param',
        shape: 'scalar',
        meaning: 'Row 2, column 2.',
      },
      {
        id: 'b',
        label: 'Entry b',
        latex: 'b',
        role: 'param',
        shape: 'scalar',
        meaning: 'Row 1, column 2.',
      },
      {
        id: 'c',
        label: 'Entry c',
        latex: 'c',
        role: 'param',
        shape: 'scalar',
        meaning: 'Row 2, column 1.',
      },
    ],
  },
  {
    id: 'inverse',
    title: 'Inverse of a 2×2 matrix',
    latex:
      '\\sym{inv}{W^{-1}} = \\frac{1}{\\sym{det}{\\det W}} \\sym{adj}{\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix}}',
    explanation:
      'The matrix that undoes W. It exists only when the determinant is not 0, because a collapsed plane cannot be unfolded.',
    symbols: [
      {
        id: 'inv',
        label: 'Inverse',
        latex: 'W^{-1}',
        role: 'output',
        shape: '[2, 2]',
        operationId: 'inverse',
        meaning: 'Satisfies $W^{-1}W = I$.',
      },
      {
        id: 'det',
        label: 'Determinant',
        latex: '\\det W',
        shape: 'scalar',
        operationId: 'det',
        meaning: 'You divide by it, so it must not be 0.',
      },
      {
        id: 'adj',
        label: 'Rearranged entries',
        latex: '\\begin{bmatrix} d & -b \\\\ -c & a \\end{bmatrix}',
        role: 'param',
        shape: '[2, 2]',
        meaning: 'Swap the diagonal entries of W and negate the other two.',
      },
    ],
  },
  {
    id: 'composition',
    title: 'Composition',
    latex:
      '\\sym{v}{V}(\\sym{w}{W}\\sym{x}{\\mathbf{x}}) = (\\sym{vw}{VW})\\,\\sym{x}{\\mathbf{x}}',
    explanation:
      'Applying W and then V is the same as applying the single matrix VW. The matrix nearest to x acts first.',
    symbols: [
      {
        id: 'v',
        label: 'Matrix V',
        latex: 'V',
        role: 'param',
        shape: '[2, 2]',
        meaning: 'A second transformation.',
      },
      w,
      {
        id: 'x',
        label: 'Input x',
        latex: '\\mathbf{x}',
        role: 'input',
        shape: '[2]',
        meaning: 'The point being transformed.',
      },
      {
        id: 'vw',
        label: 'Product VW',
        latex: 'VW',
        role: 'param',
        shape: '[2, 2]',
        operationId: 'compose',
        meaning: 'One matrix with the effect of both. In general $VW \\neq WV$.',
      },
    ],
  },
];

export const matrixMultiplicationEquations: EquationDefinition[] = [
  {
    id: 'row-by-column',
    title: 'Row by column',
    latex:
      '\\sym{c}{C_{ij}} = \\sum_{\\sym{k}{k}=1}^{\\sym{n}{n}} \\sym{a}{A_{ik}}\\,\\sym{b}{B_{kj}}',
    explanation: 'Each output entry is the dot product of one row of A with one column of B.',
    symbols: [
      {
        id: 'c',
        label: 'Output entry',
        latex: 'C_{ij}',
        role: 'output',
        shape: 'scalar',
        operationId: 'sum',
        meaning: 'Row $i$, column $j$ of the product.',
      },
      {
        id: 'k',
        label: 'Index k',
        latex: 'k',
        shape: '1 to n',
        meaning: 'Walks along the row of A and down the column of B together.',
      },
      {
        id: 'n',
        label: 'Inner dimension',
        latex: 'n',
        shape: 'scalar',
        meaning: 'The number of columns of A, which must equal the number of rows of B.',
      },
      {
        id: 'a',
        label: 'Entry of A',
        latex: 'A_{ik}',
        role: 'input',
        shape: 'scalar',
        operationId: 'product',
        meaning: 'Entry $k$ of row $i$.',
      },
      {
        id: 'b',
        label: 'Entry of B',
        latex: 'B_{kj}',
        role: 'param',
        shape: 'scalar',
        operationId: 'product',
        meaning: 'Entry $k$ of column $j$.',
      },
    ],
  },
  {
    id: 'product-shapes',
    title: 'Shapes',
    latex: '\\sym{A}{A_{m \\times n}}\\;\\sym{B}{B_{n \\times p}} = \\sym{C}{C_{m \\times p}}',
    explanation:
      'The inner dimensions must match and disappear. The outer dimensions give the shape of the result.',
    symbols: [
      {
        id: 'A',
        label: 'Left matrix',
        latex: 'A_{m \\times n}',
        role: 'input',
        shape: '[m, n]',
        meaning: '$m$ rows of length $n$.',
      },
      {
        id: 'B',
        label: 'Right matrix',
        latex: 'B_{n \\times p}',
        role: 'param',
        shape: '[n, p]',
        meaning: '$p$ columns of length $n$.',
      },
      {
        id: 'C',
        label: 'Product',
        latex: 'C_{m \\times p}',
        role: 'output',
        shape: '[m, p]',
        meaning: 'One entry for every pair of a row of A and a column of B.',
      },
    ],
  },
];
