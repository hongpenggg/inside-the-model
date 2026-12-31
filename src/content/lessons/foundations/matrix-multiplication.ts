import type { LessonDefinition } from '../../types';
import { matrixMultiplicationEquations } from '../../equations/matrices';

const [rowByColumn, shapes] = matrixMultiplicationEquations;

export const lesson: LessonDefinition = {
  slug: 'matrix-multiplication',
  objectives: [
    'Compute any entry of a matrix product by hand',
    'Work out the shape of a product, or say why it is not defined',
    'Explain why AB and BA differ',
    'Read a batch of row vectors multiplied by a weight matrix',
  ],
  sections: [
    {
      id: 'row-by-column',
      title: 'One row, one column, one number',
      body: `
To fill row $i$, column $j$ of the product $AB$, take row $i$ of $A$ and column $j$ of $B$. Multiply matching entries and add. That is a dot product.

For the first row $[1, 2, 3]$ and the first column $[7, 9, 11]$ you get $1 \\times 7 + 2 \\times 9 + 3 \\times 11 = 58$. Repeat for every row of $A$ and every column of $B$.`,
      equations: rowByColumn ? [rowByColumn] : [],
      labId: 'matrix-multiplication',
      tryThis:
        'Press Next step until you reach row 2, column 1, which is 139. Then change the top-left entry of B from 7 to 0. Only the first column of AB changes, to 51 and 111.',
    },
    {
      id: 'shapes',
      title: 'The inner dimensions must match',
      body: `
A matrix with $m$ rows and $n$ columns has shape $m \\times n$. A row of $A$ and a column of $B$ must be the same length, or there is no way to pair their entries. So the number of columns of $A$ must equal the number of rows of $B$.

When they match, $(m \\times n)(n \\times p)$ gives $m \\times p$. The inner $n$ is summed away and the outer sizes remain. A vector is a matrix with one column, so $W\\mathbf{x}$ follows the same rule.

Many errors in model code are shape errors. Writing the shapes next to each other before you multiply catches most of them.`,
      equations: shapes ? [shapes] : [],
      labId: 'matrix-multiplication',
      labConfig: {
        b: [
          [1, 0],
          [0, 1],
        ],
      },
      tryThis:
        'A has 3 columns but B has 2 rows, so there is no product. Set Rows of B to 3 and the product appears, with shape 2×2.',
    },
    {
      id: 'order',
      title: 'Order matters',
      body: `
$AB$ and $BA$ are usually different. One may exist while the other does not, their shapes may differ, and even two square matrices of the same size tend to disagree.

Grouping is free: $(AB)C = A(BC)$. You may choose which product to compute first, but you may not swap neighbours.`,
      labId: 'matrix-multiplication',
      labConfig: {
        a: [
          [1, 2],
          [3, 4],
        ],
        b: [
          [0, 1],
          [1, 0],
        ],
      },
      tryThis:
        'Here B swaps two things. Compare the results: AB is A with its columns swapped, while BA, shown below the calculation, is A with its rows swapped.',
    },
    {
      id: 'batches',
      title: 'Batches are stacked rows',
      body: `
Mathematics texts usually treat a vector as a column and write $\\mathbf{y} = W\\mathbf{x}$. Machine learning code usually stores one example per row, so a batch of $n$ examples with $d$ features is a matrix $X$ of shape $n \\times d$.

If $W$ has shape $m \\times d$ in the column convention, the same operation on the whole batch is $Y = XW^\\top$, with shape $n \\times m$. Row $k$ of $Y$ is $W$ applied to row $k$ of $X$.

Some libraries store the weight already transposed, as $d \\times m$, and compute $XW$. Check which shape a weight has before you read a formula into code.`,
      labId: 'matrix-multiplication',
      labConfig: {
        a: [
          [1, 2],
          [0, 1],
          [1, 1],
        ],
        b: [
          [2, 0],
          [1, 1],
        ],
      },
      tryThis:
        'A holds three examples as rows, and B is the transpose of the matrix with rows [2, 1] and [0, 1]. The first output row is [4, 2], which is that matrix applied to [1, 2].',
      advanced: `
Transposing a product reverses it: $(W\\mathbf{x})^\\top = \\mathbf{x}^\\top W^\\top$. That identity is the whole difference between the two conventions.

A batched product of shapes $n \\times d$ and $d \\times m$ takes $n \\times d \\times m$ multiplications when done the direct way. That count says nothing by itself about speed on real hardware, where memory access and parallelism matter as much.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'shape',
      question: 'A is 4×3 and B is 3×5. What is the shape of AB?',
      options: ['3×3', '5×4', '4×5'],
      answer: 2,
      explanation: 'The inner 3s match and are summed away, leaving the outer sizes 4 and 5.',
    },
    {
      kind: 'numeric',
      id: 'entry',
      question:
        'Row 2 of A is [2, −1, 3] and column 1 of B is [4, 5, 1]. What is (AB) at row 2, column 1?',
      answer: 6,
      tolerance: 0.001,
      explanation: '2 × 4 + (−1) × 5 + 3 × 1 = 8 − 5 + 3 = 6.',
    },
    {
      kind: 'choice',
      id: 'batch',
      question:
        'X holds 32 examples of 8 features as rows. W maps 8 features to 4 and has shape 4×8. Which is defined?',
      options: ['W X, giving 4×8', 'X Wᵀ, giving 32×4', 'Wᵀ X, giving 8×32'],
      answer: 1,
      explanation: '(32×8)(8×4) gives 32×4: one output row for each example.',
    },
  ],
};
