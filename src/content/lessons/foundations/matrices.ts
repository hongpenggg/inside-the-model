import type { LessonDefinition } from '../../types';
import { matrixTransformEquations } from '../../equations/matrices';
import { rotation, shear } from '../../../engine/linear-algebra';

const [matvecEquation, determinantEquation, inverseEquation, compositionEquation] =
  matrixTransformEquations;

export const lesson: LessonDefinition = {
  slug: 'matrices',
  objectives: [
    'Read the columns of a matrix as the places where the basis vectors land',
    'Multiply a 2×2 matrix by a vector and picture the result',
    'Use the determinant to say what happens to area and whether there is an inverse',
    'Apply two matrices in the right order',
  ],
  sections: [
    {
      id: 'columns',
      title: 'The columns say where the basis vectors go',
      body: `
A matrix is a rectangular table of numbers. A $2 \\times 2$ matrix can act on the plane: give it a point, and it returns another point.

The two vectors $\\mathbf{e}_1 = [1, 0]$ and $\\mathbf{e}_2 = [0, 1]$ are the *standard basis*. Every point is a mix of them: $[1, 2]$ means one $\\mathbf{e}_1$ plus two $\\mathbf{e}_2$.

The first column of a matrix is where $\\mathbf{e}_1$ lands, and the second column is where $\\mathbf{e}_2$ lands. For $W = \\begin{bmatrix} 2 & 1 \\\\ 0 & 1 \\end{bmatrix}$ they land on $[2, 0]$ and $[1, 1]$.

Any other point follows, because the same mix is kept. So $[1, 2]$ lands on $1 \\times [2, 0] + 2 \\times [1, 1] = [4, 2]$. You get the same answer by taking the dot product of each row of $W$ with the input. This is the *matrix-vector product*, and a function that works this way is a *linear transformation*.`,
      equations: matvecEquation ? [matvecEquation] : [],
      labId: 'matrix-transform',
      tryThis:
        'Drag x to [1, 0] and then to [0, 1]. The output lands on the first column, [2, 0], and then the second, [1, 1]. Press the Identity preset: now every point stays where it is.',
      advanced: `
The *identity matrix* $I = \\begin{bmatrix} 1 & 0 \\\\ 0 & 1 \\end{bmatrix}$ leaves the basis vectors in place, so $I\\mathbf{x} = \\mathbf{x}$.

The *transpose* $W^\\top$ swaps rows with columns, so the first row of $W$ becomes the first column of $W^\\top$. It turns up whenever a formula is rewritten for row vectors, and in the gradient of a matrix product.`,
    },
    {
      id: 'area-and-inverse',
      title: 'Area, flattening and undoing',
      body: `
Follow the square with corners at the origin, $\\mathbf{e}_1$, $\\mathbf{e}_2$ and $[1, 1]$. The matrix turns it into a parallelogram. The *determinant* is the area of that parallelogram, with a negative sign if the plane was flipped over.

For the matrix above, $\\det W = 2 \\times 1 - 1 \\times 0 = 2$: every region doubles in area.

If the determinant is $0$, the two columns lie on one line and the whole plane is flattened onto it. Such a matrix is *singular*. Many inputs share one output, so nothing can recover the input.

When the determinant is not $0$, there is an *inverse* $W^{-1}$ that undoes the transformation: $W^{-1}W = I$.`,
      equations: [determinantEquation, inverseEquation].filter((e) => e !== undefined),
      labId: 'matrix-transform',
      labConfig: {
        w: [
          [1, 2],
          [0.5, 1],
        ],
      },
      tryThis:
        'This matrix has determinant 0. Set x to [2, 0], then to [0, 1]. Both land on [2, 1], so the output cannot tell you which input you started from.',
    },
    {
      id: 'composition',
      title: 'Doing one transformation after another',
      body: `
Apply $W$ to a point, then apply $V$ to the result. The combined effect is again a matrix, the product $VW$.

Read it from right to left: in $VW\\mathbf{x}$ the matrix next to $\\mathbf{x}$ acts first. Swapping the order usually gives a different matrix. Shearing and then turning is not the same as turning and then shearing.

A neural network layer is a matrix like this followed by a nonlinear function. Without that function, a stack of layers would collapse into one matrix, however deep it was.`,
      equations: compositionEquation ? [compositionEquation] : [],
      labId: 'matrix-transform',
      labConfig: { w: shear(1), v: rotation(Math.PI / 2), mode: 'vw' },
      tryThis:
        'With x at [1, 2], W then V gives [−2, 3]. Switch to V then W: the output becomes [−1, 1].',
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'columns',
      question: 'A matrix sends [1, 0] to [0, 1] and [0, 1] to [−1, 0]. Which matrix is it?',
      options: ['Rows [0, 1] and [−1, 0]', 'Rows [0, −1] and [1, 0]', 'Rows [1, 0] and [0, −1]'],
      answer: 1,
      explanation:
        'The images of the basis vectors are the columns: first column [0, 1], second column [−1, 0]. It turns the plane 90° anticlockwise.',
    },
    {
      kind: 'numeric',
      id: 'determinant',
      question: 'What is the determinant of the matrix with rows [3, 1] and [2, 4]?',
      answer: 10,
      tolerance: 0.001,
      explanation: '3 × 4 − 1 × 2 = 10, so areas grow tenfold.',
    },
    {
      kind: 'choice',
      id: 'order',
      question: 'In ABx, what happens to x first?',
      options: ['A is applied to it', 'B is applied to it', 'A and B are added, then applied'],
      answer: 1,
      explanation: 'ABx means A(Bx): the matrix closest to the vector acts first.',
    },
  ],
};
