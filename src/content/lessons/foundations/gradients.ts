import type { LessonDefinition } from '../../types';
import { gradientEquations } from '../../equations/calculus';

export const lesson: LessonDefinition = {
  slug: 'gradients',
  objectives: [
    'Compute partial derivatives by holding the other inputs fixed',
    'Use the gradient to find the direction of steepest increase and decrease',
    'Read a Jacobian as the table of all partial derivatives of a vector function',
  ],
  sections: [
    {
      id: 'partial-derivatives',
      title: 'One input at a time',
      body: `
A function of two inputs, $f(x, y)$, is a surface: each point on the floor has a height. There is no single slope at a point, because the height can change differently in each direction.

A *partial derivative* answers a narrower question. Hold $y$ fixed, and ask how fast $f$ changes as $x$ moves. That is $\\frac{\\partial f}{\\partial x}$. Everything except $x$ is treated as a constant.

For $f(x, y) = x^2 + 3y$, the partial derivative in $x$ is $2x$, because $3y$ does not change. The partial derivative in $y$ is $3$, because $x^2$ does not change.`,
    },
    {
      id: 'gradient-vector',
      title: 'The gradient points uphill',
      body: `
Collect the partial derivatives into a vector and you have the *gradient*, $\\nabla f$. For $f(x, y) = x^2 + y^2$ at the point $(2, 1.5)$, it is $[4, 3]$.

To find the slope in any direction, take the [dot product](/learn/vectors) of the gradient with a direction of length 1. A dot product is largest when two vectors line up. So the gradient points in the direction of *steepest ascent*, and its length is the slope in that direction, here $5$.

The opposite direction, $-\\nabla f$, is steepest descent. At right angles to the gradient the slope is zero: you are walking along a contour line, where the height stays the same.

Training repeats one move: compute the gradient of the loss, then take a small step against it.`,
      equations: gradientEquations,
      labId: 'gradient-field',
      tryThis:
        'On the round bowl, turn your direction until the slope is largest: it reaches 5.000 at about 37 degrees, along the amber arrow. Then choose Elongated valley and raise the step size to about 0.5. The step overshoots and f goes up.',
      advanced: `
The gradient describes the surface only near the point. The predicted change for a step, $-\\eta\\,\\|\\nabla f\\|^2$, assumes the surface is a flat plane. A real surface curves, so the prediction is good for small $\\eta$ and can be badly wrong for large ones.

Where the gradient is zero you may be at a minimum, a maximum or a *saddle point*, which is a minimum along one direction and a maximum along another. Networks with many weights have many saddle points.`,
    },
    {
      id: 'jacobian',
      title: 'Many outputs: the Jacobian',
      body: `
A layer of a network turns a vector into another vector. Each output has its own gradient. Stack those gradients as rows and you get the *Jacobian* $J$, where $J_{ij} = \\frac{\\partial f_i}{\\partial x_j}$. With $n$ inputs and $m$ outputs it has $m$ rows and $n$ columns.

Take two inputs and two outputs:

$$\\mathbf{f}(x, y) = \\begin{bmatrix} x^2 y \\\\ 5x + \\sin y \\end{bmatrix}, \\qquad J = \\begin{bmatrix} 2xy & x^2 \\\\ 5 & \\cos y \\end{bmatrix}$$

At $(x, y) = (2, 0)$ the Jacobian is

$$J = \\begin{bmatrix} 0 & 4 \\\\ 5 & 1 \\end{bmatrix}$$

The Jacobian predicts how the outputs respond to a small nudge of the inputs. Move both inputs by $0.01$. Then $J$ times $[0.01, 0.01]$ gives $[0.04, 0.06]$. Computing the function directly gives changes of about $[0.0404, 0.0600]$.

A gradient is the Jacobian of a function with one output, written as a column.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'gradient-length',
      question: 'For f(x, y) = x² + 3y, what is the length of the gradient at (2, 7)?',
      answer: 5,
      tolerance: 0.001,
      explanation: 'The gradient is [2x, 3] = [4, 3], and its length is √(16 + 9) = 5.',
    },
    {
      kind: 'choice',
      id: 'descent',
      question: 'The gradient at your point is [−2, 1]. Which step lowers f fastest?',
      options: ['A step along [−2, 1]', 'A step along [1, 2]', 'A step along [2, −1]'],
      answer: 2,
      explanation:
        'Steepest descent is the negative gradient, [2, −1]. The direction [1, 2] is at right angles to the gradient, so f barely changes.',
    },
    {
      kind: 'choice',
      id: 'jacobian-shape',
      question: 'A function takes 3 inputs and returns 2 outputs. What shape is its Jacobian?',
      options: ['2 rows and 3 columns', '3 rows and 2 columns', '2 rows and 2 columns'],
      answer: 0,
      explanation: 'One row for each output and one column for each input.',
    },
  ],
};
