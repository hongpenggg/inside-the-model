import type { LessonDefinition } from '../../types';
import { chainRuleEquations } from '../../equations/calculus';

export const lesson: LessonDefinition = {
  slug: 'chain-rule',
  objectives: [
    'Split a composite function into simple steps',
    'Multiply local derivatives to get the derivative of the whole',
    'Say why the backward pass needs values from the forward pass',
  ],
  sections: [
    {
      id: 'rates-multiply',
      title: 'Rates multiply',
      body: `
Suppose $u$ changes $2$ units for every unit of $x$, and $y$ changes $6$ units for every unit of $u$. Then $y$ changes $2 \\times 6 = 12$ units for every unit of $x$. That is the *chain rule*.

It applies when one function feeds another. In $y = (2x + 1)^2$, the inner step computes $u = 2x + 1$ and the outer step computes $y = u^2$. Each step is easy to differentiate on its own: $\\frac{du}{dx} = 2$ and $\\frac{dy}{du} = 2u$.

At $x = 1$ you get $u = 3$, so $\\frac{dy}{du} = 6$ and $\\frac{dy}{dx} = 6 \\times 2 = 12$.`,
    },
    {
      id: 'forward-backward',
      title: 'Forward values, backward derivatives',
      body: `
Work in two passes. Going *forward*, compute $u$, then $y$, and remember both. Going *backward*, start at the output and multiply by each step's local derivative as you pass it.

Each local derivative is evaluated at the value that step received on the way forward. The slope of $u^2$ is $2u$, so you cannot compute it without knowing $u$. This is why training a network keeps the intermediate values in memory.`,
      equations: chainRuleEquations,
      labId: 'chain-rule',
      tryThis:
        'Move x to -0.5. Then u is 0, the outer slope is 0, and dy/dx is 0 although du/dx is still 2. Next, choose the Saturated preset: the sigmoid is so flat there that dy/dx is about 0.013.',
    },
    {
      id: 'toward-backpropagation',
      title: 'Longer chains',
      body: `
With three steps you multiply three local derivatives, and with a hundred you multiply a hundred. If many of them are smaller than 1, the product shrinks toward zero. If many are larger than 1, it grows very large. These are the *vanishing* and *exploding gradient* problems of deep networks.

A network is a large graph of such steps. When one value feeds several others, the derivatives coming back along each path are added. *Backpropagation* is the chain rule applied across the whole graph, from the loss back to every weight, reusing each intermediate result once.`,
      advanced: `
With vectors in place of single numbers, each local derivative becomes a [Jacobian](/learn/gradients), and the product becomes a matrix product:

$$\\frac{\\partial \\mathbf{y}}{\\partial \\mathbf{x}} = \\frac{\\partial \\mathbf{y}}{\\partial \\mathbf{u}}\\,\\frac{\\partial \\mathbf{u}}{\\partial \\mathbf{x}}$$

When the final output is a single loss, you can multiply from the output side so that you only ever handle a vector. Backpropagation does this, and never builds the full Jacobians.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'compute',
      question: 'For y = (3x + 1)², what is dy/dx at x = 1?',
      answer: 24,
      tolerance: 0.001,
      explanation: 'u = 4, dy/du = 2u = 8 and du/dx = 3, so dy/dx = 8 × 3 = 24.',
    },
    {
      kind: 'choice',
      id: 'sine',
      question: 'What is the derivative of sin(x²)?',
      options: ['cos(x²) × 2x', 'cos(2x) × x²', 'cos(x²) + 2x'],
      answer: 0,
      explanation:
        'The outer slope is cos, evaluated at u = x², and the inner slope is 2x. The two are multiplied.',
    },
    {
      kind: 'choice',
      id: 'stored-values',
      question: 'Why does the backward pass need the values from the forward pass?',
      options: [
        'To repeat the forward pass in reverse order',
        'Local derivatives are evaluated at those values',
        'To check that the output has not overflowed',
      ],
      answer: 1,
      explanation:
        'A slope such as 2u or cos u depends on where you are, which is the value computed on the way forward.',
    },
  ],
};
