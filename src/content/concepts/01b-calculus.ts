import type { Concept } from '../types';

export const concepts: Concept[] = [
  {
    slug: 'derivative',
    title: 'Derivative',
    definition:
      "How fast a function's output changes per unit change of its input, written $f'(x)$. On a graph it is the slope of the tangent line. It does not exist at corners or where the function is undefined.",
    group: 'Calculus',
    prerequisites: [],
    related: ['finite-difference'],
    topics: ['derivatives'],
  },
  {
    slug: 'finite-difference',
    title: 'Finite difference',
    definition:
      'A numerical estimate of a derivative from function values, such as $(f(x+h)-f(x-h))/2h$. It is used to check derivatives computed by other means. A very small $h$ loses accuracy to rounding.',
    group: 'Calculus',
    prerequisites: ['derivative'],
    related: [],
    topics: ['derivatives'],
  },
  {
    slug: 'partial-derivative',
    title: 'Partial derivative',
    definition:
      'The derivative with respect to one input while all the others are held fixed, written $\\partial f/\\partial x$.',
    group: 'Calculus',
    prerequisites: ['derivative'],
    related: [],
    topics: ['gradients'],
  },
  {
    slug: 'gradient',
    title: 'Gradient',
    definition:
      'The vector of all partial derivatives, $\\nabla f$. It points in the direction of steepest increase, and its length is the slope in that direction. Training moves weights against the gradient of the loss.',
    group: 'Calculus',
    prerequisites: ['partial-derivative', 'vector'],
    related: ['dot-product'],
    topics: ['gradients'],
  },
  {
    slug: 'chain-rule',
    title: 'Chain rule',
    definition:
      'The derivative of a composition is the product of the local derivatives: $\\frac{dy}{dx}=\\frac{dy}{du}\\frac{du}{dx}$. Backpropagation applies it across a whole network.',
    group: 'Calculus',
    prerequisites: ['derivative'],
    related: [],
    topics: ['chain-rule'],
  },
  {
    slug: 'jacobian',
    title: 'Jacobian',
    definition:
      'The matrix of all partial derivatives of a function with several outputs: one row per output and one column per input.',
    group: 'Calculus',
    prerequisites: ['partial-derivative'],
    related: ['gradient'],
    topics: ['gradients'],
  },
];
