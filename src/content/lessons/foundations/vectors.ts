import type { LessonDefinition } from '../../types';
import { dotAndCosineEquations } from '../../equations/vectors';

export const lesson: LessonDefinition = {
  slug: 'vectors',
  objectives: [
    'Read a vector both as a list of numbers and as an arrow',
    'Compute a dot product by hand and predict its sign from the angle',
    'Say when cosine similarity is a better measure than the dot product',
  ],
  sections: [
    {
      id: 'numbers-and-arrows',
      title: 'A list of numbers is also an arrow',
      body: `
A vector is an ordered list of numbers. With two numbers you can draw it as an arrow from the origin: $[3, 1]$ goes three steps right and one step up.

Models use the same object with hundreds or thousands of components. You cannot draw those, but length, direction and angle are calculated by the same formulas, so the intuition you build in two dimensions still holds.

The *length*, or norm, comes from Pythagoras: $\\|\\mathbf{a}\\| = \\sqrt{a_1^2 + a_2^2}$. Adding two vectors adds matching components, which places one arrow at the tip of the other. Multiplying by a number stretches the arrow, and a negative number also flips it.`,
    },
    {
      id: 'dot-product',
      title: 'The dot product measures agreement',
      body: `
To take a dot product, multiply matching components and add the results. For $[3, 1]$ and $[2, 3]$ that is $3 \\times 2 + 1 \\times 3 = 9$.

The result is large and positive when the arrows point the same way, zero when they are at right angles, and negative when they point apart. Attention scores, the output of a neuron and every entry of a matrix product are all dot products.`,
      equations: dotAndCosineEquations,
      labId: 'vector-geometry',
      tryThis:
        'Move b until the dot product is exactly 0. Then double the length of a without turning it. Does the dot product change?',
      advanced: `
The teal arrow is the *projection* of $\\mathbf{a}$ onto $\\mathbf{b}$: the part of $\\mathbf{a}$ that lies along $\\mathbf{b}$.

$$\\operatorname{proj}_{\\mathbf{b}}(\\mathbf{a}) = \\frac{\\mathbf{a}\\cdot\\mathbf{b}}{\\mathbf{b}\\cdot\\mathbf{b}}\\,\\mathbf{b}$$

What is left over, $\\mathbf{a} - \\operatorname{proj}_{\\mathbf{b}}(\\mathbf{a})$, is orthogonal to $\\mathbf{b}$.`,
    },
    {
      id: 'direction-only',
      title: 'When only direction matters',
      body: `
A long vector gives large dot products with almost everything. If you want to compare direction alone, divide by both lengths. The result is *cosine similarity*, which always lies between $-1$ and $1$.

A zero vector has no direction, so its cosine similarity with anything is undefined. Library functions usually avoid the division by zero by adding a tiny constant, which returns 0 rather than an error.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'compute-dot',
      question: 'What is the dot product of [1, −2, 3] and [4, 1, 2]?',
      answer: 8,
      tolerance: 0.001,
      explanation: '1 × 4 + (−2) × 1 + 3 × 2 = 4 − 2 + 6 = 8.',
    },
    {
      kind: 'choice',
      id: 'scaling',
      question: 'You double the length of a. What happens to a · b and to the cosine similarity?',
      options: [
        'Both double',
        'The dot product doubles and the cosine stays the same',
        'Neither changes',
      ],
      answer: 1,
      explanation:
        'The dot product scales with length. Cosine similarity divides that length back out, so it depends only on direction.',
    },
  ],
};
