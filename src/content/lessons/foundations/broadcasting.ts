import type { LessonDefinition } from '../../types';
import { broadcastEquations } from '../../equations/tensors';

export const lesson: LessonDefinition = {
  slug: 'broadcasting',
  objectives: [
    'Apply the right-aligned rule to any two shapes',
    'Say which values are reused to produce a given output',
    'Spot a broadcast that runs without error but is not what you meant',
  ],
  sections: [
    {
      id: 'why',
      title: 'Combining tensors of different shapes',
      body: `
Adding two tensors element by element needs matching shapes. Often they do not match: you have a matrix with one row per example and a single *bias* vector to add to every row.

*Broadcasting* handles this by reading the smaller tensor repeatedly, as if it had been copied to the larger shape. No copy is made in memory.`,
      labId: 'broadcasting',
      labConfig: { shapeA: [3, 4], shapeB: [4] },
      tryThis:
        'Select any result cell. The value from B depends only on the column, because B is reused for every row.',
    },
    {
      id: 'rule',
      title: 'Line the shapes up from the right',
      body: `
Write the two shapes one above the other so that their last axes line up. A shape with fewer axes is treated as if it had extra axes of size 1 on the left.

At each position the sizes must be equal, or one of them must be 1. A size of 1 is stretched to match the other. If neither holds, the operation is an error.

So [3, 4] and [4] work, because the 4s line up. [3, 4] and [3] do not, because the last axes are 4 and 3.`,
      equations: broadcastEquations,
      labId: 'broadcasting',
      labConfig: { shapeA: [3, 4], shapeB: [3] },
      tryThis:
        'These shapes clash at axis −1. Change the rank of B to 2 and set its sizes to 3 and 1. It now works, with shape [3, 4].',
    },
    {
      id: 'surprises',
      title: 'Valid is not the same as intended',
      body: `
Both operands can be stretched at once. A column of shape [3, 1] plus a vector of shape [3] gives a [3, 3] matrix: every element paired with every other.

This is useful when you want all pairs. It is a common bug when you wanted three sums, for example when comparing predictions of shape [n, 1] with targets of shape [n]. Check the shape of a result, not only that the code ran.`,
      labId: 'broadcasting',
      labConfig: { shapeA: [3, 1], shapeB: [3] },
      tryThis: 'Three values plus three values give nine results here, with shape [3, 3].',
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'result-shape',
      question: 'What shape results from adding [2, 1, 3] and [4, 1]?',
      options: ['[2, 4, 3]', '[2, 1, 3]', 'It is an error'],
      answer: 0,
      explanation:
        'From the right: 3 and 1 give 3, then 1 and 4 give 4, then 2 and a missing axis give 2.',
    },
    {
      kind: 'choice',
      id: 'clash',
      question: 'Which pair of shapes cannot be broadcast?',
      options: ['[5, 1] and [1, 7]', '[5, 4] and [5]', '[5, 4] and [4]'],
      answer: 1,
      explanation: 'The last axes are 4 and 5, which differ and neither is 1.',
    },
  ],
};
