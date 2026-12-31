import type { LessonDefinition } from '../../types';
import { miniBatchEquations } from '../../equations/optimization';

export const lesson: LessonDefinition = {
  slug: 'stochastic-gradients',
  objectives: [
    'Explain why a mini-batch gradient is an estimate',
    'Predict how noise changes with batch size',
    'Count the updates in an epoch',
  ],
  sections: [
    {
      id: 'estimate',
      title: 'You rarely need all the data for one step',
      body: `
The loss is usually an average over training examples, so its gradient is an average too. Computing it over millions of examples for one small step is wasteful.

Instead, take a random **mini-batch** and average over that. The result points roughly downhill. Strictly, *stochastic gradient descent* uses one example at a time, though the name is commonly used for any mini-batch size.

One pass through all the examples is an **epoch**. With 64 examples and batches of 8 there are 8 updates per epoch.`,
      equations: miniBatchEquations,
      labId: 'batch-size',
      tryThis:
        'Compare the three presets. All 64 gives a smooth path. One example wanders, because each step follows a single point of the data.',
    },
    {
      id: 'noise',
      title: 'How much noise',
      body: `
The lab fits $y = wx + b$ to 64 examples. At its starting point, the typical distance between a batch gradient and the full gradient is 4.82 for one example and 1.05 for 16.

Averaging more examples reduces the noise, roughly as one over the square root of the batch size. Four times the batch costs four times the work and only about halves the noise.`,
      advanced: `
The exact figure for batches drawn without replacement from $n$ examples is $\\sigma\\sqrt{(n-B)/(B(n-1))}$, where $\\sigma$ is the spread of single-example gradients. It reaches zero when $B = n$.`,
    },
    {
      id: 'near-the-end',
      title: 'Noise near the minimum',
      body: `
Far from the minimum the full gradient is large and noise hardly matters. Close to it the full gradient is small, and the noise takes over: with a fixed learning rate the point keeps jiggling around the best fit instead of settling.

A smaller learning rate, a larger batch or a [decaying schedule](/learn/training-stability) reduces the jiggle.`,
      labId: 'batch-size',
      labConfig: { batch: 1, steps: 200 },
      tryThis:
        'The loss chart uses a scale of powers of ten. After 200 steps the full batch is far closer to the best fit than the single-example run, which keeps bouncing.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'updates',
      question: 'You have 1000 examples and a batch size of 32. How many updates make one epoch?',
      answer: 32,
      tolerance: 0.001,
      explanation:
        'There are 31 full batches and one of 8, so 32 updates, unless the last partial batch is dropped.',
    },
    {
      kind: 'choice',
      id: 'quarter',
      question: 'You make the batch four times larger. Roughly what happens to the gradient noise?',
      options: ['It halves', 'It falls to a quarter', 'It stays the same'],
      answer: 0,
      explanation: 'Noise falls with the square root of the batch size, and the root of 4 is 2.',
    },
  ],
};
