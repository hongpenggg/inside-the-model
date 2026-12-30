import type { LearningPath } from './types';

export const paths: LearningPath[] = [
  {
    slug: 'mathematics-for-machine-learning',
    title: 'Mathematics for machine learning',
    summary: 'The linear algebra, calculus and probability that every later topic uses.',
    outcome: 'You can read a layer’s equation, check its shapes and say what each operation does.',
    assumes: 'high-school algebra.',
    topics: [
      'vectors',
      'matrices',
      'matrix-multiplication',
      'tensors',
      'broadcasting',
      'derivatives',
      'gradients',
      'chain-rule',
      'softmax',
    ],
  },
];
