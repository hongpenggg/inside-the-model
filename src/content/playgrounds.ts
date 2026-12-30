import type { Playground } from './types';

export const playgrounds: Playground[] = [
  {
    path: '/playground/matrix-lab',
    title: 'Matrix lab',
    summary: 'Drag vectors and edit matrices to see what linear algebra does to space.',
    category: 'Mathematical foundations',
    labs: [
      { id: 'vector-geometry', label: 'Vectors' },
      { id: 'matrix-transform', label: 'Matrix transformations' },
      { id: 'matrix-multiplication', label: 'Matrix multiplication' },
    ],
  },
  {
    path: '/playground/calculus',
    title: 'Calculus lab',
    summary: 'Trace slopes, follow gradients downhill and multiply them along a chain.',
    category: 'Mathematical foundations',
    labs: [
      { id: 'derivative-explorer', label: 'Derivatives' },
      { id: 'gradient-field', label: 'Gradients' },
      { id: 'chain-rule', label: 'Chain rule' },
    ],
  },
  {
    path: '/playground/attention',
    title: 'Self-attention',
    summary: 'Pick a token and follow its query through scores, weights and output.',
    category: 'Transformers',
    labs: [{ id: 'attention-threads', label: 'Attention at a glance' }],
  },
  {
    path: '/playground/tensors',
    title: 'Tensors and softmax',
    summary: 'Reshape and broadcast small tensors, and turn scores into probabilities.',
    category: 'Mathematical foundations',
    labs: [
      { id: 'softmax', label: 'Softmax' },
      { id: 'tensor-shapes', label: 'Tensor shapes' },
      { id: 'broadcasting', label: 'Broadcasting' },
    ],
  },
];
