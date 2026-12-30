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
  {
    path: '/playground/loss-functions',
    title: 'Loss functions',
    summary: 'Change predictions by hand and see each loss, its parts and its gradient.',
    category: 'Loss functions',
    labs: [
      { id: 'loss-mse', label: 'Squared error' },
      { id: 'loss-mae', label: 'Absolute error' },
      { id: 'loss-bce', label: 'Binary cross entropy' },
      { id: 'loss-cross-entropy', label: 'Cross entropy' },
      { id: 'loss-nll', label: 'Log-likelihood' },
      { id: 'loss-kl-divergence', label: 'KL divergence' },
      { id: 'loss-info-nce', label: 'InfoNCE' },
      { id: 'loss-hinge', label: 'Hinge' },
    ],
  },
  {
    path: '/playground/neural-network',
    title: 'Neural network lab',
    summary: 'Follow numbers through neurons forwards, and gradients through them backwards.',
    category: 'Neural networks',
    labs: [
      { id: 'dense-layer', label: 'Dense layer' },
      { id: 'activation-functions', label: 'Activations' },
      { id: 'forward-pass', label: 'Forward pass' },
      { id: 'backpropagation', label: 'Backpropagation' },
    ],
  },
  {
    path: '/playground/gradient-descent',
    title: 'Gradient descent lab',
    summary: 'Watch optimizers move across loss surfaces, and see what goes wrong and why.',
    category: 'Optimization',
    labs: [
      { id: 'descent-2d', label: 'Surface' },
      { id: 'descent-1d', label: 'Curve' },
      { id: 'optimizer-comparison', label: 'Compare optimizers' },
      { id: 'batch-size', label: 'Batch size' },
      { id: 'schedules', label: 'Schedules and clipping' },
      { id: 'gradient-flow', label: 'Gradient flow' },
    ],
  },
];
