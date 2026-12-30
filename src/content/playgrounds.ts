import type { Playground } from './types';

export const playgrounds: Playground[] = [
  {
    path: '/playground/matrix-lab',
    title: 'Matrix lab',
    summary: 'Drag vectors and edit matrices to see what linear algebra does to space.',
    category: 'Mathematical foundations',
    labs: [{ id: 'vector-geometry', label: 'Vectors' }],
  },
  {
    path: '/playground/attention',
    title: 'Self-attention',
    summary: 'Pick a token and follow its query through scores, weights and output.',
    category: 'Transformers',
    labs: [{ id: 'attention-threads', label: 'Attention at a glance' }],
  },
];
