import type { Topic } from '../types';

export const topics: Topic[] = [
  {
    slug: 'transformer-vs-mamba',
    title: 'Transformer and Mamba, compared',
    summary:
      'How each one mixes positions, what it keeps between tokens, and how work and memory grow.',
    aliases: [
      'Transformer vs Mamba',
      'attention vs state-space',
      'comparison',
      'linear time',
      'hybrid model',
    ],
    category: 'Comparison',
    difficulty: 'advanced',
    minutes: 14,
    playground: { path: '/compare/transformer-vs-mamba', labId: 'architecture-side-by-side' },
    prerequisites: ['transformer-block', 'mamba-block', 'kv-cache'],
    related: ['attention-complexity', 'selective-scan', 'flash-attention'],
  },
];
