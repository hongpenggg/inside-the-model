import type { Topic } from '../types';

export const topics: Topic[] = [
  {
    slug: 'state-space-duality',
    title: 'State space duality',
    summary:
      'Why a scalar-decay state-space model is also a structured attention-like matrix, and what Mamba-2 changed.',
    aliases: ['SSD', 'Mamba-2', 'duality', 'linear attention', 'semiseparable matrix'],
    category: 'State-space models',
    difficulty: 'advanced',
    minutes: 14,
    playground: { path: '/playground/state-space', labId: 'state-space-duality' },
    prerequisites: ['selective-scan', 'self-attention'],
    related: ['mamba-block', 'causal-masking', 'state-space-models'],
  },
];
