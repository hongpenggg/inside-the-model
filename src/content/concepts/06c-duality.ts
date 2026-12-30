import type { Concept } from '../types';

export const concepts: Concept[] = [
  {
    slug: 'state-space-duality',
    title: 'State space duality',
    definition:
      'When $A_t$ is a scalar times the identity, a selective state-space layer can be computed as a recurrence or as the matrix $L \\circ CB^{\\top}$, where $L$ holds products of decays. Introduced with Mamba-2. The matrix resembles causal linear attention with a data-dependent decay; it has no softmax.',
    group: 'State-space models',
    prerequisites: ['selective-scan'],
    related: ['attention', 'causal-mask', 'recurrence'],
    topics: ['state-space-duality'],
  },
];
