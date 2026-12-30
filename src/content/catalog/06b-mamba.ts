import type { Topic } from '../types';

const lab = (labId: string) => ({ path: '/playground/mamba', labId });

export const topics: Topic[] = [
  {
    slug: 'selective-state-space-models',
    title: 'Selective state-space models',
    summary: 'Let the step size, input map and readout of a state-space model depend on the input.',
    aliases: ['selective SSM', 'S6', 'selectivity', 'input-dependent parameters', 'delta B C'],
    category: 'State-space models',
    difficulty: 'advanced',
    minutes: 12,
    playground: lab('selective-scan'),
    prerequisites: ['state-space-models', 'discretization', 'activation-functions'],
    related: ['selective-scan', 'mamba-block'],
  },
  {
    slug: 'selective-scan',
    title: 'The selective scan',
    summary:
      'The recurrence that Mamba runs along a sequence, step by step and as a parallel tree.',
    aliases: ['selective scan', 'recurrence', 'parallel scan', 'discretization', 'hidden state'],
    category: 'State-space models',
    difficulty: 'advanced',
    minutes: 14,
    playground: lab('selective-scan'),
    prerequisites: ['selective-state-space-models'],
    related: ['mamba-block'],
  },
  {
    slug: 'mamba-block',
    title: 'The Mamba block',
    summary: 'Projections, a causal convolution, a selective scan and a gate, with every shape.',
    aliases: ['Mamba', 'Mamba-1', 'gated branch', 'causal convolution'],
    category: 'State-space models',
    difficulty: 'advanced',
    minutes: 14,
    playground: lab('mamba-block'),
    prerequisites: ['selective-scan'],
    related: ['selective-state-space-models', 'state-space-duality', 'transformer-vs-mamba'],
  },
];
