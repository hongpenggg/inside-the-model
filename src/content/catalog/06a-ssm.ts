import type { Topic } from '../types';

const lab = (labId: string) => ({ path: '/playground/state-space', labId });

export const topics: Topic[] = [
  {
    slug: 'state-space-models',
    title: 'State-space models',
    summary: 'A small state carried along a sequence: its equations, its kernel and its stability.',
    aliases: ['SSM', 'state space', 'recurrence', 'ABCD matrices', 'impulse response', 'S4'],
    category: 'State-space models',
    difficulty: 'intermediate',
    minutes: 14,
    playground: lab('state-evolution'),
    prerequisites: ['matrix-multiplication', 'derivatives'],
    related: ['discretization', 'selective-state-space-models'],
  },
  {
    slug: 'discretization',
    title: 'Discretization',
    summary: 'Turn a continuous system into one-step matrices, and see what each rule assumes.',
    aliases: ['zero-order hold', 'ZOH', 'forward Euler', 'bilinear', 'Tustin', 'step size'],
    category: 'State-space models',
    difficulty: 'intermediate',
    minutes: 12,
    playground: lab('discretization'),
    prerequisites: ['state-space-models'],
    related: ['selective-scan'],
  },
];
