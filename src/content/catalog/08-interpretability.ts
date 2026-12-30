import type { Topic } from '../types';

const lab = (labId: string) => ({ path: '/interpretability', labId });

export const topics: Topic[] = [
  {
    slug: 'inspecting-activations',
    title: 'Inspecting activations',
    summary: 'Record what each unit does over a dataset, and see which units move together.',
    aliases: ['activation profile', 'neuron', 'co-activation', 'correlation', 'interpretability'],
    category: 'Interpretability',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('activations'),
    prerequisites: ['activation-functions', 'training-a-network'],
    related: ['feature-visualization', 'ablation'],
  },
  {
    slug: 'feature-visualization',
    title: 'Feature visualization',
    summary: 'Use gradient ascent on the input to find what drives a unit up.',
    aliases: ['activation maximisation', 'activation maximization', 'gradient ascent on the input'],
    category: 'Interpretability',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('feature-visualization'),
    prerequisites: ['inspecting-activations', 'gradients'],
    related: ['attribution'],
  },
  {
    slug: 'ablation',
    title: 'Ablation',
    summary: 'Switch a unit or an input off and measure what the network loses.',
    aliases: ['knock out', 'zero ablation', 'mean ablation', 'unit importance'],
    category: 'Interpretability',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('ablation'),
    prerequisites: ['inspecting-activations'],
    related: ['attribution'],
  },
  {
    slug: 'attribution',
    title: 'Input attribution',
    summary:
      'Split one output into a share for each input, and see what each method can and cannot say.',
    aliases: [
      'integrated gradients',
      'saliency',
      'gradient times input',
      'occlusion',
      'feature importance',
    ],
    category: 'Interpretability',
    difficulty: 'advanced',
    minutes: 13,
    playground: lab('attribution'),
    prerequisites: ['gradients', 'inspecting-activations'],
    related: ['ablation', 'attention-is-not-explanation'],
  },
  {
    slug: 'attention-is-not-explanation',
    title: 'Attention weights are not an explanation by themselves',
    summary:
      'Why a large weight need not mean a large effect, and what the research debate concluded and left open.',
    aliases: [
      'attention maps',
      'faithfulness',
      'attention visualization',
      'interpreting attention',
    ],
    category: 'Interpretability',
    difficulty: 'advanced',
    minutes: 10,
    playground: lab('attention-patterns'),
    prerequisites: ['attribution', 'self-attention'],
    related: ['ablation', 'multi-head-attention'],
  },
];
