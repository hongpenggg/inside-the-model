import type { Topic } from '../types';

const lab = (labId: string) => ({ path: '/playground/inference', labId });

export const topics: Topic[] = [
  {
    slug: 'text-generation',
    title: 'Generating text one token at a time',
    summary: 'How a language model turns next-token scores into text, with temperature and top-k.',
    aliases: ['autoregressive generation', 'sampling', 'temperature', 'top-k', 'greedy decoding'],
    category: 'Transformers',
    difficulty: 'intermediate',
    minutes: 12,
    playground: lab('text-generation'),
    prerequisites: ['causal-masking'],
    related: ['kv-cache'],
  },
  {
    slug: 'kv-cache',
    title: 'The key-value cache',
    summary: 'Why decoding keeps old keys and values instead of computing them again.',
    aliases: ['KV cache', 'incremental decoding', 'cached attention'],
    category: 'Transformers',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('kv-cache'),
    prerequisites: ['text-generation', 'multi-head-attention'],
    related: ['attention-complexity', 'transformer-vs-mamba'],
  },
  {
    slug: 'attention-complexity',
    title: 'What attention costs',
    summary: 'Which parts of attention grow with the square of the sequence length.',
    aliases: ['computational complexity', 'memory', 'quadratic', 'FLOPs'],
    category: 'Transformers',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('attention-complexity'),
    prerequisites: ['kv-cache'],
    related: ['flash-attention', 'transformer-block', 'transformer-vs-mamba'],
  },
  {
    slug: 'flash-attention',
    title: 'FlashAttention',
    summary: 'Exact attention in tiles, so the score matrix never leaves fast memory.',
    aliases: ['tiled attention', 'IO-aware attention', 'online softmax'],
    category: 'Transformers',
    difficulty: 'advanced',
    minutes: 14,
    playground: lab('flash-attention'),
    prerequisites: ['attention-complexity'],
    related: ['kv-cache'],
  },
];
