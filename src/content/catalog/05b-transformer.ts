import type { Topic } from '../types';

const lab = (labId: string) => ({ path: '/playground/transformer', labId });

export const topics: Topic[] = [
  {
    slug: 'layer-normalization',
    title: 'Layer normalization',
    summary:
      'Rescale each token vector over its own features, before or after the residual addition.',
    aliases: ['LayerNorm', 'RMSNorm', 'pre-norm', 'post-norm', 'normalization'],
    category: 'Transformers',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('transformer-block'),
    prerequisites: ['tensors'],
    related: ['training-stability'],
  },
  {
    slug: 'feed-forward-networks',
    title: 'Feed-forward networks',
    summary: 'The position-wise network in every block, with ReLU, GELU or a SwiGLU gate.',
    aliases: ['FFN', 'MLP', 'GELU', 'SwiGLU', 'gated linear unit'],
    category: 'Transformers',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('feed-forward'),
    prerequisites: ['activation-functions'],
    related: ['layer-normalization'],
  },
  {
    slug: 'transformer-block',
    title: 'The Transformer block',
    summary: 'Attention and a feed-forward network, each added back to a residual stream.',
    aliases: ['residual connection', 'residual stream', 'skip connection', 'block'],
    category: 'Transformers',
    difficulty: 'intermediate',
    minutes: 10,
    playground: lab('transformer-block'),
    prerequisites: ['multi-head-attention', 'layer-normalization', 'feed-forward-networks'],
    related: ['self-attention'],
  },
  {
    slug: 'transformer-architecture',
    title: 'Transformer architecture',
    summary: 'Encoder-only, decoder-only and encoder-decoder models, from tokens to probabilities.',
    aliases: ['encoder', 'decoder', 'cross-attention', 'BERT', 'GPT', 'transformer'],
    category: 'Transformers',
    difficulty: 'intermediate',
    minutes: 12,
    playground: lab('architecture-explorer'),
    prerequisites: ['transformer-block', 'positional-encoding', 'softmax'],
    related: ['causal-masking', 'text-generation'],
  },
];
