import type { Topic } from '../types';

const path = '/playground/loss-functions';

export const topics: Topic[] = [
  {
    slug: 'regression-losses',
    title: 'Regression losses',
    summary:
      'Squared and absolute error, what each does with an outlier, and hinge for comparison.',
    aliases: [
      'mse',
      'mae',
      'mean squared error',
      'mean absolute error',
      'l1',
      'l2',
      'hinge',
      'loss function',
    ],
    category: 'Loss functions',
    difficulty: 'foundation',
    minutes: 12,
    playground: { path, labId: 'loss-mse' },
    prerequisites: ['derivatives'],
    related: ['cross-entropy'],
  },
  {
    slug: 'cross-entropy',
    title: 'Cross entropy',
    summary:
      'The loss for classifiers: binary, categorical and negative log-likelihood, from logits.',
    aliases: [
      'bce',
      'binary cross entropy',
      'log loss',
      'nll',
      'negative log likelihood',
      'logits',
    ],
    category: 'Loss functions',
    difficulty: 'foundation',
    minutes: 15,
    playground: { path, labId: 'loss-cross-entropy' },
    prerequisites: ['softmax', 'derivatives'],
    related: ['kl-divergence', 'regression-losses'],
  },
  {
    slug: 'kl-divergence',
    title: 'KL divergence',
    summary: 'How far one distribution is from another, and why the order matters.',
    aliases: ['kullback leibler', 'relative entropy', 'distillation', 'entropy'],
    category: 'Loss functions',
    difficulty: 'intermediate',
    minutes: 12,
    playground: { path, labId: 'loss-kl-divergence' },
    prerequisites: ['cross-entropy'],
    related: [],
  },
  {
    slug: 'contrastive-loss',
    title: 'Contrastive loss',
    summary: 'InfoNCE: pull matching embeddings together by telling them apart from the rest.',
    aliases: ['infonce', 'contrastive learning', 'embeddings', 'cpc', 'clip', 'temperature'],
    category: 'Loss functions',
    difficulty: 'advanced',
    minutes: 14,
    playground: { path, labId: 'loss-info-nce' },
    prerequisites: ['cross-entropy', 'vectors'],
    related: [],
  },
];
