import type { Concept } from '../types';

const concept = (c: Omit<Concept, 'group'>): Concept => ({ ...c, group: 'Loss functions' });

export const concepts: Concept[] = [
  concept({
    slug: 'loss-function',
    title: 'Loss function',
    definition:
      'A rule that turns predictions and targets into one number that is smaller when the predictions are better. Training follows the gradient of that number.',
    prerequisites: [],
    related: ['gradient'],
    topics: ['regression-losses'],
  }),
  concept({
    slug: 'residual',
    title: 'Residual',
    definition:
      'A prediction minus its target, $\\hat{y} - y$. The sign says which way the prediction missed and the size says by how much.',
    prerequisites: [],
    related: ['mean-squared-error', 'mean-absolute-error'],
    topics: ['regression-losses'],
  }),
  concept({
    slug: 'mean-squared-error',
    title: 'Mean squared error',
    definition:
      'The average of the squared residuals. Its gradient grows with the size of the miss, so a large error dominates both the value and the update.',
    prerequisites: ['loss-function', 'residual'],
    related: ['mean-absolute-error'],
    topics: ['regression-losses'],
  }),
  concept({
    slug: 'mean-absolute-error',
    title: 'Mean absolute error',
    definition:
      'The average of the absolute residuals. Every miss pushes with the same strength, which limits the influence of outliers. It has no derivative at an exact hit.',
    prerequisites: ['loss-function', 'residual'],
    related: ['mean-squared-error'],
    topics: ['regression-losses'],
  }),
  concept({
    slug: 'binary-cross-entropy',
    title: 'Binary cross entropy',
    definition:
      'The loss for a yes or no prediction: minus the log of the probability given to the true label. Its gradient with respect to the logit is $p - y$.',
    prerequisites: ['loss-function', 'logits'],
    related: ['cross-entropy'],
    topics: ['cross-entropy'],
  }),
  concept({
    slug: 'negative-log-likelihood',
    title: 'Negative log-likelihood',
    definition:
      'Minus the log of the probability a model gave to what actually happened. For one classification example it reads the target entry of the log-probabilities and changes its sign.',
    prerequisites: ['loss-function', 'log-probability'],
    related: ['cross-entropy'],
    topics: ['cross-entropy'],
  }),
  concept({
    slug: 'cross-entropy',
    title: 'Cross entropy',
    definition:
      '$H(P,Q) = -\\sum_i p_i \\ln q_i$: the average cost, in nats, of describing outcomes from $P$ with probabilities $Q$. With a one-hot $P$ it is $-\\ln$ of the probability of the correct class.',
    prerequisites: ['softmax', 'negative-log-likelihood'],
    related: ['binary-cross-entropy', 'kl-divergence', 'entropy'],
    topics: ['cross-entropy'],
  }),
  concept({
    slug: 'kl-divergence',
    title: 'KL divergence',
    definition:
      '$D_{\\mathrm{KL}}(P\\|Q) = \\sum_i p_i \\ln(p_i/q_i)$: the extra cost of using $Q$ when outcomes follow $P$. It is never negative, is 0 only when they match, and changes if you swap them.',
    prerequisites: ['entropy', 'cross-entropy'],
    related: [],
    topics: ['kl-divergence'],
  }),
  concept({
    slug: 'contrastive-learning',
    title: 'Contrastive learning',
    definition:
      'Learning embeddings by comparison: a matching pair should score higher than pairs that do not match. InfoNCE writes this as a cross entropy over the candidates.',
    prerequisites: ['cross-entropy', 'cosine-similarity'],
    related: ['temperature'],
    topics: ['contrastive-loss'],
  }),
  concept({
    slug: 'hinge-loss',
    title: 'Hinge loss',
    definition:
      '$\\max(0, 1 - ys)$ for a label $y$ of $-1$ or $+1$ and a score $s$. Examples beyond the margin cost nothing and give no gradient. It is the classic loss of support vector machines.',
    prerequisites: ['loss-function'],
    related: ['binary-cross-entropy'],
    topics: ['regression-losses'],
  }),
];
