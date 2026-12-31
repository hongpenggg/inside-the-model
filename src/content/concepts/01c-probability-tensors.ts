import type { Concept } from '../types';

const probability = (c: Omit<Concept, 'group' | 'topics'> & Partial<Concept>): Concept => ({
  topics: ['softmax'],
  ...c,
  group: 'Probability',
});
const tensors = (c: Omit<Concept, 'group'>): Concept => ({ ...c, group: 'Tensors' });

export const concepts: Concept[] = [
  probability({
    slug: 'probability-distribution',
    title: 'Probability distribution',
    definition:
      'A list of numbers, one per outcome, that are all zero or more and add to 1. A classifier or language model outputs one over its classes or tokens.',
    prerequisites: [],
    related: ['softmax'],
  }),
  probability({
    slug: 'logits',
    title: 'Logits',
    definition:
      'The raw scores a model produces before softmax. They can be any real numbers, and only the differences between them affect the resulting probabilities.',
    prerequisites: ['vector'],
    related: ['softmax'],
  }),
  probability({
    slug: 'softmax',
    title: 'Softmax',
    definition:
      'Turns logits into a probability distribution by exponentiating each and dividing by the sum, $p_i = e^{z_i} / \\sum_j e^{z_j}$. Implementations subtract the largest logit first to avoid overflow.',
    prerequisites: ['logits', 'probability-distribution'],
    related: ['temperature', 'log-probability'],
  }),
  probability({
    slug: 'temperature',
    title: 'Temperature',
    definition:
      'A positive number that divides the logits before softmax. Below 1 it concentrates probability on the largest logit, and above 1 it spreads probability more evenly.',
    prerequisites: ['softmax'],
    related: ['entropy'],
    topics: ['softmax', 'text-generation'],
  }),
  probability({
    slug: 'log-probability',
    title: 'Log probability',
    definition:
      'The natural logarithm of a probability, so it is zero or negative. Adding log probabilities replaces multiplying probabilities, which would quickly round to zero.',
    prerequisites: ['probability-distribution'],
    related: ['softmax'],
  }),
  probability({
    slug: 'entropy',
    title: 'Entropy',
    definition:
      'The average surprise of a distribution, $H(p) = -\\sum_i p_i \\log p_i$. It is 0 when one outcome is certain and largest when all outcomes are equally likely.',
    prerequisites: ['log-probability'],
    related: ['temperature'],
  }),
  tensors({
    slug: 'tensor',
    title: 'Tensor',
    definition:
      'A block of numbers arranged along any number of axes. Scalars, vectors and matrices are tensors of rank 0, 1 and 2.',
    prerequisites: ['vector'],
    related: ['axis'],
    topics: ['tensors'],
  }),
  tensors({
    slug: 'axis',
    title: 'Axis',
    definition:
      'One direction along which a tensor is indexed, such as batch, sequence position or feature. The shape lists the size of every axis, and the number of axes is the rank.',
    prerequisites: ['tensor'],
    related: ['reshape'],
    topics: ['tensors'],
  }),
  tensors({
    slug: 'reshape',
    title: 'Reshape',
    definition:
      'Groups the same flat list of values into a different shape. It differs from a transpose or permute, which reorders axes and therefore changes the order of the values.',
    prerequisites: ['axis'],
    related: ['broadcasting'],
    topics: ['tensors'],
  }),
  tensors({
    slug: 'broadcasting',
    title: 'Broadcasting',
    definition:
      'Combining tensors of different shapes by lining the shapes up from the right and reading size-1 or missing axes repeatedly. At each position the sizes must be equal or one of them must be 1.',
    prerequisites: ['axis'],
    related: ['reshape'],
    topics: ['broadcasting'],
  }),
];
