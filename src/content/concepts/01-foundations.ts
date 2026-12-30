import type { Concept } from '../types';

export const concepts: Concept[] = [
  {
    slug: 'vector',
    title: 'Vector',
    definition:
      'An ordered list of numbers. It can be read as a point in space or as an arrow with a length and a direction. Models represent words, images and hidden states as vectors.',
    group: 'Linear algebra',
    prerequisites: [],
    related: [],
    topics: ['vectors'],
  },
  {
    slug: 'dot-product',
    title: 'Dot product',
    definition:
      'The sum of the products of matching components, $\\mathbf{a}\\cdot\\mathbf{b}=\\sum_i a_i b_i$. It is positive when two vectors point in similar directions, zero when they are orthogonal and negative when they oppose.',
    group: 'Linear algebra',
    prerequisites: ['vector'],
    related: [],
    topics: ['vectors'],
  },
];
