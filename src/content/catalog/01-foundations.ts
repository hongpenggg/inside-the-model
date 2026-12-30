import type { Topic } from '../types';

export const topics: Topic[] = [
  {
    slug: 'vectors',
    title: 'Vectors and geometry',
    summary: 'Length, direction, and how the dot product measures alignment.',
    aliases: ['dot product', 'norm', 'magnitude', 'cosine similarity', 'projection', 'angle'],
    category: 'Mathematical foundations',
    difficulty: 'foundation',
    minutes: 12,
    playground: { path: '/playground/matrix-lab', labId: 'vector-geometry' },
    prerequisites: [],
    related: [],
  },
];
