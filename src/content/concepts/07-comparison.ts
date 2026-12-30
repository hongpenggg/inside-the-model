import type { Concept } from '../types';

const c = (
  slug: string,
  title: string,
  definition: string,
  prerequisites: string[],
  related: string[],
): Concept => ({
  slug,
  title,
  definition,
  group: 'Comparison',
  prerequisites,
  related,
  topics: ['transformer-vs-mamba'],
});

export const concepts: Concept[] = [
  c(
    'sequence-mixing',
    'Sequence mixing',
    'The part of a model that lets information move from one position to another. Self-attention does it with a weighted sum over positions; a state-space layer does it through a state that is updated position by position. A feed-forward network does not mix positions.',
    ['self-attention'],
    ['mamba', 'recurrent-state-memory'],
  ),
  c(
    'recurrent-state-memory',
    'Recurrent state as memory',
    'A layer that reads a sequence one position at a time and keeps a state of fixed size. The memory needed between tokens does not grow, and everything about earlier tokens that can affect later outputs has to fit in that state.',
    ['selective-scan'],
    ['kv-cache', 'sequence-mixing'],
  ),
  c(
    'linear-time-scaling',
    'Linear-time scaling',
    'Work that grows in proportion to the sequence length: twice the tokens, twice the operations. It says how a cost grows, not how large it is at a given length or how long it takes on a machine.',
    [],
    ['computational-complexity', 'recurrent-state-memory'],
  ),
];
