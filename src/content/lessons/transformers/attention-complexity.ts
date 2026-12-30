import { complexityEquations } from '../../equations/inference';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'attention-complexity',
  objectives: [
    'Separate what grows with the square of the length from what grows with the length',
    'Estimate the memory of score matrices and of a key-value cache',
    'Say why an operation count does not tell you the running time',
  ],
  sections: [
    {
      id: 'pairs',
      title: 'Every token meets every token',
      body: `
Full attention computes a score for each pair of a query and a key. With $n$ tokens that is $n^2$ scores in each head. Double the length and there are four times as many.

Vaswani and colleagues give the work of a self-attention layer as $O(n^2 \\cdot d)$, where $d$ is the model width. The projections before and after attention, and the [feed-forward network](/learn/transformer-block), grow only linearly in $n$.

With 16 heads at 2 bytes per number, the score matrices of one layer take 512 MiB at 4,096 tokens and 2 GiB at 8,192 tokens.`,
      equations: complexityEquations,
      labId: 'attention-complexity',
      tryThis:
        'Move the length from 4,096 to 8,192. Score memory goes from 512 MiB to 2 GiB. The KV cache of all 32 layers goes from 512 MiB to 1 GiB.',
    },
    {
      id: 'not-time',
      title: 'Counts are not speeds',
      body: `
An operation count says how cost grows. It does not say how long anything takes. Time also depends on the hardware, on how data moves between memories, and on the software that schedules the arithmetic.

The score matrix is a clear case. Writing it out is one way to compute attention, not a requirement. [FlashAttention](/learn/flash-attention) computes the same result and keeps only a few numbers per query, while doing the same quadratic amount of arithmetic.

So quadratic *work* is a property of full attention, but quadratic *memory* is a property of an implementation.`,
      labId: 'attention-complexity',
      labConfig: { axes: 'log' },
      tryThis:
        'On log axes a quadratic quantity is a straight line that rises twice as steeply as a linear one. Compare the slopes of the two memory lines.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'double',
      question:
        'The sequence length doubles. By what factor does the number of attention scores grow?',
      answer: 4,
      tolerance: 0,
      explanation: '(2n)² = 4n².',
    },
    {
      kind: 'numeric',
      id: 'score-bytes',
      question:
        'How many megabytes (millions of bytes) are the score matrices for a batch of 2, 8 heads, 1,000 tokens, at 4 bytes per number?',
      answer: 64,
      tolerance: 0,
      explanation: '2 × 8 × 1,000 × 1,000 × 4 = 64,000,000 bytes.',
    },
    {
      kind: 'choice',
      id: 'speed',
      question: 'Two exact attention implementations do the same number of multiply-adds. Then:',
      options: [
        'they must take the same time on the same machine',
        'they can differ in time, for example because of memory traffic',
        'the one using less memory must be computing an approximation',
      ],
      answer: 1,
      explanation:
        'Moving data costs time that an operation count does not include, and saving memory need not change the result.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al., Attention Is All You Need (2017)',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Table 1 gives O(n²·d) per self-attention layer.',
    },
    {
      title: 'Kaplan et al., Scaling Laws for Neural Language Models (2020)',
      url: 'https://arxiv.org/abs/2001.08361',
      note: 'Section 2.1 counts the compute of a Transformer, including a term that grows with the context length.',
    },
    {
      title: 'Dao et al., FlashAttention (2022)',
      url: 'https://arxiv.org/abs/2205.14135',
      note: 'Exact attention with linear extra memory, and why memory traffic affects running time.',
    },
  ],
  lastReviewed: '2026-12-30',
};
