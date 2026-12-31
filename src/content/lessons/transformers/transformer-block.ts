import type { LessonDefinition } from '../../types';
import { postNormEquation, preNormEquation } from '../../equations/transformer';

export const lesson: LessonDefinition = {
  slug: 'transformer-block',
  lastReviewed: '2026-12-30',
  objectives: [
    'Name the two sublayers of a block and what each does',
    'Trace the residual stream through a block',
    'Count the parameters of one block',
  ],
  sections: [
    {
      id: 'two-steps',
      title: 'Communicate, then compute',
      body: `
A **Transformer block** takes one vector per position and returns one vector per position of the same width. Because input and output have the same shape, blocks can be stacked.

It does two things in turn. [Self-attention](/learn/self-attention), usually with [several heads](/learn/multi-head-attention), lets each position gather information from others. The **feed-forward network** then transforms each position on its own.`,
      labId: 'transformer-block',
      tryThis:
        'Select Multi-head attention and look at the head weights. With the causal mask on, every entry above the diagonal is 0. Turn the mask off and they are filled.',
    },
    {
      id: 'stream',
      title: 'The residual stream',
      body: `
Neither sublayer replaces its input. Its output is **added** to what was there: $x + \\mathrm{Sublayer}(x)$. The running vector that collects these additions is often called the **residual stream**.

This gives information and gradients a direct path through the whole stack. In a pre-norm block the stream is only ever added to; in a post-norm block each addition is followed by LayerNorm, which rescales the stream.`,
      equations: [preNormEquation, postNormEquation],
      labId: 'transformer-block',
      tryThis:
        'Read the lengths table for "cat": the stream has length 2.65 on entry, 2.84 after the first residual and 4.70 after the second. Switch to Post-LayerNorm and every LayerNorm row reads 2.83.',
    },
    {
      id: 'size',
      title: 'What is inside, by size',
      body: `
Take $d_{\\text{model}} = 512$, 8 heads and $d_{ff} = 2048$, with no bias in attention.

- Attention: four 512 × 512 matrices, 1,048,576 weights.
- Feed-forward: two matrices and their biases, 2,099,712.
- Two LayerNorms: 2,048.

The feed-forward network holds about two thirds of the block. The number of heads does not change these counts, because each head works on a slice of width $d_{\\text{model}} / h = 64$.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'mixes',
      question: 'Which part of a block moves information from one position to another?',
      options: ['Self-attention', 'The feed-forward network', 'Layer normalization'],
      answer: 0,
      explanation: 'The other two work on each position separately.',
    },
    {
      kind: 'numeric',
      id: 'attention-count',
      question:
        'With d_model = 100 and no biases, how many weights are in W_Q, W_K, W_V and W_O together?',
      answer: 40000,
      tolerance: 0,
      explanation: 'Each is 100 × 100, and there are four.',
    },
    {
      kind: 'choice',
      id: 'shape',
      question: 'A block receives shape [7, 512]. What shape leaves it?',
      options: ['[7, 2048]', '[7, 7]', '[7, 512]'],
      answer: 2,
      explanation: 'The wider hidden size exists only inside the feed-forward network.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Section 3.1: the two sublayers, residual connections and post-norm ordering.',
    },
    {
      title: 'Xiong et al. (2020), On Layer Normalization in the Transformer Architecture',
      url: 'https://arxiv.org/abs/2002.04745',
      note: 'The pre-norm and post-norm block equations.',
    },
  ],
};
