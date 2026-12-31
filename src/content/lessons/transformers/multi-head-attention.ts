import { multiHeadEquation } from '../../equations/attention';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'multi-head-attention',
  objectives: [
    'Follow the shapes through splitting, per-head attention and concatenation',
    'Say which head counts are possible for a given width in the equal-width setup',
    'Count the parameters of a multi-head layer',
  ],
  sections: [
    {
      id: 'why',
      title: 'More than one set of weights per token',
      body: `
One attention operation gives each query a single row of weights, and every part of its output is averaged with that same row. With several **heads**, each has its own projections and its own weights, so one head can average over some tokens while another averages over others. What a head ends up doing is decided by training, not by design.`,
    },
    {
      id: 'mechanics',
      title: 'Split, attend, join, mix',
      body: `
With $h$ heads and model width $d_{model}$, the usual choice is $d_k = d_v = d_{model}/h$. Each head works in $d_k$ dimensions. The $h$ outputs, each $[n, d_v]$, are placed side by side to make $[n, d_{model}]$, then multiplied by $W^O$, which is the only step that lets heads exchange information.

$d_{model}$ must divide evenly by $h$. A width of 8 allows 1, 2 or 4 heads here, not 3. Other designs can choose $d_k$ freely, at the cost of a different $W^O$ shape.`,
      equations: [{ ...multiHeadEquation, title: 'The formula with h heads' }],
      labId: 'multi-head',
      tryThis:
        'At width 8, switch from 1 head to 2 to 4. The parameter count stays at 256. Then choose 3 and read why it is not possible.',
    },
    {
      id: 'count',
      title: 'Counting parameters',
      body: `
Without biases, each head has three $d_{model} \\times d_k$ matrices. All $h$ heads together have $3\\,h\\,d_{model}\\,d_k = 3\\,d_{model}^2$ numbers, and $W^O$ adds $d_{model}^2$. The total $4\\,d_{model}^2$ does not depend on $h$.

For the base model of the original paper, $d_{model} = 512$ and $h = 8$, so $d_k = 64$ and the total is $4 \\times 512^2 = 1{,}048{,}576$. Because each head is narrower, the total computation is close to that of one full-width head.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'dk',
      question: 'With d_model = 768 and 12 heads in the equal-width setup, what is d_k?',
      answer: 64,
      tolerance: 0,
      explanation: '768 / 12 = 64.',
    },
    {
      kind: 'choice',
      id: 'mix',
      question: 'Which step combines information from different heads?',
      options: [
        'Multiplying the joined outputs by the output matrix',
        'Concatenating the head outputs side by side',
        'Taking the softmax across the keys in each head',
      ],
      answer: 0,
      explanation:
        'Concatenation only places numbers next to each other. The output matrix takes weighted sums across them.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Section 3.2.2 defines multi-head attention, the equal-width choice and the remark on total computational cost.',
    },
  ],
  lastReviewed: '2026-12-30',
};
