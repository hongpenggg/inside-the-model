import { maskedAttentionEquation, projectionEquation } from '../../equations/attention';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'self-attention',
  objectives: [
    'Build queries, keys and values from token vectors with three matrices',
    'Follow the shapes from [n, d_model] to an n by n weight matrix and back to one vector per token',
    'Explain why attention weights on their own do not explain a prediction',
  ],
  sections: [
    {
      id: 'projections',
      title: 'Three views of each token',
      body: `
Start with one vector per token, stacked into $X$ with shape $[n, d_{model}]$. Three learned matrices give each token a **query** (what it is looking for), a **key** (what it can be matched on) and a **value** (what it passes on). These descriptions are a helpful picture, and the model is only ever doing matrix multiplication.

In the lab, "cat" has the vector $[1, 0.2, 0, 0.5]$. With $d_k = 2$ its query is $[2.5, 0.55]$ and its key is $[2, 0.3]$. The score of "cat" with itself is $2.5 \\times 2 + 0.55 \\times 0.3 = 5.165$, and after dividing by $\\sqrt{2}$ it is about $3.65$.`,
      equations: [projectionEquation],
    },
    {
      id: 'walkthrough',
      title: 'The nine steps',
      body: `
Step through the sentence below. The scores form an $[n, n]$ table, one row per query and one column per key. Softmax turns each row into weights that sum to 1, and each output row is the weighted average of the value rows. The output has shape $[n, d_v]$: one vector for every token, in the same order.`,
      equations: [maskedAttentionEquation],
      labId: 'self-attention',
      tryThis:
        'With "cat" selected, its weight on itself is 84.4%. Change d_k to 4 and it drops to about 73%. The wider query and key include more of the invented numbers, so the comparison changes.',
      advanced: `
This lab has one head and no output matrix, so $d_v = d_k$. Real layers use [several heads](/learn/multi-head-attention) and multiply their joined outputs by $W^O$. All positions are computed at once with matrix multiplications.`,
    },
    {
      id: 'order',
      title: 'What self-attention does not know',
      body: `
Nothing in these steps uses a token's place in the sequence. If you reorder the tokens, the outputs are reordered the same way and otherwise unchanged. Two copies of one word get identical outputs when there is no mask. Models therefore add [positional information](/learn/positional-encoding).`,
    },
    {
      id: 'not-explanation',
      title: 'Weights are not explanations',
      body: `
A large weight says that one value made up a large share of one average, in one head of one layer. It does not say why the model produced its final answer. The value may be nearly zero, later layers can ignore or cancel it, and each vector already mixes information from earlier layers.

Jain and Wallace tested this on recurrent and other non-Transformer models with attention. They found that learned weights often agreed poorly with gradient-based measures of importance, and that quite different weights could give nearly the same prediction. Wiegreffe and Pinter replied that whether attention counts as an explanation depends on what you ask an explanation to do. Treat a heatmap as a description of one computation, and test claims about behaviour by changing the input or the model.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'shape',
      question:
        'A sequence has 6 tokens, d_model is 512 and d_k is 64. How many entries does the score matrix of one head have?',
      answer: 36,
      tolerance: 0,
      explanation:
        'There is one score per query-key pair: 6 × 6 = 36. The widths affect how each score is computed, not how many there are.',
    },
    {
      kind: 'choice',
      id: 'shuffle',
      question:
        'With no mask and no positional information, you swap the first two tokens. What happens to the outputs?',
      options: [
        'The first two output rows swap and nothing else changes',
        'Every output row changes because the order changed',
        'Only the first output row changes, the others stay',
      ],
      answer: 0,
      explanation:
        'Self-attention is permutation equivariant: the weighted averages run over the same set of values.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Sections 3.2 and 3.5: the attention computation and the need for positional information.',
    },
    {
      title: 'Jain and Wallace (2019), Attention is not Explanation',
      url: 'https://arxiv.org/abs/1902.10186',
      note: 'Experiments on whether attention weights track feature importance, mainly with recurrent encoders.',
    },
    {
      title: 'Wiegreffe and Pinter (2019), Attention is not not Explanation',
      url: 'https://arxiv.org/abs/1908.04626',
      note: 'A reply arguing that the answer depends on the definition of explanation and the tests used.',
    },
  ],
  lastReviewed: '2026-12-30',
};
