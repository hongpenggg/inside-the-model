import { maskedAttentionEquation } from '../../equations/attention';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'causal-masking',
  objectives: [
    'Write the causal mask for a short sequence',
    'Explain why minus infinity before the softmax gives a weight of exactly 0',
    'Say what a causal mask makes possible during training',
  ],
  sections: [
    {
      id: 'mask',
      title: 'Removing pairs before the softmax',
      body: `
A mask $M$ is added to the scaled scores. Where $M$ is 0 nothing changes. Where it is $-\\infty$ the score becomes $-\\infty$, and since $e^{-\\infty} = 0$ that key gets a weight of exactly 0. The remaining weights in the row still sum to 1.

Setting weights to 0 *after* the softmax would not be the same: the row would no longer sum to 1.`,
      equations: [maskedAttentionEquation],
    },
    {
      id: 'causal',
      title: 'No looking ahead',
      body: `
A language model predicts the next token from the tokens before it. The **causal mask** gives position $i$ the keys $0$ to $i$ only: $M_{ij} = 0$ if $j \\le i$ and $-\\infty$ otherwise. It is a lower triangle of zeros.

In the sentence below, the first "the" can only see itself, so its weight is 100%. "dog" can see "the" and itself, with weights of 8.2% and 91.8%.`,
      labId: 'self-attention',
      labConfig: { sentence: 'the dog saw the cat', mask: 'causal' },
      tryThis:
        'Select "dog", then change the last word of the sentence. Its weights and output stay the same, because the causal mask hides later tokens. Set the mask to None and try again.',
    },
    {
      id: 'parallel',
      title: 'One pass, many training examples',
      body: `
During training the whole text is already known. One forward pass with a causal mask produces, at every position, a prediction of the following token that used no later token. A sequence of 100 tokens therefore gives 99 next-token targets at once, instead of 99 separate passes.

When the model generates text, tokens do not exist until they are sampled, so they are produced one at a time. That is where a [key-value cache](/learn/kv-cache) helps.`,
    },
    {
      id: 'padding',
      title: 'Padding',
      body: `
Sequences in a batch are often filled out to a common length with a padding token. A **padding mask** removes those keys, so real tokens do not attend to filler. A decoder can need both masks, and adding them does that: a pair is removed if either mask removes it.

A query whose keys are all removed has no defined softmax. This can happen to a padding position itself. Its output is ignored in the loss, but the NaN it can produce is not harmless if it spreads, so implementations handle it. The "Nothing to attend to" preset shows the case.`,
      labId: 'self-attention',
      labConfig: { sentence: 'a cat sat <pad> <pad>', mask: 'padding', padding: [3, 4] },
      tryThis: 'Select "cat" and check that both padding columns say "masked".',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'count',
      question:
        'With a causal mask on a sequence of 5 tokens, how many of the 25 query-key pairs are kept?',
      answer: 15,
      tolerance: 0,
      explanation: 'Row i keeps i keys for i from 1 to 5: 1 + 2 + 3 + 4 + 5 = 15.',
    },
    {
      kind: 'choice',
      id: 'where',
      question: 'Where is the mask applied?',
      options: [
        'To the weights, after the softmax has run',
        'To the value vectors, before they are averaged',
        'To the scores, before the softmax is taken',
      ],
      answer: 2,
      explanation:
        'Adding minus infinity to a score before the softmax gives a weight of 0 and keeps each row summing to 1.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Section 3.2.3 describes masking illegal connections with minus infinity to keep the decoder autoregressive.',
    },
  ],
  lastReviewed: '2026-12-30',
};
