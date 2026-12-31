import { attentionEquation } from '../../equations/attention';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'attention',
  objectives: [
    'Explain attention as a soft lookup with queries, keys and values',
    'Compute attention weights and an output by hand for two keys',
    'Say why the scores are divided by the square root of the key width',
  ],
  sections: [
    {
      id: 'why',
      title: 'Each position needs information from others',
      body: `
The meaning of a word often depends on words elsewhere in the sentence. In "the animal did not cross the street because it was tired", the vector for "it" is more useful if it can take in something about "animal".

A layer that treats each token alone cannot do this. A layer that mixes neighbours with fixed weights can, but it mixes the same way for every sentence. **Attention** computes the mixing weights from the tokens themselves, so different inputs are mixed differently.`,
    },
    {
      id: 'lookup',
      title: 'A lookup that blends instead of choosing',
      body: `
A dictionary lookup takes a **query**, finds the one **key** that matches and returns its **value**. Attention does a soft version: the query is compared with every key, and every value is returned in proportion to how well its key matched.

Take two keys $[1, 0]$ and $[0, 1]$ with values $10$ and $20$, and the query $[2, 0]$. The dot products are $2$ and $0$. Dividing by $\\sqrt{2}$ gives $1.414$ and $0$, and the softmax of those is about $0.804$ and $0.196$. The result is $0.804 \\times 10 + 0.196 \\times 20 \\approx 11.96$, mostly the first value with some of the second.

In the lab below the query, key and value vectors were written by hand so that you can see different patterns.`,
      labId: 'attention-threads',
      tryThis:
        'Choose different query tokens and watch the threads. Then lower the temperature, an exploration control that is not part of the formula, and see the weights gather on one token.',
    },
    {
      id: 'scaled',
      title: 'Many queries at once',
      body: `
With many queries at once, stack them as rows of $Q$, stack the keys as rows of $K$ and the values as rows of $V$. Then $QK^\\top$ holds every query-key dot product, the softmax runs along each row, and multiplying by $V$ takes the weighted averages.`,
      equations: [{ ...attentionEquation, title: 'The formula with all queries at once' }],
    },
    {
      id: 'why-scale',
      title: 'Why divide by the square root of d_k',
      body: `
Suppose the components of a query and a key are independent random numbers with mean 0 and variance 1. Their dot product adds $d_k$ such products, so it has mean 0 and variance $d_k$. With $d_k = 64$ a typical score is around $8$ in size.

Softmax is very sharp at that size. The scores $[8, 0, 0]$ give weights of about $[0.9993, 0.0003, 0.0003]$. The gradient of the first weight with respect to its own score is $p(1-p) \\approx 0.0007$, so learning through it is slow.

Dividing by $\\sqrt{d_k} = 8$ brings the variance back to 1. The scores become $[1, 0, 0]$, the weights about $[0.576, 0.212, 0.212]$ and that gradient about $0.244$.`,
      advanced: `
This is the argument Vaswani et al. give, as a likely cause of the weak performance of unscaled dot products at large $d_k$. It rests on the independence assumption, which trained queries and keys need not satisfy.`,
    },
    {
      id: 'self-and-cross',
      title: 'Self-attention and cross-attention',
      body: `
In **self-attention**, $Q$, $K$ and $V$ all come from the same sequence. In **cross-attention**, the queries come from one sequence and the keys and values from another. The original Transformer uses cross-attention to let the decoder read the encoder output. The next lesson follows [self-attention](/learn/self-attention) through every step.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'weighted',
      question:
        'The attention weights over three values are 0.5, 0.25 and 0.25, and the values are the numbers 4, 8 and 12. What is the output?',
      answer: 7,
      tolerance: 0.001,
      explanation: '0.5 × 4 + 0.25 × 8 + 0.25 × 12 = 2 + 2 + 3 = 7.',
    },
    {
      kind: 'choice',
      id: 'why-divide',
      question: 'What goes wrong if large dot products are passed to the softmax unscaled?',
      options: [
        'The weights stop summing to 1 across a row',
        'The weights pile on one key and gradients shrink',
        'The value vectors become longer than the keys',
      ],
      answer: 1,
      explanation:
        'Softmax of widely spread scores is close to one-hot, where its gradient is nearly zero. Rows still sum to 1.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Section 3.2.1 defines scaled dot-product attention; its footnote gives the variance argument. Section 3.2.3 describes self- and cross-attention.',
    },
  ],
  lastReviewed: '2026-12-30',
};
