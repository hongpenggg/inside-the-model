import { kvCacheEquations } from '../../equations/inference';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'kv-cache',
  objectives: [
    'Say which numbers stay the same from one decoding step to the next',
    'Count the work a key-value cache saves',
    'Work out how much memory the cache takes',
  ],
  sections: [
    {
      id: 'repeated-work',
      title: 'Most of each step repeats the last one',
      body: `
When a decoder generates token number $t$, it needs the key and value of every position up to $t$, as in [self-attention](/learn/self-attention). A key is the token's vector times $W_K$, and a value is the same vector times $W_V$.

Neither the weights nor the earlier inputs change during generation. Under the causal mask, a new token cannot alter anything computed for earlier positions. So the earlier keys and values come out identical every time.

A **key-value cache** stores them. Each step projects only the new token, appends one key and one value, and runs one query against the whole cache.`,
      equations: kvCacheEquations,
      labId: 'kv-cache',
      tryThis:
        'Step to token 7. With the cache the step takes 120 multiply-adds, without it 312. Over all seven steps the totals are 672 and 1,344. Both give the same output.',
    },
    {
      id: 'what-it-costs',
      title: 'The price is memory',
      body: `
The cache holds two numbers, one in a key and one in a value, for every component of every head, for every position, in every layer:

$$\\text{bytes} = B \\cdot L \\cdot h \\cdot n \\cdot d_{\\text{head}} \\cdot 2 \\cdot b$$

Here $B$ is the batch size, $L$ the number of layers, $h$ the number of heads, $n$ the number of positions and $b$ the bytes per number.

It grows linearly with $n$, but it can still be large. Pope and colleagues report that for a model with more than 500 billion parameters, a batch of 512 sequences of 2,048 tokens needs a 3 TB cache.

A cache saves projections, not the attention itself. The new query still reads every cached key and value, so the work of one step keeps growing with the length.`,
      advanced: `
Because the cache has to be read at every step, its size affects speed as well as capacity. Shazeer (2019) proposed *multi-query attention*, where all query heads share one key head and one value head. The cache then shrinks by a factor of the number of heads.`,
      labId: 'kv-cache',
      labConfig: { length: 12, width: '8', heads: '4' },
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'reused',
      question:
        'With a cache, how many earlier key rows are reused when the 6th token is processed?',
      answer: 5,
      tolerance: 0,
      explanation: 'Positions 1 to 5 are already stored. Only the key of position 6 is new.',
    },
    {
      kind: 'numeric',
      id: 'bytes',
      question:
        'How many bytes is the cache for 1 sequence, 2 layers, 4 heads of width 16, 1,000 tokens, at 2 bytes per number?',
      answer: 512000,
      tolerance: 0,
      explanation: '1 × 2 × 4 × 1,000 × 16 × 2 × 2 = 512,000 bytes.',
    },
    {
      kind: 'choice',
      id: 'why-valid',
      question: 'Why can an old key be reused after a new token arrives?',
      options: [
        'It depends only on fixed weights and on positions up to its own',
        'The new token changes it too little to matter in practice',
        'Softmax normalises away any difference in the key',
      ],
      answer: 0,
      explanation:
        'Reuse is exact, not approximate. Causal masking means later tokens never feed into earlier positions.',
    },
  ],
  references: [
    {
      title: 'Pope et al., Efficiently Scaling Transformer Inference (2022)',
      url: 'https://arxiv.org/abs/2211.05102',
      note: 'The KV cache, its memory traffic during decoding and the 3 TB example (sections 1 and 2).',
    },
    {
      title: 'Shazeer, Fast Transformer Decoding: One Write-Head is All You Need (2019)',
      url: 'https://arxiv.org/abs/1911.02150',
      note: 'Incremental decoding with saved keys and values, and multi-query attention.',
    },
    {
      title: 'Vaswani et al., Attention Is All You Need (2017)',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'The attention and projection formulas, and the causal masking in the decoder.',
    },
  ],
  lastReviewed: '2026-12-30',
};
