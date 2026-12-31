import { onlineSoftmaxEquation } from '../../equations/inference';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'flash-attention',
  objectives: [
    'Explain why memory traffic, not only arithmetic, can limit attention',
    'Update a softmax one block at a time using a running maximum and sum',
    'State what FlashAttention changes and what it leaves the same',
  ],
  sections: [
    {
      id: 'memory',
      title: 'Small fast memory, large slow memory',
      body: `
A GPU has a large memory that is comparatively slow, and small amounts of on-chip memory that are much faster. Dao and colleagues give an A100 as an example: 40 to 80 GB of high-bandwidth memory at 1.5 to 2.0 TB/s, against 192 KB of SRAM in each of its 108 processors at about 19 TB/s.

A standard implementation computes the $N \\times N$ score matrix, writes it to the slow memory, reads it back for softmax, writes the weights and reads them again to multiply by the values. For long sequences much of the time goes into moving those matrices.

FlashAttention is *IO-aware*: it is organised around how much data crosses between the two memories.`,
      labId: 'flash-attention',
      tryThis:
        'With 8 tokens and 4 keys per block, the simulated total is 1,280 bytes against 1,536 for the dense method. Raise keys per block to 8 and it drops to 768. Lower it to 1 and it rises to 4,352.',
    },
    {
      id: 'online-softmax',
      title: 'A softmax that arrives in pieces',
      body: `
Softmax seems to need a whole row at once, because its denominator sums over every key. It does not.

Keep two numbers per query: the largest score seen, $m$, and the sum of $e^{s - m}$ over the scores seen, $\\ell$. When a new block of scores arrives, the maximum may grow. Multiply the old sum by $e^{m - m'}$ to express it relative to the new maximum $m'$, then add the new terms. The partial output is rescaled the same way.

After the last block, the result is the same as dense attention, up to rounding in the last digits. It is not an approximation.`,
      equations: [onlineSoftmaxEquation],
      labId: 'flash-attention',
      labConfig: { keyBlock: 2, queryBlock: 8 },
      tryThis:
        'Step through the four tiles. The running output in the table moves with each key block and matches the dense column after the last one.',
    },
    {
      id: 'what-changes',
      title: 'What changes and what does not',
      body: `
The arithmetic is still quadratic in $N$: every query meets every key. The paper states $O(N^2 d)$ floating-point operations and $O(N)$ extra memory beyond inputs and output.

For training, the paper avoids storing the weights by computing them again in the backward pass. That adds operations. In their GPT-2 medium measurement on an A100, forward plus backward used 75.2 billion floating-point operations against 66.6, moved 4.4 GB against 40.3 GB, and took 7.3 ms against 41.7 ms.

Those are the authors' measurements for one setting with a CUDA kernel. The lab here shows the order of the computation in JavaScript and says nothing about speed.`,
      advanced: `
In the paper's model of a fast memory of size $M$, standard attention needs $\\Theta(Nd + N^2)$ accesses to slow memory and FlashAttention needs $\\Theta(N^2 d^2 / M)$, for $d \\le M \\le Nd$. They also show that no exact method can do asymptotically better over that whole range of $M$.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'running-sum',
      question:
        'A query has seen two scores, both 0, so m = 0 and ℓ = 2. The next block holds one score, ln 2. What is the new ℓ?',
      answer: 2,
      tolerance: 0.001,
      explanation:
        'The new maximum is ln 2. The old sum becomes 2 × e^(0 − ln 2) = 1, and the new score adds e^0 = 1.',
    },
    {
      kind: 'choice',
      id: 'exact',
      question: 'Which statement about FlashAttention is correct?',
      options: [
        'It approximates softmax to skip distant tokens',
        'It gives exact attention with arithmetic linear in N',
        'It gives exact attention with arithmetic quadratic in N',
      ],
      answer: 2,
      explanation:
        'It changes the order of the computation and what is stored, not the function being computed.',
    },
  ],
  references: [
    {
      title:
        'Dao et al., FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)',
      url: 'https://arxiv.org/abs/2205.14135',
      note: 'The memory hierarchy figures (section 2.1), Algorithm 1, Theorems 1 and 2, the lower bound and the GPT-2 measurements in Figure 2.',
    },
    {
      title: 'Vaswani et al., Attention Is All You Need (2017)',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'The attention function that is being computed.',
    },
  ],
  lastReviewed: '2026-12-30',
};
