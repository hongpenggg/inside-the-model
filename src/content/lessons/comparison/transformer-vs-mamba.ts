import { mixingEquations, scalingEquations } from '../../equations/comparison';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'transformer-vs-mamba',
  lastReviewed: '2026-12-30',
  objectives: [
    'Say how each architecture lets one position affect another',
    'Compare what each keeps between tokens, and how that grows',
    'Read an operation count together with its assumptions',
    'Say what a fixed-size state cannot do',
  ],
  sections: [
    {
      id: 'mixing',
      title: 'Two ways for positions to meet',
      body: `
Both kinds of layer turn a sequence of $L$ vectors into another sequence of $L$ vectors, and both are causal here: the output at position $t$ depends only on positions up to $t$. They differ in how earlier positions reach $t$.

[Self-attention](/learn/self-attention) compares the query at $t$ with the key of every earlier position and takes a weighted sum of their values. Each earlier position is still there to be read.

A [Mamba block](/learn/mamba-block) keeps a state. At each position the state is scaled down, the new input is written into it, and the output is read from it, with a short convolution before the scan. An earlier position can matter only through what is left of it in the state.

A Transformer layer also has a [feed-forward network](/learn/feed-forward-networks), which works on one position at a time and mixes nothing across positions.`,
      equations: mixingEquations,
      labId: 'architecture-side-by-side',
      tryThis:
        'Step to token 9. The cache holds 72 numbers and the state still holds 64. At token 8 they were equal, and before that the cache was the smaller one.',
    },
    {
      id: 'kept',
      title: 'What is kept between tokens',
      body: `
To generate text with a [key-value cache](/learn/kv-cache), one attention layer stores a key and a value for every position: $2 L d$ numbers per sequence. A Mamba block stores its scan state, $D \\times N$ numbers, and its last $d_{conv}$ convolution inputs, $D \\times d_{conv}$ numbers. $L$ does not appear.

With $d = 256$, $E = 2$ (so $D = 512$), $N = 16$, $d_{conv} = 4$ and two blocks, the state is 20,480 numbers. The cache passes it at token 41. At 1,024 tokens the cache holds 524,288 numbers.

One Transformer layer is matched with **two** Mamba blocks here because the paper does so: a layer of attention and feed-forward network has about $12 d^2$ parameters, and two Mamba blocks with $E = 2$ match that (section 3.4).`,
      equations: [scalingEquations[2]!],
      labId: 'architecture-scaling',
    },
    {
      id: 'work',
      title: 'How the work grows',
      body: `
Attention scores pairs of positions, so its cost grows with $L^2$. The projections and the feed-forward network grow with $L$. A Mamba block grows with $L$ only: it is [linear in the sequence length](/concepts/linear-time-scaling).

Linear does not mean smaller at every length. With the sizes above, two Mamba blocks perform more multiply-adds than one Transformer layer for short sequences. In a single training pass over the whole sequence, the Transformer count becomes the larger one at $L = 301$; during generation with a cache, at $L = 600$. Change the sizes and those points move. With one Mamba block instead of two, there is no such point at all.

None of this is a running time. A large matrix product on a GPU can do many multiply-adds in the time a sequential loop does a few.`,
      equations: scalingEquations.slice(0, 2),
      labId: 'architecture-scaling',
      tryThis:
        'Switch "Mamba blocks" to 1. The crossover disappears: at these sizes one block costs less per token than the Transformer layer at any length.',
      advanced: `
**Training memory.** Dense attention writes an $L \\times L$ score matrix per head. [FlashAttention](/learn/flash-attention) computes the same result without storing it, so quadratic work does not imply quadratic memory. Mamba's training kernel likewise recomputes the expanded states of size $L \\times D \\times N$ instead of storing them (appendix D of the paper).

**Training in parallel.** A recurrence looks sequential, but each step is an affine map, so the scan can be computed in a [tree of rounds](/concepts/parallel-scan). The paper's GPU kernel combines a sequential scan inside blocks with this idea across them.`,
    },
    {
      id: 'limits',
      title: 'What a fixed-size state gives up',
      body: `
A state of fixed size can only distinguish a limited number of histories. To reproduce **any** sequence of $L$ tokens drawn from a vocabulary of $V$, a model must keep at least about $L \\log_2 V$ bits about it. A recurrent model has a fixed number of bits, so beyond some length it cannot do this exactly, however it is trained. Jelassi and co-authors prove this for the whole class of fixed-size-state models and find, in their experiments, that pretrained state-space models do much worse than Transformers at copying and retrieving from the input.

State this carefully. It is about exact recall of arbitrary content, not about every long-range task: a state can carry a few relevant facts over a very long distance. The bound may also be far off in practice, since a large floating-point state has many bits, though training need not use them well. And a KV cache keeps earlier keys and values available without guaranteeing that a trained Transformer uses them correctly.`,
    },
    {
      id: 'hybrids',
      title: 'Models that use both',
      body: `
The two layers accept and return sequences of the same shape, so one model can contain both. Jamba interleaves Transformer and Mamba layers. A study by NVIDIA researchers compares 8-billion-parameter Transformer, Mamba and hybrid models trained on the same data, and reports different strengths on different tasks. Those results belong to those models, sizes and datasets.

Which to use depends on the task, the sequence lengths, the hardware and the software available for it. Measure on your own case.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'cache-size',
      question:
        'One attention layer with d = 64 keeps a key-value cache for one sequence of 100 tokens. How many numbers is that?',
      answer: 12800,
      tolerance: 0.001,
      explanation: 'A key and a value of width 64 for each of 100 positions: 2 × 100 × 64.',
    },
    {
      kind: 'choice',
      id: 'linear',
      question: 'A layer’s work grows linearly with length. What follows from that alone?',
      options: [
        'It runs faster than a quadratic layer on any hardware',
        'Doubling a long sequence roughly doubles its operation count',
        'It uses fewer operations than a quadratic layer at every length',
      ],
      answer: 1,
      explanation:
        'Growth rate says neither how big the constant is nor how long an operation takes.',
    },
    {
      kind: 'choice',
      id: 'recall',
      question: 'Why can a fixed-size state not copy arbitrary sequences of every length?',
      options: [
        'It has too few bits to tell all long sequences apart',
        'Its updates are linear, so it cannot represent a token',
        'It reads the sequence backwards during generation',
      ],
      answer: 0,
      explanation:
        'There are V to the power L possible sequences, and a fixed state has a fixed number of values.',
    },
  ],
  references: [
    {
      title: 'Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)',
      url: 'https://arxiv.org/abs/2312.00752',
      note: 'Section 3.4: two Mamba blocks to match the 12D² parameters of one attention and MLP layer. Appendix D: the scan kernel, recomputation and activation memory.',
    },
    {
      title: 'Vaswani et al., Attention Is All You Need (2017)',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Scaled dot-product and multi-head attention, and the position-wise feed-forward network.',
    },
    {
      title: 'Dao et al., FlashAttention (2022)',
      url: 'https://arxiv.org/abs/2205.14135',
      note: 'Exact attention without storing the score matrix.',
    },
    {
      title:
        'Jelassi et al., Repeat After Me: Transformers are Better than State Space Models at Copying (2024)',
      url: 'https://arxiv.org/abs/2402.01032',
      note: 'Theorem 2.7 and Corollary 2.8: models with a fixed-size state fail to copy sequences longer than the state can encode. Also experiments on synthetic copying and pretrained models.',
    },
    {
      title: 'Lieber et al., Jamba: A Hybrid Transformer-Mamba Language Model (2024)',
      url: 'https://arxiv.org/abs/2403.19887',
      note: 'A hybrid that interleaves Transformer and Mamba layers.',
    },
    {
      title: 'Waleffe et al., An Empirical Study of Mamba-based Language Models (2024)',
      url: 'https://arxiv.org/abs/2406.07887',
      note: 'Transformer, Mamba and hybrid models of 8 billion parameters compared on the same data.',
    },
  ],
};
