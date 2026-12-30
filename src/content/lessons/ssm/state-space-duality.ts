import type { LessonDefinition } from '../../types';
import { ssdEquations } from '../../equations/ssm';

export const lesson: LessonDefinition = {
  slug: 'state-space-duality',
  objectives: [
    'Write a scalar-decay state-space model as a lower-triangular matrix',
    'Break one matrix entry into a product of decays and a dot product',
    'Say what this matrix shares with causal attention and what it does not',
    'List what Mamba-2 changed around its core layer',
  ],
  sections: [
    {
      id: 'the-simplified-case',
      title: 'One number for the whole state',
      body: `
A selective scan lets $A_t$, $B_t$ and $C_t$ change at every position. Mamba-2's core layer, the **state space duality (SSD)** layer, restricts $A_t$ to one scalar $a_t$ times the identity: every component of a head's state fades by the same factor. In Mamba, each state component of each channel has its own rate.

The equivalence on this page assumes exactly that case, for one head and one channel, with no gate, no normalization and no direct term.`,
      equations: [ssdEquations[0]!],
    },
    {
      id: 'two-forms',
      title: 'Unroll the recurrence and a matrix appears',
      body: `
Substituting the recurrence into itself, what position $j$ wrote reaches position $i$ multiplied by every decay in between, $a_{j+1} \\cdots a_i$. Collect these for all pairs and the whole layer is one lower-triangular matrix:

$$M_{ij} = (a_{j+1} \\cdots a_i)\\,(C_i \\cdot B_j) \\quad (i \\ge j)$$

The recurrence and $y = Mx$ give the same numbers. They differ in cost. The recurrence does a fixed amount of work per position and keeps only the state. Building $M$ takes work and memory that grow with the square of the length.`,
      equations: [ssdEquations[1]!],
      labId: 'state-space-duality',
      tryThis:
        'Select row 4, column 1. The decay is a2 × a3 × a4 = 0.5 × 0.8 × 0.5 = 0.2 and C4 · B1 = 1, so M is 0.2. Then choose "Forget at position 4" and see which entries of rows 4 and 5 become 0.',
      advanced: `
The paper numbers positions from 0 and writes $h_{-1} = 0$, $M_{ji} = C_j^{\\top} A_j \\cdots A_{i+1} B_i$. This page numbers from 1 with $h_0 = 0$; the products are the same. $a_1$ only ever multiplies the zero state, so it does not appear in $M$.

With several channels in a head, the same $M$ acts on each of them. A lower-triangular matrix of this kind is called *semiseparable*: every block on or below the diagonal has rank at most $N$, the state size.`,
    },
    {
      id: 'beside-attention',
      title: 'What it shares with attention',
      body: `
Read $C$ as queries, $B$ as keys and $x$ as values. $C B^{\\top}$ is then the score matrix of [attention](/learn/self-attention), and $L$ plays the role of a [causal mask](/learn/causal-masking). With every $a_t = 1$, $L$ is exactly the causal mask of ones, and the layer is masked linear attention, which has no softmax.

It is **not** ordinary softmax attention. There is no softmax, so entries can be negative and rows need not sum to 1. And $L$ weakens older positions according to the data, which softmax attention has no built-in term for.`,
      labId: 'state-space-duality',
      labConfig: { a: [1, 1, 1, 1, 1] },
      tryThis:
        'With every a equal to 1, check that M41 is now C4 · B1 = 1. Compare the row sums: the softmax rows are all 1, the rows of M are not.',
    },
    {
      id: 'mamba-2-block',
      title: 'What Mamba-2 changed around the layer',
      body: `
The changes below are the ones stated in the Mamba-2 paper and visible in its official block, \`mamba2_simple.py\`. The [Mamba block](/learn/mamba-block) lesson shows the earlier design.

- $A$ is one negative rate per head, turned into a decay with a per-head step size $\\Delta_t$.
- Heads are wide. The code's defaults are 128 channels per head and a state size of 64, where Mamba gives every channel its own state.
- $B$ and $C$ are shared by all heads by default.
- One input projection produces the gate, $X$, $B$, $C$ and $\\Delta$ together.
- A short causal depthwise convolution and SiLU are applied to $X$, $B$ and $C$.
- An extra normalization layer follows the gate, before the output projection.
- The layer keeps a direct term $D$, one per head.`,
      advanced: `
To compute the layer on a GPU, the paper splits $M$ into blocks along the sequence. Blocks on the diagonal are computed as matrices, and the low-rank blocks below them reduce to a much shorter recurrence between chunks. This site does not implement that algorithm, and its lab says nothing about speed.`,
    },
    {
      id: 'family',
      title: 'A family that keeps changing',
      body: `
State-space and recurrent sequence models are an active research area, with new variants and hybrids with attention appearing often. This page describes the versions cited below, as they were when it was last reviewed. Check the primary sources before assuming it covers the newest design.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'entry',
      question:
        'a₂ = 0.5, a₃ = 0.8, a₄ = 0.5 and C₄ · B₁ = 3. What is the matrix entry at row 4, column 1?',
      answer: 0.6,
      tolerance: 0.001,
      explanation: '(0.5 × 0.8 × 0.5) × 3 = 0.2 × 3 = 0.6.',
    },
    {
      kind: 'choice',
      id: 'when',
      question: 'Which restriction gives the matrix form used on this page?',
      options: [
        'Each state component has its own decay',
        'One decay multiplies the whole state of a head',
        'The decay is the same at every position',
      ],
      answer: 1,
      explanation:
        'A_t is a scalar times the identity. It may still differ from position to position.',
    },
    {
      kind: 'choice',
      id: 'not-attention',
      question: 'Which statement about the matrix M is true?',
      options: [
        'Each of its rows sums to 1, like attention weights',
        'It is lower triangular and can have negative entries',
        'It is the softmax of C times B transposed, then masked',
      ],
      answer: 1,
      explanation: 'There is no softmax. M is the scores multiplied entry by entry by the decays.',
    },
  ],
  references: [
    {
      title:
        'Dao and Gu, Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (2024)',
      url: 'https://arxiv.org/abs/2405.21060',
      note: 'Section 2.4: the recurrent and matrix forms of SSD. Sections 3.1 and 5.1: the unrolling and M = L ∘ CBᵀ for scalar A. Section 4.2: linear attention. Section 6: the block algorithm. Sections 7.1 and 7.2: the Mamba-2 block and head pattern. Remark 1: the models keep the earlier parameterization and discretization.',
    },
    {
      title: 'state-spaces/mamba, mamba_ssm/modules/mamba2_simple.py',
      url: 'https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py',
      note: 'Default head and state sizes, the single input projection, per-head A, Δ and D, the convolution over X, B and C, and the normalization after the gate.',
    },
  ],
  lastReviewed: '2026-12-30',
};
