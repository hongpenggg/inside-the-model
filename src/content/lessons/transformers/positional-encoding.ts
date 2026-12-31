import {
  learnedPositionEquation,
  ropeEquation,
  sinusoidalEquation,
} from '../../equations/positional';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'positional-encoding',
  objectives: [
    'Show why self-attention without positions cannot tell word order',
    'Compute the first values of the sinusoidal encoding',
    'Explain why a rotary embedding makes scores depend on relative position',
  ],
  sections: [
    {
      id: 'order',
      title: 'Attention does not see order',
      body: `
Self-attention averages over a set of values. Shuffle the input tokens and, with no mask, the outputs are the same vectors in the shuffled order. This property is called **permutation equivariance**. "Dog bites man" and "man bites dog" would give each word the same vector, so position has to be supplied.

A causal mask does depend on order, so masked attention is not fully blind to it. Models still give positions explicitly.`,
      labId: 'positional-encoding',
      tryThis:
        'In the word-order check at the bottom of the lab, the largest difference is 0. Turn on "Add sinusoidal positions first" and it is no longer 0.',
    },
    {
      id: 'sinusoidal',
      title: 'Sinusoidal encoding',
      body: `
The original Transformer adds a fixed vector to each token embedding. Each pair of dimensions is a sine and cosine of the position with its own wavelength, from $2\\pi$ up towards $10000 \\cdot 2\\pi$. With $d_{model} = 4$, position 1 is $[\\sin 1, \\cos 1, \\sin 0.01, \\cos 0.01] \\approx [0.841, 0.540, 0.010, 1.000]$.`,
      equations: [sinusoidalEquation],
      advanced: `
For a fixed offset $k$, the pair at position $pos + k$ is a rotation of the pair at $pos$, by an angle that depends on $k$ and not on $pos$. The authors chose the sinusoids expecting this to make relative positions easy to learn.`,
    },
    {
      id: 'learned',
      title: 'Learned position embeddings',
      body: `
The alternative is a table with one trainable vector per position, added the same way. The original paper tried both and reports nearly identical results. A learned table has no row for a position beyond its length, so longer inputs need truncation or a new table. The sinusoidal formula can be evaluated at any position, which does not by itself mean a model works well there.`,
      equations: [learnedPositionEquation],
      labId: 'positional-encoding',
      labConfig: { mode: 'learned' },
      tryThis: 'Raise the sequence to 7 tokens and read which position has no vector.',
    },
    {
      id: 'rope',
      title: 'Rotary position embedding',
      body: `
**RoPE** does not add anything to the embeddings. Inside attention it splits each query and key into pairs and rotates pair $i$ by the angle $m\\,\\theta_i$, where $m$ is the position. Values are not rotated.

Rotating $q$ by $m\\theta$ and $k$ by $n\\theta$ and taking the dot product gives the same number as rotating only $k$ by $(n - m)\\theta$. So the score depends on the offset $n - m$ and on the content of $q$ and $k$. Rotation also leaves vector lengths unchanged.`,
      equations: [ropeEquation],
      labId: 'positional-encoding',
      labConfig: { mode: 'rope' },
      tryThis:
        'With the default vectors the rotated dot product is −3.418. Press "Shift both positions by 5": both angles change and the dot product does not.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'pe',
      question:
        'In the sinusoidal encoding, what is the value of dimension 1 (the first cosine) at position 0?',
      answer: 1,
      tolerance: 0.001,
      explanation: 'Dimension 1 is cos(position / 1), and cos 0 = 1.',
    },
    {
      kind: 'choice',
      id: 'rope-relative',
      question:
        'A query is at position 10 and a key at position 13. Which other pair of positions gets the same rotated dot product?',
      options: [
        'Query at 13 and key at 10, the same two places',
        'Query at 40 and key at 43, the same offset',
        'Query at 20 and key at 26, both doubled',
      ],
      answer: 1,
      explanation:
        'The score depends on n − m = 3. Swapping the positions gives −3, which is generally different.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Section 3.5 gives the sinusoidal formula; Table 3 row (E) compares it with learned embeddings.',
    },
    {
      title: 'Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding',
      url: 'https://arxiv.org/abs/2104.09864',
      note: 'Sections 3.2 to 3.4 define the rotation, the angles θ_i = 10000^(−2(i−1)/d) and the relative-position property.',
    },
  ],
  lastReviewed: '2026-12-30',
};
