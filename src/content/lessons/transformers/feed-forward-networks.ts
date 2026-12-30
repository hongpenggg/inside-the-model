import type { LessonDefinition } from '../../types';
import { ffnEquation, geluEquation, swigluEquation } from '../../equations/transformer';

export const lesson: LessonDefinition = {
  slug: 'feed-forward-networks',
  lastReviewed: '2026-12-30',
  objectives: [
    'Describe what the feed-forward network does to each position',
    'Compute a gated unit by hand',
    'Count the weights of a standard and a SwiGLU network',
  ],
  sections: [
    {
      id: 'positionwise',
      title: 'The same network at every position',
      body: `
After attention has mixed information between positions, each position is processed on its own by a small two-layer network. It widens the vector from $d_{\\text{model}}$ to $d_{ff}$, applies a nonlinearity, and projects back.

All positions in a block share the same weights. Two positions with identical vectors therefore get identical outputs. Different blocks have different weights.

The original Transformer uses ReLU, $d_{\\text{model}} = 512$ and $d_{ff} = 2048$.`,
      equations: [ffnEquation],
      labId: 'feed-forward',
      labConfig: { kind: 'relu' },
      tryThis:
        'Positions 1 and 3 start with identical inputs, and their output rows are identical. Change one number in position 3 and only row 3 of the output changes.',
    },
    {
      id: 'gelu',
      title: 'GELU',
      body: `
**GELU** multiplies each input by the probability that a standard normal variable is smaller than it. Large positive inputs pass almost unchanged, large negative ones become almost 0, and the change between is smooth.

$\\mathrm{GELU}(1) \\approx 0.841$ and $\\mathrm{GELU}(-1) \\approx -0.159$, where ReLU would give 1 and 0. BERT and GPT-2 use GELU.`,
      equations: [geluEquation],
    },
    {
      id: 'swiglu',
      title: 'SwiGLU: one branch gates the other',
      body: `
A **gated linear unit** computes two projections of the input and multiplies them entry by entry. One of them goes through an activation first and controls how much of the other gets through.

In **SwiGLU** that activation is Swish, $z\\,\\sigma(z)$. If a gate input is 2, Swish gives about 1.76; times a value of 0.5 this is about 0.88. The gate is not limited to the range 0 to 1.

SwiGLU has three weight matrices instead of two. To keep the size about the same, its hidden width is usually set to two thirds of the standard one. With $d_{\\text{model}} = 768$, the standard network with $d_{ff} = 3072$ has $2 \\times 768 \\times 3072 = 4{,}718{,}592$ weights without biases, and SwiGLU with width 2048 has $3 \\times 768 \\times 2048$, exactly the same number.`,
      equations: [swigluEquation],
      labId: 'feed-forward',
      labConfig: { kind: 'swiglu' },
      tryThis:
        'At hidden width 6, the ReLU network has 58 parameters and SwiGLU, at width 4, has 48. Turn off the 2/3 setting and SwiGLU rises to 72.',
      advanced: `
Shazeer (2020) compared several variants in a T5-style model at matched size and found the GEGLU and SwiGLU versions gave the lowest loss in pretraining. The paper offers no explanation for why gating helps, and those results come from one family of models and tasks.

LLaMA rounds the reduced width, using $\\tfrac{2}{3} \\cdot 4d$ for its hidden size.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'count',
      question:
        'How many weights, ignoring biases, are in a two-matrix feed-forward network with d_model = 10 and d_ff = 40?',
      answer: 800,
      tolerance: 0,
      explanation: '10 × 40 for the first matrix and 40 × 10 for the second.',
    },
    {
      kind: 'choice',
      id: 'share',
      question: 'Which positions share feed-forward weights?',
      options: [
        'All positions within one block',
        'The same position across all blocks',
        'No two positions anywhere',
      ],
      answer: 0,
      explanation: 'The network is applied position by position with one set of weights per block.',
    },
    {
      kind: 'numeric',
      id: 'third',
      question:
        'A standard network uses d_ff = 1536. What SwiGLU width keeps the weight count the same?',
      answer: 1024,
      tolerance: 0,
      explanation: 'Two thirds of 1536 is 1024, because three matrices replace two.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'Section 3.3: the position-wise ReLU network and its sizes.',
    },
    {
      title: 'Shazeer (2020), GLU Variants Improve Transformer',
      url: 'https://arxiv.org/abs/2002.05202',
      note: 'SwiGLU, the two-thirds width and the comparison of variants.',
    },
    {
      title: 'Devlin et al. (2018), BERT',
      url: 'https://arxiv.org/abs/1810.04805',
      note: 'GELU in place of ReLU.',
    },
    {
      title: 'GPT-2 model code, OpenAI',
      url: 'https://github.com/openai/gpt-2/blob/master/src/model.py',
      note: 'GELU and a hidden width of four times the model width.',
    },
    {
      title: 'Touvron et al. (2023), LLaMA',
      url: 'https://arxiv.org/abs/2302.13971',
      note: 'SwiGLU with a hidden width of two thirds of 4d.',
    },
  ],
};
