import type { LessonDefinition } from '../../types';
import { layerNormEquation, rmsNormEquation } from '../../equations/transformer';

export const lesson: LessonDefinition = {
  slug: 'layer-normalization',
  lastReviewed: '2026-12-30',
  objectives: [
    'Normalize a vector by hand with LayerNorm',
    'Say which numbers share a mean and variance, and how that differs from BatchNorm',
    'Tell pre-LayerNorm and post-LayerNorm blocks apart',
  ],
  sections: [
    {
      id: 'what',
      title: 'One position at a time',
      body: `
Numbers passing through many layers can drift to very different sizes. **Layer normalization** resets the size of each vector: it subtracts the mean of the vector's features, divides by their standard deviation, then applies a learned gain and bias.

In a Transformer the input is a table of shape [positions, d_model]. LayerNorm computes one mean and one variance for each row, over its d_model features. Positions do not affect each other.

LayerNorm takes statistics across the features of one example, while **BatchNorm** takes them for one feature across the examples of a batch, so LayerNorm behaves the same for any batch size, in training and in use.

Take the vector $(1, 2, 3, 6)$. Its mean is 3 and its variance is $(4 + 1 + 0 + 9) / 4 = 3.5$, so the standard deviation is about 1.871. With gain 1 and bias 0 the result is about $(-1.07, -0.53, 0, 1.60)$.`,
      equations: [layerNormEquation],
      labId: 'transformer-block',
      labConfig: { norm: 'post' },
      tryThis:
        'Select the stage LayerNorm 2 and compare the table of row statistics with its output. Then read the lengths table: after each LayerNorm every position has length 2.83, which is √8.',
      advanced: `
The variance here divides by $d$, not $d - 1$, and $\\epsilon$ is added inside the square root. PyTorch's \`nn.LayerNorm\` does the same.

Because a gain of 1 and a bias of 0 leave mean 0 and variance very close to 1, the sum of the squares is $d$ and the length is $\\sqrt{d}$. After training, gain and bias change that.`,
    },
    {
      id: 'placement',
      title: 'Before or after the addition',
      body: `
A Transformer block has two *sublayers*, attention and a feed-forward network, each wrapped in a *residual connection* that adds the sublayer's output to its input. LayerNorm can sit in two places:

- **Post-LayerNorm**: $x \\leftarrow \\mathrm{LN}(x + \\mathrm{Sublayer}(x))$. This is the original 2017 Transformer and BERT.
- **Pre-LayerNorm**: $x \\leftarrow x + \\mathrm{Sublayer}(\\mathrm{LN}(x))$. GPT-2 uses this, with one more LayerNorm after the last block.

Xiong and co-authors (2020) showed that at initialization the post-norm ordering can produce large gradients near the output, which is one reason it usually needs a learning rate warm-up. In their experiments pre-norm stacks trained well without it. Both orderings are in use.`,
      labId: 'transformer-block',
      labConfig: { norm: 'pre' },
      tryThis:
        'Switch Normalization between the two settings and watch the LayerNorm boxes move to the other side of each Add.',
    },
    {
      id: 'rms',
      title: 'RMSNorm',
      body: `
**RMSNorm** drops two steps. It does not subtract the mean and it has no bias: each vector is divided by the root of the mean of its squares and multiplied by a gain.

For $(1, 2, 3, 6)$ the mean square is $50 / 4 = 12.5$, so the values are divided by about 3.536, giving about $(0.28, 0.57, 0.85, 1.70)$. The result keeps a non-zero mean. LLaMA is an example of a model that uses RMSNorm, in the pre-norm position.`,
      equations: [rmsNormEquation],
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'mean',
      question:
        'LayerNorm with gain 1 and bias 0 is applied to (4, 8), ignoring ε. What is the second output?',
      answer: 1,
      tolerance: 0.001,
      explanation: 'The mean is 6 and the standard deviation 2, so the outputs are −1 and 1.',
    },
    {
      kind: 'choice',
      id: 'axis',
      question:
        'An input has shape [batch 32, positions 100, width 512]. How many means does LayerNorm compute?',
      options: ['512, one per feature', '32 × 100, one per position', '32, one per example'],
      answer: 1,
      explanation: 'Each position is normalized over its own 512 features.',
    },
    {
      kind: 'choice',
      id: 'pre',
      question: 'Which update is pre-LayerNorm?',
      options: ['x + Sublayer(LN(x))', 'LN(x + Sublayer(x))', 'LN(x) + Sublayer(x)'],
      answer: 0,
      explanation:
        'The sublayer reads a normalized copy and its output is added to the untouched x.',
    },
  ],
  references: [
    {
      title: 'Ba, Kiros and Hinton (2016), Layer Normalization',
      url: 'https://arxiv.org/abs/1607.06450',
      note: 'The definition, the learned gain and bias, and the contrast with batch normalization.',
    },
    {
      title: 'Xiong et al. (2020), On Layer Normalization in the Transformer Architecture',
      url: 'https://arxiv.org/abs/2002.04745',
      note: 'Post-LN and pre-LN orderings, gradients at initialization and warm-up.',
    },
    {
      title: 'Zhang and Sennrich (2019), Root Mean Square Layer Normalization',
      url: 'https://arxiv.org/abs/1910.07467',
      note: 'The RMSNorm formula.',
    },
    {
      title: 'Touvron et al. (2023), LLaMA',
      url: 'https://arxiv.org/abs/2302.13971',
      note: 'RMSNorm used before each sublayer.',
    },
    {
      title: 'GPT-2 model code, OpenAI',
      url: 'https://github.com/openai/gpt-2/blob/master/src/model.py',
      note: 'LayerNorm before each sublayer and after the last block.',
    },
  ],
};
