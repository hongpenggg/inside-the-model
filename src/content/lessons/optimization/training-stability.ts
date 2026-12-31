import type { LessonDefinition } from '../../types';
import { gradientFlowEquations, scheduleEquations } from '../../equations/optimization';

export const lesson: LessonDefinition = {
  slug: 'training-stability',
  objectives: [
    'Describe warm-up and cosine decay and what each is for',
    'Clip a gradient by its norm',
    'Explain why gradients vanish or explode with depth',
    'Say what weight decay does to a weight',
  ],
  sections: [
    {
      id: 'schedules',
      title: 'The learning rate need not be constant',
      body: `
A **schedule** changes the rate during training. A large rate early covers ground, and a small rate late lets noisy updates settle.

**Warm-up** raises the rate from near zero over the first steps, when gradients and the optimizer's averages are least reliable. **Cosine decay** then lowers it smoothly along half a cosine wave.`,
      equations: scheduleEquations,
      labId: 'schedules',
      tryThis:
        'With noise 1 and seed 3, warm-up then cosine ends with a loss below 0.00001. Switch to Constant: the loss ends near 0.026 and keeps jumping.',
    },
    {
      id: 'clipping',
      title: 'Clipping large gradients',
      body: `
Now and then one batch gives an enormous gradient, and a single step undoes much of the progress. **Clipping by norm** measures the length of the whole gradient and, if it exceeds a threshold, scales it down to that length.

With threshold 5, the gradient $(6, 8)$ has length 10 and becomes $(3, 4)$. The direction is unchanged. Clipping limits the damage from a spike. It does not repair whatever caused it.`,
      labId: 'schedules',
      labConfig: { schedule: 'constant', spikes: true },
      tryThis:
        'Here every 17th gradient is 25 times too big, and the highest loss is above 3000. Turn on clipping at 5: the highest loss is now the 11.6 you started with.',
    },
    {
      id: 'vanishing',
      title: 'Vanishing and exploding gradients',
      body: `
[Backpropagation](/learn/chain-rule) multiplies by one factor for every layer. Factors below 1 compound towards zero, and factors above 1 compound without limit. $0.5^{20}$ is about one millionth, and $2^{20}$ is about one million.

A sigmoid's slope is at most 0.25, so a deep stack of sigmoid layers tends to lose the gradient. Weights that are too large blow it up. Sensible initial weight sizes, activations such as ReLU, residual connections and normalization layers all help keep the factors near 1.`,
      equations: gradientFlowEquations,
      labId: 'gradient-flow',
      tryThis:
        'With 20 sigmoid layers the gradient at the input is about 3 × 10⁻¹³ of its size at the output. Choose ReLU with weight scale 1.41 and it stays within a factor of 20.',
    },
    {
      id: 'regularization',
      title: 'Weight decay and regularization',
      body: `
**Regularization** is anything that discourages a model from fitting quirks of its training data. **Weight decay** is a common form: at every step each weight is multiplied by a number slightly below 1, so a weight stays large only if the gradient keeps pushing it there.

With $\\eta = 0.1$ and $\\lambda = 0.01$, a weight of 2 loses $0.1 \\times 0.01 \\times 2 = 0.002$ before the gradient step. For Adam, use [the decoupled form](/learn/adam).`,
      labId: 'descent-2d',
      labConfig: { surface: 'bowl', x: 2, y: 1.5, weightDecay: 1 },
      tryThis:
        'An L2 penalty of 1 adds the weights themselves to the gradient. The first gradient used is (6, 4.5) instead of (4, 3).',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'clip',
      question:
        'The gradient is [9, 12] and the clipping threshold is 5. What is its first component?',
      answer: 3,
      tolerance: 0.001,
      explanation: 'The length is 15, so the gradient is multiplied by 5 / 15, giving [3, 4].',
    },
    {
      kind: 'choice',
      id: 'deep',
      question: 'Every layer multiplies the gradient by about 0.8. What happens over 50 layers?',
      options: [
        'It grows by a large factor',
        'It shrinks to about 0.8 of its size',
        'It shrinks to almost nothing',
      ],
      answer: 2,
      explanation: '0.8 to the power 50 is about 0.000014: small factors compound.',
    },
  ],
};
