import type { LessonDefinition } from '../../types';
import { adamEquations, adamwEquations } from '../../equations/optimization';

export const lesson: LessonDefinition = {
  slug: 'adam',
  lastReviewed: '2026-12-30',
  objectives: [
    'Compute the first Adam update by hand',
    'Explain what bias correction repairs',
    'Say how AdamW differs from Adam with an L2 penalty',
  ],
  sections: [
    {
      id: 'two-averages',
      title: 'Direction and size together',
      body: `
**Adam** combines the two ideas from [momentum and RMSProp](/learn/optimizers). It keeps a running mean $m$ of the gradient, for direction, and a running mean $v$ of its square, for size.

Unlike the momentum lesson's velocity, $m$ is a weighted average: the new gradient enters with weight $1 - \\beta_1$. The usual settings are $\\beta_1 = 0.9$, $\\beta_2 = 0.999$ and $\\epsilon = 10^{-8}$.`,
      equations: adamEquations,
    },
    {
      id: 'bias-correction',
      title: 'Bias correction',
      body: `
Both averages start at 0, so early on they are too small. After one step with $g = 4$, $m = 0.4$ and $v = 0.016$.

Dividing by $1 - \\beta^t$ repairs this: $\\hat m = 0.4 / 0.1 = 4$ and $\\hat v = 0.016 / 0.001 = 16$. The first step is then $\\eta \\times 4 / \\sqrt{16} = \\eta$.

So Adam's first step has length $\\eta$ in every coordinate with a non-zero gradient, however large or small that gradient is. Only its sign matters.`,
      labId: 'descent-2d',
      labConfig: { surface: 'valley', x: -4, y: 2, optimizer: 'adam', lr: 0.2 },
      tryThis:
        'Before the first step the gradient is (−0.8, 10), very unequal. Press next step: the point moves 0.2 in x and 0.2 in y.',
    },
    {
      id: 'adamw',
      title: 'Weight decay: inside or outside',
      body: `
An *L2 penalty* adds $\\tfrac{\\lambda}{2}\\|\\theta\\|^2$ to the loss, which adds $\\lambda\\theta$ to the gradient. In plain gradient descent that shrinks each weight by $\\eta\\lambda\\theta$ per step.

In Adam the added term passes through $m$ and $v$ and is divided by $\\sqrt{\\hat v}$ with everything else. Weights whose gradients have been large are then regularised less. **AdamW** takes the decay out of the gradient and shrinks the weights directly, so every weight decays at the same relative rate.

PyTorch's AdamW subtracts $\\eta\\lambda\\theta$, as written here. The paper scales the decay by a schedule multiplier instead of the full learning rate, so its $\\lambda$ is not on the same scale.`,
      equations: adamwEquations,
      labId: 'optimizer-comparison',
      labConfig: {
        surface: 'bowl',
        x: 2,
        y: 1.5,
        useSgd: false,
        useMomentum: false,
        useRmsprop: false,
        useAdamw: true,
        lrAdam: 0.2,
        lrAdamw: 0.2,
        weightDecay: 0.5,
      },
      tryThis:
        'With weight decay 0.5, AdamW reaches a loss of 0.01 in 21 steps and Adam in 49. The bowl has its minimum at zero, which is where decay pulls, so it helps here. It would not if the minimum were elsewhere.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'first-step',
      question:
        'With learning rate 0.01, the first gradient of a weight is −250. By how much does Adam change the weight?',
      answer: 0.01,
      tolerance: 0.0001,
      explanation:
        'The corrected moments give −250 / 250 = −1, so the change is −0.01 × (−1) = +0.01.',
    },
    {
      kind: 'numeric',
      id: 'decay',
      question:
        'AdamW with η = 0.1 and λ = 0.1 updates a weight equal to 2. How much does the decay term alone subtract?',
      answer: 0.02,
      tolerance: 0.0001,
      explanation: 'η × λ × θ = 0.1 × 0.1 × 2 = 0.02.',
    },
    {
      kind: 'choice',
      id: 'l2',
      question: 'For which optimizer are an L2 penalty and weight decay the same update?',
      options: [
        'Adam, at every step',
        'Plain gradient descent without momentum',
        'RMSProp, at every step',
      ],
      answer: 1,
      explanation:
        'Plain gradient descent applies the gradient unchanged, so the penalty becomes exactly a shrink by ηλθ. Adaptive methods rescale it.',
    },
  ],
  references: [
    {
      title: 'Kingma and Ba, Adam: A Method for Stochastic Optimization',
      url: 'https://arxiv.org/abs/1412.6980',
      note: 'Algorithm 1: the moment estimates, bias correction and update, with the default settings.',
    },
    {
      title: 'Loshchilov and Hutter, Decoupled Weight Decay Regularization',
      url: 'https://arxiv.org/abs/1711.05101',
      note: 'Algorithm 2 and Proposition 2: AdamW, and why L2 regularization differs from weight decay for adaptive methods.',
    },
  ],
};
