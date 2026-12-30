import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'loss-landscapes',
  objectives: [
    'Tell a local minimum, a global minimum and a saddle point apart',
    'Explain what ill-conditioning does to gradient descent',
    'Say which features of small pictures may not carry over to large networks',
  ],
  sections: [
    {
      id: 'local-minima',
      title: 'Local minima',
      body: `
A **local minimum** is lower than everything near it. A **global minimum** is lower than everything. Gradient descent only sees the slope where it is, so it can settle in a local minimum and stay.

The curve $x^4 - 3x^2 + x$ has two dips. The right one is near $x = 1.13$ with loss −1.07. The left one, near $x = -1.30$, is much lower at −3.51.`,
      labId: 'descent-1d',
      labConfig: { curve: 'two-wells', x: 2, lr: 0.05 },
      tryThis:
        'Play the run from x = 2: it stops in the right-hand dip after 14 steps. Then drag the start to the left of 0 and it finds the lower one.',
    },
    {
      id: 'saddle-points',
      title: 'Saddle points',
      body: `
At a **saddle point** the gradient is zero, but the loss rises in some directions and falls in others. On $x^2 - y^2$ the origin is a minimum along $x$ and a maximum along $y$.

Start near $y = 0$ and descent first heads for the origin, slows to a crawl, and only then speeds away along $y$. The loss curve shows a long flat stretch followed by a sudden drop. In many dimensions there are many ways to go down, and Dauphin and colleagues argue that saddle points, with the plateaus around them, are a more common obstacle there than poor local minima.`,
      labId: 'descent-2d',
      labConfig: { surface: 'saddle', x: 2.5, y: 0.01, lr: 0.1, steps: 30 },
      tryThis:
        'Play the run, then drag the start so that y is exactly 0. Now it heads straight for the saddle and never leaves the x axis.',
    },
    {
      id: 'ill-conditioning',
      title: 'Narrow valleys',
      body: `
A loss is **ill-conditioned** when its curvature differs greatly between directions. The ratio of the largest curvature to the smallest is the *condition number*. For $0.1x^2 + 2.5y^2$ it is $5 / 0.2 = 25$.

The steep direction forces a small learning rate, and the flat direction then crawls. The gradient also points mostly across the valley rather than along it. [Momentum and RMSProp](/learn/optimizers) both address this.`,
      advanced: `
Two-parameter pictures are guides, not proofs. A network's loss has millions of dimensions, symmetric copies of the same solution, and wide connected regions of low loss. What does carry over is the local arithmetic: slopes, curvature and the size of a step.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'saddle',
      question: 'The gradient is zero, and the loss falls if you move one way. What is this point?',
      options: ['A local minimum', 'A global minimum', 'A saddle point or a maximum'],
      answer: 2,
      explanation: 'A minimum has no downhill direction at all, so the point cannot be one.',
    },
    {
      kind: 'numeric',
      id: 'condition',
      question: 'A quadratic loss has curvatures 0.5 and 20. What is its condition number?',
      answer: 40,
      tolerance: 0.001,
      explanation: 'The largest divided by the smallest: 20 / 0.5 = 40.',
    },
  ],
  references: [
    {
      title: 'Dauphin et al., Identifying and attacking the saddle point problem',
      url: 'https://arxiv.org/abs/1406.2572',
      note: 'The argument that saddle points, not poor local minima, slow training in high dimensions.',
    },
  ],
};
