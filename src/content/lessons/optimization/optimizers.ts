import type { LessonDefinition } from '../../types';
import { momentumEquations, rmspropEquations } from '../../equations/optimization';

export const lesson: LessonDefinition = {
  slug: 'optimizers',
  objectives: [
    'Compute a momentum velocity over two steps',
    'Explain why RMSProp gives each parameter its own step size',
    'Compare optimizers without declaring one of them best',
  ],
  sections: [
    {
      id: 'momentum',
      title: 'Momentum remembers the direction',
      body: `
**Momentum** keeps a *velocity*: the old velocity times $\\beta$, plus the new gradient. The step follows the velocity instead of the gradient.

In a narrow valley the across-valley part of the gradient keeps changing sign, so those contributions partly cancel. The along-valley part keeps the same sign, so it accumulates. With $\\beta = 0.9$ a steady gradient builds up to ten times its own size, so momentum usually wants a smaller learning rate.`,
      equations: momentumEquations,
      labId: 'descent-2d',
      labConfig: { surface: 'valley', x: -4, y: 2, optimizer: 'momentum', lr: 0.03, steps: 100 },
      tryThis:
        'Step through the first updates. The velocity table shows the along-valley component growing while the path overshoots and curves back.',
    },
    {
      id: 'rmsprop',
      title: 'RMSProp rescales each parameter',
      body: `
**RMSProp** keeps a running average $s$ of each squared gradient component and divides the gradient by $\\sqrt{s}$. A parameter with consistently large gradients gets smaller multipliers, and one with small gradients gets larger ones.

The first step shows this. With $\\rho = 0.9$, $s = 0.1 g^2$, so every component moves by $\\eta / \\sqrt{0.1} \\approx 3.16\\,\\eta$, whatever the size of its gradient.`,
      equations: rmspropEquations,
    },
    {
      id: 'comparing',
      title: 'Comparing fairly',
      body: `
On the valley from $(-4, 2)$, with the learning rates the lab starts with, the number of steps to reach a loss of 0.01 is 63 for gradient descent, 43 for momentum, 42 for RMSProp and 48 for Adam.

That is a fact about one surface, one start and one set of rates. Change the rates and the order changes. A comparison is only as good as the tuning behind each entry.`,
      labId: 'optimizer-comparison',
      tryThis:
        'Raise the rate for gradient descent to 0.3. It now reaches the target in fewer than 63 steps, and the ranking is different.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'velocity',
      question:
        'With β = 0.9 and velocity starting at 0, the gradients are 4 and then 2. What is the velocity after the second step?',
      answer: 5.6,
      tolerance: 0.001,
      explanation: 'The first velocity is 4. The second is 0.9 × 4 + 2 = 5.6.',
    },
    {
      kind: 'choice',
      id: 'scaling',
      question: 'You multiply every gradient of one parameter by 1000. What happens under RMSProp?',
      options: [
        'Its steps become about 1000 times larger',
        'Its steps stay about the same size',
        'Its steps become about 1000 times smaller',
      ],
      answer: 1,
      explanation:
        'The gradient and the square root of its mean square both grow by 1000, so their ratio is almost unchanged.',
    },
  ],
};
