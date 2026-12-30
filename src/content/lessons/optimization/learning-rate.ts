import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'learning-rate',
  objectives: [
    'Recognise a learning rate that is too small, reasonable or too large from a loss curve',
    'Work out the largest stable rate for a quadratic loss',
    'Explain why one rate can be too large in one direction and too small in another',
  ],
  sections: [
    {
      id: 'three-regimes',
      title: 'Too small, reasonable, too large',
      body: `
On $L = x^2$ each step multiplies $x$ by $1 - 2\\eta$. That single factor tells the whole story.

- $\\eta = 0.01$ gives 0.98: progress, but slowly.
- $\\eta = 0.2$ gives 0.6: a quick, smooth approach.
- $\\eta = 0.5$ gives 0: this parabola is solved in one step.
- $\\eta = 0.9$ gives −0.8: the point jumps over the minimum each time, yet still closes in.
- $\\eta = 1.2$ gives −1.4: every jump lands farther away. The run *diverges*.`,
      labId: 'descent-1d',
      tryThis:
        'Choose the Diverging preset and play it. The loss grows at every step, and the run is stopped at step 39, when x passes one million.',
    },
    {
      id: 'curvature',
      title: 'The limit comes from curvature',
      body: `
The *curvature* of a loss is how fast its slope changes. For $L = x^2$ the slope is $2x$, so the curvature is 2.

For a quadratic with largest curvature $\\lambda_{\\max}$, gradient descent is stable only if $\\eta < 2 / \\lambda_{\\max}$. At exactly that value it bounces for ever, and above it the run diverges. Here the limit is $2/2 = 1$.

Real losses are not quadratics, so the limit changes from place to place. It is one reason training can run well for a while and then blow up.`,
    },
    {
      id: 'two-directions',
      title: 'One rate for every direction',
      body: `
The valley $0.1x^2 + 2.5y^2$ has curvature 0.2 along $x$ and 5 along $y$. The steep direction sets the limit, $2/5 = 0.4$.

At $\\eta = 0.38$ the $y$ value goes 2, −1.8, 1.62: it swings across the valley. Meanwhile $x$ only shrinks by a factor of 0.924 per step. Lowering the rate calms $y$ and makes $x$ slower still.`,
      labId: 'descent-2d',
      labConfig: { surface: 'valley', x: -4, y: 2, lr: 0.38, steps: 100 },
      tryThis:
        'Play the run and watch y change sign at every step. Then set the learning rate just above 0.4: the swings now grow.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'limit',
      question:
        'The largest curvature of a quadratic loss is 8. What is the stability limit for η?',
      answer: 0.25,
      tolerance: 0.001,
      explanation: 'The limit is 2 divided by the largest curvature: 2 / 8 = 0.25.',
    },
    {
      kind: 'choice',
      id: 'diagnose',
      question: 'A loss curve rises faster at every step. What is the most sensible first change?',
      options: ['Run for more steps', 'Raise the learning rate', 'Lower the learning rate'],
      answer: 2,
      explanation:
        'Growth that accelerates is the sign of steps that overshoot by more each time. A smaller rate shortens them.',
    },
  ],
};
