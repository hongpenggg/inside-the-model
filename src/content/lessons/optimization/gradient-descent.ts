import type { LessonDefinition } from '../../types';
import { gradientDescentEquations } from '../../equations/optimization';

export const lesson: LessonDefinition = {
  slug: 'gradient-descent',
  objectives: [
    'State the gradient descent update and say what each part does',
    'Carry out a few steps by hand on a simple loss',
    'Say what a stopped run does and does not tell you',
  ],
  sections: [
    {
      id: 'downhill',
      title: 'Walking downhill without a map',
      body: `
Training a model means finding numbers, its *parameters*, that make a *loss* small. The loss says how wrong the model is. With millions of parameters you cannot try every combination, and you cannot see the whole loss.

What you can do is measure the slope where you stand. The [gradient](/learn/gradients) points the way the loss rises fastest, so you move the opposite way. Then you measure again. That loop is **gradient descent**.`,
      labId: 'descent-1d',
      tryThis:
        'The parabola starts at x = 2.5 with slope 5. Press next step once. The point moves to 1.5 and the loss falls from 6.25 to 2.25.',
    },
    {
      id: 'update-rule',
      title: 'The update rule',
      body: `
Write $\\theta$ for the parameters and $\\eta$ for the *learning rate*, a small positive number you choose. One step replaces $\\theta$ with $\\theta - \\eta\\, g$, where $g$ is the gradient at $\\theta$.

Take $L = x^2$, whose slope is $2x$, and $\\eta = 0.2$. From $x = 2.5$ the step is $2.5 - 0.2 \\times 5 = 1.5$. The next is $1.5 - 0.2 \\times 3 = 0.9$. Each step multiplies $x$ by $1 - 2\\eta = 0.6$, so the point closes in on 0 without ever jumping there.

The steps shrink on their own, because the slope shrinks as you approach a flat point.`,
      equations: gradientDescentEquations,
    },
    {
      id: 'many-parameters',
      title: 'Every parameter at once',
      body: `
With two parameters the gradient has two components, and both are updated together from the same point. On the bowl $x^2 + y^2$ from $(2, 1.5)$, the gradient is $(4, 3)$. With $\\eta = 0.1$ you land on $(1.6, 1.2)$, and the loss goes from 6.25 to 4.

A network does exactly this with every weight and bias. [Backpropagation](/learn/chain-rule) is how it gets all those gradient components efficiently.`,
      labId: 'descent-2d',
      tryThis:
        'Press next step once and check the table: the gradient is (4, 3) and the step taken is (−0.4, −0.3). Then drag the start point and watch the path redraw.',
      advanced: `
A run can stop for the wrong reason. The gradient is zero at minima, but also at maxima and saddle points, and it can be tiny on a wide flat region. A small gradient says the loss is flat here, not that it is low.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'one-step',
      question: 'For L = x², start at x = 3 with learning rate 0.1. What is x after one step?',
      answer: 2.4,
      tolerance: 0.001,
      explanation: 'The slope is 2 × 3 = 6, so x becomes 3 − 0.1 × 6 = 2.4.',
    },
    {
      kind: 'choice',
      id: 'direction',
      question: 'The gradient for one weight is negative. What does gradient descent do to it?',
      options: ['Increases the weight', 'Decreases the weight', 'Leaves the weight unchanged'],
      answer: 0,
      explanation:
        'The update subtracts the learning rate times the gradient. Subtracting a negative number raises the weight, which lowers the loss.',
    },
  ],
};
