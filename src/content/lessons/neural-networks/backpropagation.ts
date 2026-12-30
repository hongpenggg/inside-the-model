import type { LessonDefinition } from '../../types';
import { backpropEquations } from '../../equations/neural-networks';

const [neuron, accumulation, update] = backpropEquations;

export const lesson: LessonDefinition = {
  slug: 'backpropagation',
  objectives: [
    'Draw a calculation as a computation graph',
    'Get each gradient as upstream gradient times local derivative',
    'Add gradients where a value is used more than once',
    'Take one gradient-descent step and check that the loss fell',
  ],
  sections: [
    {
      id: 'graph',
      title: 'Write the calculation as a graph',
      body: `
Training asks how the loss changes when each weight changes. Start by breaking the calculation into small operations. For one neuron with a squared-error loss:

$$z = wx + b, \\qquad a = \\tanh z, \\qquad L = \\tfrac12 (a - y)^2$$

Each value is a node, with edges from the values it was computed from. This is a **computation graph**. The forward pass fills it from the inputs to the loss. With $w = 0.5$, $x = 2$, $b = -0.5$ and $y = 1$ it gives $z = 0.5$, $a \\approx 0.4621$ and $L \\approx 0.1447$.`,
      labId: 'backpropagation',
      tryThis:
        'Step forward to the loss, then keep stepping. At the end, ∂L/∂w is −0.846 and ∂L/∂b is −0.423, and the central differences agree.',
    },
    {
      id: 'backward',
      title: 'Go backwards, one local derivative at a time',
      body: `
Every operation knows its own **local derivative**: how its output changes with each input. A sum passes a change straight through. A product $wx$ changes with $w$ at rate $x$.

Set $\\partial L/\\partial L = 1$ and visit the operations in reverse order. Each one passes back

$$\\text{upstream gradient} \\times \\text{local derivative}$$

to each of its inputs. That is the chain rule, and doing it in this order is **backpropagation**. The product $(a - y)\\,\\phi'(z)$ is computed once and reused for both $w$ and $b$.`,
      equations: neuron ? [neuron] : [],
    },
    {
      id: 'accumulation',
      title: 'Gradients add where paths meet',
      body: `
A value can feed more than one operation. Then the loss depends on it along several paths, and its gradient is the sum of what each path sends back.

In the lab below, $h = wx$ and $z = wh + b$, so $w$ is used twice. With $w = 0.5$ and $x = 2$, each path contributes $-1$, and $\\partial L/\\partial w = -2$. Networks that reuse weights across positions or time steps add them up in the same way.`,
      equations: accumulation ? [accumulation] : [],
      labId: 'backpropagation',
      labConfig: { graph: 'shared' },
      tryThis:
        'Use "Jump to backward" and step on. The gradient of w is −1 after the first contribution and −2 after the second.',
    },
    {
      id: 'update',
      title: 'Step against the gradient',
      body: `
A gradient points in the direction that raises the loss, so move the other way, scaled by the **learning rate** $\\eta$. For the neuron above with $\\eta = 0.5$, $w$ becomes $0.5 + 0.5 \\times 0.846 = 0.923$ and $b$ becomes $-0.288$. The loss drops from 0.1447 to 0.0036.

Training repeats this: forward, backward, step. A step that is too long can raise the loss instead.`,
      equations: update ? [update] : [],
      advanced: `
This method is **reverse-mode automatic differentiation**. One backward pass gives the derivative of one output with respect to every input, at a cost similar to the forward pass. Estimating each derivative by finite differences would need two forward passes per parameter, which is hopeless with millions of them. Finite differences remain useful as a test that the backward pass is right.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'local',
      question: 'z = w × x + b with x = 3. The gradient arriving at z is 2. What is ∂L/∂w?',
      answer: 6,
      tolerance: 0.001,
      explanation: 'Upstream gradient 2 times local derivative x = 3 gives 6.',
    },
    {
      kind: 'choice',
      id: 'fan-out',
      question: 'A value is used by two operations. How are the two incoming gradients combined?',
      options: ['They are added', 'They are multiplied', 'The larger one is kept'],
      answer: 0,
      explanation: 'The loss changes along both paths at once, so the two effects add.',
    },
    {
      kind: 'choice',
      id: 'why-reverse',
      question: 'Why do neural networks differentiate from the loss backwards?',
      options: [
        'It avoids storing any intermediate values',
        'It is the only way to apply the chain rule',
        'One pass gives the gradient of every weight',
      ],
      answer: 2,
      explanation:
        'There is one loss and very many weights, so starting at the loss shares the work between them.',
    },
  ],
};
