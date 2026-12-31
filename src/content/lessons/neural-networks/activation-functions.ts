import type { LessonDefinition } from '../../types';
import { activationEquations } from '../../equations/neural-networks';

export const lesson: LessonDefinition = {
  slug: 'activation-functions',
  objectives: [
    'Explain why a network needs nonlinear activations',
    'Compare the slopes of sigmoid, tanh and ReLU and say where each one dies',
    'Recognise GELU and SiLU as smooth relatives of ReLU',
  ],
  sections: [
    {
      id: 'why',
      title: 'Without them, depth does nothing',
      body: `
Feed one linear layer into another and expand the brackets:

$$W_2(W_1\\mathbf{x} + \\mathbf{b}_1) + \\mathbf{b}_2 = (W_2 W_1)\\,\\mathbf{x} + (W_2\\mathbf{b}_1 + \\mathbf{b}_2)$$

The right side is one linear layer with weights $W_2 W_1$. However many you stack, they can only draw straight boundaries.

A nonlinear **activation function** between the layers breaks this. It is applied to each number on its own and has no weights.`,
    },
    {
      id: 'squashing',
      title: 'Sigmoid and tanh saturate',
      body: `
The **sigmoid** squashes any number into the range 0 to 1, and **tanh** into $-1$ to 1. Both are steepest at 0 and flatten out far from it.

The flat parts matter because training multiplies the gradient by the slope. The sigmoid slope is at most 0.25, and at $z = 5$ it is only 0.0066. Even at its best, ten sigmoid layers scale a gradient by at most $0.25^{10}$, about one millionth, before the weights are counted. A neuron stuck in a flat part is **saturated**.`,
      equations: activationEquations,
      labId: 'activation-functions',
      tryThis:
        'Drag z from 0 to 5 and watch the slope fall from 0.25 to 0.0066. Switch to tanh: at z = 0 its slope is 1, and at z = 3 it is 0.0099.',
    },
    {
      id: 'relu',
      title: 'ReLU keeps the slope at 1, or 0',
      body: `
**ReLU** is $\\max(0, z)$. For positive inputs the slope is exactly 1, so gradients pass through unchanged, and it is cheap to compute. These two properties made deep networks much easier to train.

The price is the left side. Where $z < 0$ the output and the slope are both 0. If a neuron's $z$ is negative for every training example, its weights receive no gradient from the loss, so plain gradient descent leaves them unchanged: it is **dead**. Weight decay can still move them, and in a deeper layer a change upstream can revive it. **Leaky ReLU** keeps a small slope there, often 0.01, so some gradient always gets through.

At exactly 0 the graph has a corner and no derivative. Libraries pick one of the two sides, usually 0.`,
      labId: 'activation-functions',
      labConfig: { fn: 'relu', z: -2 },
      tryThis:
        'The slope at z = −2 is 0. Compare with leaky ReLU and move the leak slope: the negative side tilts.',
    },
    {
      id: 'smooth',
      title: 'GELU and SiLU round the corner',
      body: `
Many transformer models use smooth versions of ReLU. **GELU** multiplies $z$ by the probability that a standard normal variable is below $z$. **SiLU**, also called swish, multiplies $z$ by $\\sigma(z)$.

Both behave like the identity for large positive $z$, approach 0 for large negative $z$, and dip slightly below 0 in between: $\\mathrm{GELU}(-1) \\approx -0.159$ and $\\mathrm{SiLU}(-1) \\approx -0.269$. Their slopes change gradually, so there is no corner.`,
      advanced: `
The exact GELU needs the error function: $\\Phi(z) = \\tfrac12\\bigl(1 + \\mathrm{erf}(z/\\sqrt{2})\\bigr)$. Some code instead uses a tanh approximation, which stays within 0.001 of it. The two give slightly different numbers, so a model should be run with the form it was trained with.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'sigmoid-slope',
      question: 'What is the slope of the sigmoid at z = 0?',
      answer: 0.25,
      tolerance: 0.001,
      explanation: 'The slope is σ(z)(1 − σ(z)), and σ(0) = 0.5, so 0.5 × 0.5 = 0.25.',
    },
    {
      kind: 'choice',
      id: 'linear-stack',
      question: 'A network has five dense layers and no activation functions. What can it compute?',
      options: [
        'Only what one linear layer can',
        'Any continuous function at all',
        'Curves of degree five',
      ],
      answer: 0,
      explanation: 'Composing linear maps with biases gives another linear map with a bias.',
    },
    {
      kind: 'choice',
      id: 'dead',
      question: 'When is a ReLU neuron called dead?',
      options: [
        'Its weights are all equal to one',
        'Its output is above 0 on every example',
        'Its z is negative on every example',
      ],
      answer: 2,
      explanation:
        'Then its slope is 0 for every example, so no gradient reaches the weights that feed it.',
    },
  ],
};
