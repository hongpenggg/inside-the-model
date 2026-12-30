import type { LessonDefinition } from '../../types';
import { denseLayerEquations } from '../../equations/neural-networks';

export const lesson: LessonDefinition = {
  slug: 'perceptron',
  objectives: [
    'Compute the output of a neuron from its inputs, weights and bias',
    'Read the line that a two-input perceptron draws',
    'Explain why one neuron cannot compute exclusive or',
  ],
  sections: [
    {
      id: 'weighted-vote',
      title: 'A neuron is a weighted sum and a threshold',
      body: `
A neuron receives a few numbers, the **inputs**. It multiplies each one by its own **weight**, adds the results, and adds one more number called the **bias**.

$$z = \\mathbf{w}\\cdot\\mathbf{x} + b$$

A large positive weight means "this input pushes towards yes". A negative weight pushes the other way. The bias says how much push is needed: a bias of $-1.5$ means the weighted inputs must exceed 1.5 before $z$ turns positive.

The **perceptron** answers 1 if $z > 0$ and 0 otherwise. With weights $[1, 1]$ and bias $-1.5$, only the input $[1, 1]$ gets $z = 0.5 > 0$, so the neuron computes logical AND.`,
      labId: 'dense-layer',
      labConfig: { x: [1, 1], weights: [[1, 1]], bias: [-1.5], activation: 'identity' },
      tryThis:
        'Set x2 to 0 and read z. It is −0.5, so the perceptron answers 0. Then raise the bias to −0.5 and try all four inputs: which logical function is it now?',
    },
    {
      id: 'a-line',
      title: 'A perceptron draws a straight line',
      body: `
With two inputs, the points where $z = 0$ form a line. For the AND neuron it is $x_1 + x_2 = 1.5$. Points on one side get 1, points on the other get 0.

The weights set the direction of the line: the weight vector is at right angles to it and points to the "yes" side. The bias slides the line without turning it. With three or more inputs the line becomes a flat plane, but the picture is the same.`,
    },
    {
      id: 'learning-rule',
      title: 'Learning from mistakes',
      body: `
The original perceptron learns with one rule. For each example, compare the target with the output and nudge the weights by the difference:

$$\\mathbf{w} \\leftarrow \\mathbf{w} + \\eta\\,(y - \\hat{y})\\,\\mathbf{x}, \\qquad b \\leftarrow b + \\eta\\,(y - \\hat{y})$$

Start with $\\mathbf{w} = [0, 0]$, $b = 0$ and $\\eta = 1$. The example $[1, 1]$ should give 1, but $z = 0$ gives 0. The error is $1 - 0 = 1$, so the new weights are $[1, 1]$ and the new bias is 1.

If some line separates the two classes, this rule finds one after a finite number of mistakes. If none does, it never settles.`,
    },
    {
      id: 'xor',
      title: 'What one line cannot do',
      body: `
Exclusive or (XOR) is 1 when exactly one of two inputs is 1. Its two "yes" points sit on one diagonal of a square and its two "no" points on the other. No straight line separates them.

The algebra says the same. XOR needs $b \\le 0$, $w_1 + b > 0$, $w_2 + b > 0$ and $w_1 + w_2 + b \\le 0$. Adding the middle two gives $w_1 + w_2 + 2b > 0$. Subtracting the last leaves $b > 0$, which contradicts the first.

The way out is to feed the outputs of some neurons into another neuron. That is a network, and the neurons in between are a **hidden layer**.`,
    },
    {
      id: 'layer',
      title: 'Many neurons at once: a layer',
      body: `
Neurons that read the same inputs form a **dense layer**. Stack their weight vectors as the rows of a matrix $W$, and one matrix multiplication computes every weighted sum together. An **activation function** $\\phi$ then replaces the hard threshold.

With 3 inputs and 2 neurons, $W$ is $2 \\times 3$ and $\\mathbf{b}$ has 2 entries: 8 numbers that training can change.`,
      equations: denseLayerEquations,
      labId: 'dense-layer',
      tryThis:
        'Neuron 2 outputs 0 because its z is −2.3. Raise its bias until it speaks: the output leaves 0 once the bias is above 1.3.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'pre-activation',
      question: 'A neuron has weights [2, −1], bias 1 and input [3, 4]. What is z?',
      answer: 3,
      tolerance: 0.001,
      explanation: '2 × 3 + (−1) × 4 + 1 = 6 − 4 + 1 = 3.',
    },
    {
      kind: 'choice',
      id: 'bias-role',
      question: 'What does changing only the bias of a two-input perceptron do to its line?',
      options: ['It shifts the line sideways', 'It rotates the line', 'It bends the line'],
      answer: 0,
      explanation:
        'The weights fix the direction of the line. The bias changes where it sits without turning it.',
    },
    {
      kind: 'choice',
      id: 'xor-check',
      question: 'Why can a single perceptron not compute XOR?',
      options: [
        'Its learning rate is too small',
        'It only accepts positive inputs',
        'No straight line separates the two classes',
      ],
      answer: 2,
      explanation: 'One neuron splits the plane with one line, and XOR needs more than that.',
    },
  ],
};
