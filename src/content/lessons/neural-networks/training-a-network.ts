import type { LessonDefinition } from '../../types';
import { trainingEquations } from '../../equations/neural-networks';

const [loss, update] = trainingEquations;

export const lesson: LessonDefinition = {
  slug: 'training-a-network',
  objectives: [
    'Name the four stages of the training loop',
    'Count the updates in an epoch from the batch size',
    'Explain why XOR needs a hidden layer',
    'Read loss and accuracy curves, including a run that has gone wrong',
  ],
  sections: [
    {
      id: 'loop',
      title: 'Forward, loss, backward, update',
      body: `
A network starts with random weights, so its predictions start as guesses. **Training** changes the weights a little at a time so that a loss goes down. One update has four stages:

1. **Forward:** run some inputs through the network to get predictions.
2. **Loss:** compare the predictions with the correct answers and reduce the difference to one number.
3. **Backward:** use backpropagation to get the gradient of that number for every weight and bias.
4. **Update:** move each parameter a short step against its gradient.

Here the task is to tell two classes of points apart. The network ends in one number, a **logit** $z$, and $\\sigma(z)$ is the probability of class 1. The loss is binary cross entropy.`,
      equations: loss && update ? [loss, update] : [],
      labId: 'network-trainer',
      tryThis:
        'Press "One epoch" a few times and watch the line move, then press Train. The training loss starts at 0.77 with 63% of points correct. By epoch 50 it is about 0.05 with 99% correct.',
    },
    {
      id: 'batches',
      title: 'Batches and epochs',
      body: `
Each update uses a few points, a **mini-batch**, rather than all of them. The gradient of a small batch is a noisy estimate of the gradient of the whole set, but it is much cheaper, so you get many more steps for the same work.

An **epoch** is one pass over all the training points. The lab holds 150 points for training. With a batch size of 16, one epoch is 10 updates: nine batches of 16 and a last one of 6. The points are shuffled before each epoch so that the batches differ.

The **learning rate** sets the length of each step, and the **optimizer** decides how past gradients shape it. The lab starts with [Adam](/learn/adam).`,
    },
    {
      id: 'hidden',
      title: 'Why XOR needs a hidden layer',
      body: `
In XOR data the class depends on whether the two coordinates have the same sign. With no hidden layer the network is one neuron, $z = w_1x_1 + w_2x_2 + b$, and the places where $z = 0$ form a straight line. No straight line leaves both diagonal pairs of quadrants on separate sides.

A hidden layer fixes this. Each hidden unit draws its own line, and the output combines them into a boundary that can bend. The nonlinear activation is essential: without it, two layers collapse into one linear map and the boundary stays straight.`,
      labId: 'network-trainer',
      labConfig: { layers: [] },
      tryThis:
        'Train with no hidden layer: after 50 epochs the loss is still 0.68 and about a third of the points are wrong. Then press "Add hidden layer" and train again.',
    },
    {
      id: 'curves',
      title: 'Read the curves',
      body: `
The loss curve shows whether training is working. A healthy run falls quickly and then flattens. A curve that stays near $\\ln 2 \\approx 0.69$ means the network is doing no better than a coin toss on two balanced classes. A curve that jumps upwards usually means the learning rate is too high.

Accuracy counts how many points fall on the correct side of probability 0.5. It moves in jumps and ignores how confident the network is, so loss can improve while accuracy stays the same.

The dashed lines are measured on points that training never uses. The next lesson, on [generalisation](/learn/generalization), is about why.`,
      labId: 'network-trainer',
      labConfig: { dataset: 'circles', layers: [6], optimizer: 'sgd', learningRate: 20 },
      tryThis:
        'Train for a while. The loss leaps from 0.70 to well above 2 and keeps jumping. Then lower the learning rate to about 0.3, press "Reset weights" and train again.',
      advanced: `
The loss is computed from the logit directly, as $\\operatorname{softplus}(z) - yz$, which equals the cross entropy of $\\sigma(z)$ against $y$. Taking the logarithm of a rounded probability would give infinity once $\\sigma(z)$ rounds to 0 or 1. The gradient with respect to the logit is $\\sigma(z) - y$.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'updates',
      question:
        'A training set has 300 points and the batch size is 32. How many updates are in one epoch?',
      answer: 10,
      tolerance: 0,
      explanation: 'Nine batches of 32 cover 288 points, and a tenth batch takes the last 12.',
    },
    {
      kind: 'choice',
      id: 'order',
      question: 'Which stage produces the gradients?',
      options: ['The forward pass', 'The backward pass', 'The parameter update'],
      answer: 1,
      explanation:
        'Backpropagation computes them. The update only uses them, and the forward pass supplies the values they need.',
    },
    {
      kind: 'choice',
      id: 'linear',
      question:
        'A network has two layers but no activation between them. What can its boundary be?',
      options: ['Any curve, given enough units', 'Two straight lines', 'One straight line'],
      answer: 2,
      explanation: 'Two linear maps in a row are one linear map, so depth adds nothing here.',
    },
  ],
};
