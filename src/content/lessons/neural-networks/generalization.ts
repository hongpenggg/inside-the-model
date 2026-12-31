import type { LessonDefinition } from '../../types';

const overfit = {
  dataset: 'moons',
  points: 40,
  noise: 0.35,
  validation: 0.5,
  layers: [8, 8, 8],
  seed: 3,
};

export const lesson: LessonDefinition = {
  slug: 'generalization',
  objectives: [
    'Say why training and validation data are kept apart',
    'Recognise overfitting from two loss curves',
    'Use early stopping and weight decay against it',
  ],
  sections: [
    {
      id: 'split',
      title: 'The goal is data you have not seen',
      body: `
A model is useful when it works on new inputs. **Generalisation** is how well it does that. Low loss on the training points does not show it, because the network was adjusted to fit exactly those points.

So some examples are set aside before training. This **validation set** is never used for an update. You only measure loss and accuracy on it, and it stands in for new data from the same source.`,
    },
    {
      id: 'overfitting',
      title: 'Overfitting',
      body: `
Real data contain noise: some points sit on the wrong side of any sensible boundary. A network with spare capacity can bend its boundary around those points one by one. Training loss goes on falling, but the bends are wrong for new points, so validation loss rises. This is **overfitting**.

It is most likely with few examples, noisy labels and a large network. The opposite problem, **underfitting**, is a model too limited for the pattern, such as a straight line on XOR: both losses stay high.`,
      labId: 'network-trainer',
      labConfig: overfit,
      tryThis:
        'Press Train and let it run to about epoch 400. Validation loss is lowest, about 0.17, at epoch 47. By epoch 400 training accuracy is 100%, validation accuracy is 70% and validation loss is about 1.7.',
    },
    {
      id: 'stopping',
      title: 'Early stopping',
      body: `
The simplest remedy is to keep the network from the epoch where validation loss was lowest. This is **early stopping**. In practice training carries on for some number of epochs, called the patience, in case the loss falls again, and then goes back to the best copy.

Choosing the stopping point by looking at validation loss means that number is now slightly optimistic. A final claim about quality needs a third **test set** that influenced no choice at all.`,
    },
    {
      id: 'decay',
      title: 'Weight decay',
      body: `
Sharp bends in the boundary need large weights. **Weight decay** adds a gentle pull of every weight towards zero, by adding $\\lambda w$ to its gradient:

$$w \\leftarrow w - \\eta\\,\\Big(\\frac{\\partial L}{\\partial w} + \\lambda w\\Big)$$

The strength $\\lambda$ matters. Too little changes nothing. Too much holds the weights near zero and the network cannot fit even the real pattern. More data, when you can get it, also reduces overfitting.`,
      labId: 'network-trainer',
      labConfig: { ...overfit, weightDecay: 0.03 },
      tryThis:
        'This is the same run with λ = 0.03. The lab trains with Adam, so λ acts as an L2 penalty that Adam rescales, not as the plain step above. At epoch 400 validation loss is about 0.24 and validation accuracy 95%, while training accuracy falls to 75%. Now set weight decay to 0.1 and press "Reset weights": the loss sticks near 0.69, which is guessing. These thresholds belong to this optimizer: AdamW with the same values behaves differently.',
      advanced: `
Adding $\\lambda w$ to the gradient is an **L2 penalty**, the same as adding $\\tfrac{\\lambda}{2}\\sum w^2$ to the loss. With plain gradient descent this is exactly weight decay. With Adam it is not, because Adam rescales the penalty along with the gradient. **AdamW** applies the decay separately from the gradient, so the same $\\lambda$ behaves differently there.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'curves',
      question:
        'Training loss is still falling and validation loss has risen for 100 epochs. What is happening?',
      options: [
        'The model is underfitting',
        'The model is overfitting',
        'The training has diverged',
      ],
      answer: 1,
      explanation:
        'The network keeps improving on what it has seen and gets worse on what it has not.',
    },
    {
      kind: 'choice',
      id: 'test',
      question: 'Why is a test set needed when there is already a validation set?',
      options: [
        'Choices were made by looking at validation results',
        'The validation set is used for updates',
        'Test data are always easier than validation data',
      ],
      answer: 0,
      explanation:
        'Once you pick a stopping epoch or a setting by its validation score, that score is biased upwards.',
    },
    {
      kind: 'numeric',
      id: 'decay-step',
      question:
        'A weight is 2, its loss gradient is 0, the learning rate is 0.1 and weight decay is 0.5. What is the weight after one plain gradient step?',
      answer: 1.9,
      tolerance: 0.001,
      explanation: '2 − 0.1 × (0 + 0.5 × 2) = 1.9.',
    },
  ],
};
