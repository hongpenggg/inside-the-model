import type { Concept } from '../types';

const group = 'Neural networks';

export const concepts: Concept[] = [
  {
    slug: 'neuron',
    title: 'Neuron',
    definition:
      'One unit of a network: it takes a weighted sum of its inputs, adds a bias and applies an activation function, $a = \\phi(\\mathbf{w}\\cdot\\mathbf{x} + b)$. The name is borrowed from biology, but it is only this calculation.',
    group,
    prerequisites: ['dot-product'],
    related: ['weight', 'bias'],
    topics: ['perceptron'],
  },
  {
    slug: 'weight',
    title: 'Weight',
    definition:
      'A learned number that multiplies one input of a neuron. For inputs on similar scales, its size sets how strongly that input moves the weighted sum, and its sign sets the direction. Size alone does not say how much the input matters to the final output.',
    group,
    prerequisites: [],
    related: ['neuron', 'weight-initialization'],
    topics: ['perceptron'],
  },
  {
    slug: 'bias',
    title: 'Bias',
    definition:
      'A learned number added to a neuron’s weighted sum. It shifts the point where the neuron switches on, so the decision boundary need not pass through the origin.',
    group,
    prerequisites: [],
    related: ['neuron', 'weight'],
    topics: ['perceptron'],
  },
  {
    slug: 'layer',
    title: 'Layer',
    definition:
      'A set of neurons that read the same inputs. A dense layer is one matrix multiplication, one addition and one activation: $\\mathbf{a} = \\phi(W\\mathbf{x} + \\mathbf{b})$.',
    group,
    prerequisites: ['neuron', 'matrix-multiplication'],
    related: ['forward-propagation'],
    topics: ['perceptron', 'forward-propagation'],
  },
  {
    slug: 'activation-function',
    title: 'Activation function',
    definition:
      'A nonlinear function applied to each pre-activation, such as ReLU or tanh. Without it, any number of layers would compute a single linear map.',
    group,
    prerequisites: ['neuron'],
    related: ['relu', 'saturation'],
    topics: ['activation-functions'],
  },
  {
    slug: 'relu',
    title: 'ReLU',
    definition:
      'The rectified linear unit, $\\max(0, z)$. Its slope is 1 for positive inputs and 0 for negative ones. A neuron that is negative for every example gets no gradient and stops learning.',
    group,
    prerequisites: ['activation-function'],
    related: ['saturation'],
    topics: ['activation-functions'],
  },
  {
    slug: 'saturation',
    title: 'Saturation',
    definition:
      'The region where an activation is nearly flat, such as a sigmoid far from 0. The slope is close to zero there, so very little gradient passes back through.',
    group,
    prerequisites: ['activation-function', 'derivative'],
    related: ['relu'],
    topics: ['activation-functions'],
  },
  {
    slug: 'forward-propagation',
    title: 'Forward propagation',
    definition:
      'Computing a network’s output from its input, one layer after another. The intermediate values are kept, because the backward pass needs them.',
    group,
    prerequisites: ['layer', 'activation-function'],
    related: ['backpropagation'],
    topics: ['forward-propagation'],
  },
  {
    slug: 'computational-graph',
    title: 'Computation graph',
    definition:
      'A record of a calculation as nodes for values and edges from each value to the operations that use it. It has no cycles, so it can be evaluated in order and differentiated in reverse order.',
    group,
    prerequisites: [],
    related: ['automatic-differentiation', 'backpropagation'],
    topics: ['backpropagation'],
  },
  {
    slug: 'backpropagation',
    title: 'Backpropagation',
    definition:
      'The chain rule applied from the loss backwards through a computation graph. Each operation multiplies the gradient it receives by its local derivative, and gradients add where paths meet.',
    group,
    prerequisites: ['chain-rule', 'computational-graph', 'forward-propagation'],
    related: ['gradient'],
    topics: ['backpropagation'],
  },
  {
    slug: 'automatic-differentiation',
    title: 'Automatic differentiation',
    definition:
      'Computing exact derivatives of a program by applying a known derivative rule to each elementary operation. Reverse mode, which gets every input’s gradient in one backward pass, is what trains neural networks.',
    group,
    prerequisites: ['computational-graph', 'chain-rule'],
    related: ['backpropagation', 'finite-difference'],
    topics: ['backpropagation'],
  },
  {
    slug: 'weight-initialization',
    title: 'Weight initialisation',
    definition:
      'Choosing random starting weights. They must differ so neurons do not stay identical, and their spread is scaled to the layer width (Xavier or He) so signals neither blow up nor die out.',
    group,
    prerequisites: ['weight', 'layer'],
    related: ['activation-function'],
    topics: ['forward-propagation'],
  },
  {
    slug: 'training-loop',
    title: 'Training loop',
    definition:
      'The repeated cycle of training: run a forward pass on a batch, measure the loss, run a backward pass for the gradients, and update the parameters.',
    group,
    prerequisites: ['backpropagation', 'loss-function'],
    related: ['epoch'],
    topics: ['training-a-network'],
  },
  {
    slug: 'epoch',
    title: 'Epoch',
    definition:
      'One pass over the whole training set. With 150 points and batches of 16, an epoch is 10 updates: nine of 16 points and one of 6.',
    group,
    prerequisites: ['training-loop'],
    related: ['training-loop'],
    topics: ['training-a-network'],
  },
  {
    slug: 'decision-boundary',
    title: 'Decision boundary',
    definition:
      'The set of inputs where a classifier is undecided between classes, for two classes the place where the probability is 0.5. A single neuron can only make it a straight line or a flat plane.',
    group,
    prerequisites: ['neuron'],
    related: ['activation-function'],
    topics: ['training-a-network', 'perceptron'],
  },
  {
    slug: 'validation-set',
    title: 'Validation set',
    definition:
      'Examples kept out of training and used to check how the model does on data it has not fitted, and to choose settings such as when to stop. A final, unused test set is needed for an unbiased result.',
    group,
    prerequisites: ['training-loop'],
    related: ['generalization', 'overfitting'],
    topics: ['generalization'],
  },
  {
    slug: 'overfitting',
    title: 'Overfitting',
    definition:
      'Fitting the particular training examples, noise included, at the cost of new ones. The usual sign is training loss that keeps falling while validation loss rises.',
    group,
    prerequisites: ['validation-set'],
    related: ['generalization'],
    topics: ['generalization'],
  },
  {
    slug: 'generalization',
    title: 'Generalisation',
    definition:
      'How well a model does on new data from the same source as its training data. It is what training is for, and it can only be estimated on data the model did not learn from.',
    group,
    prerequisites: ['training-loop'],
    related: ['overfitting', 'validation-set'],
    topics: ['generalization'],
  },
];
