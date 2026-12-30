import type { LessonDefinition } from '../../types';
import { forwardPassEquations } from '../../equations/neural-networks';

export const lesson: LessonDefinition = {
  slug: 'forward-propagation',
  objectives: [
    'Run a small network forward by hand',
    'Give the shape of every weight matrix, bias and activation',
    'Count the parameters of a network and say how they are initialised',
  ],
  sections: [
    {
      id: 'layer-by-layer',
      title: 'One layer feeds the next',
      body: `
A **multilayer perceptron** is a chain of dense layers. The input is the activation of layer 0. Each layer takes the activation before it, multiplies by its weights, adds its bias and applies its activation function. The last activation is the output.

This is **forward propagation**. Nothing is learned during it: the weights are fixed, and the numbers flow one way.`,
      equations: forwardPassEquations,
      labId: 'forward-pass',
      tryThis:
        'Step through all seven positions. Then move input x1 and watch every later value change while the line widths, which are the weights, stay the same.',
    },
    {
      id: 'worked-example',
      title: 'A network you can do on paper',
      body: `
Take input $\\mathbf{x} = [1, 2]$, a hidden layer with ReLU and one linear output, with

$$W_1 = \\begin{bmatrix}1 & -1\\\\ 0.5 & 0.5\\end{bmatrix},\\ \\mathbf{b}_1 = \\begin{bmatrix}0\\\\ -1\\end{bmatrix},\\ W_2 = \\begin{bmatrix}2 & 1\\end{bmatrix},\\ b_2 = 0.5$$

The hidden layer gives $\\mathbf{z}_1 = [1 - 2,\\ 0.5 + 1 - 1] = [-1, 0.5]$, and ReLU turns this into $\\mathbf{a}_1 = [0, 0.5]$. The output is $2 \\times 0 + 1 \\times 0.5 + 0.5 = 1$.

The first hidden neuron contributed nothing here, because its $z$ was negative.`,
    },
    {
      id: 'shapes',
      title: 'Shapes, batches and parameter counts',
      body: `
A layer with $n$ inputs and $m$ outputs has a weight matrix of shape $[m, n]$ and a bias of length $m$, so $mn + m$ parameters. Layer sizes 2, 3, 3, 1 give $9 + 12 + 4 = 25$ parameters.

Real code runs many examples together. With one example per row, $X$ has shape $[N, n]$ and the layer computes $Z = XW^{\\top} + \\mathbf{b}$, of shape $[N, m]$. It is the same arithmetic as before, once for each row.`,
      labId: 'forward-pass',
      labConfig: { depth: '1', width: '4' },
      tryThis:
        'With one hidden layer of 4 neurons the parameter count reads 17. Change to 5 neurons and it reads 21.',
    },
    {
      id: 'initialisation',
      title: 'Where the first weights come from',
      body: `
Before training, weights are drawn at random. If every neuron in a layer started with the same weights, they would compute the same value, receive the same gradient and stay identical for ever.

The spread matters too. Weights that are too large blow activations up layer after layer, and weights that are too small shrink them towards 0. **Xavier** initialisation uses variance $2/(n + m)$ and suits tanh and sigmoid. **He** initialisation uses $2/n$ and suits ReLU, which zeroes about half of what reaches it.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'count',
      question: 'How many parameters does a network with layer sizes 4, 5, 2 have?',
      answer: 37,
      tolerance: 0.001,
      explanation: 'Layer 1 has 4 × 5 + 5 = 25 and layer 2 has 5 × 2 + 2 = 12, for 37.',
    },
    {
      kind: 'choice',
      id: 'weight-shape',
      question: 'A layer takes 8 numbers and produces 3. What is the shape of W?',
      options: ['[3, 8]', '[8, 3]', '[8, 8]'],
      answer: 0,
      explanation: 'One row per neuron and one column per input, so that W x has 3 entries.',
    },
  ],
};
