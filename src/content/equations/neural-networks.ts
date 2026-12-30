import type { EquationDefinition, SymbolDefinition } from '../types';

const w: SymbolDefinition = {
  id: 'w',
  label: 'Weights',
  latex: 'W',
  role: 'param',
  shape: '[neurons, inputs]',
  operationId: 'product',
  meaning:
    'One row per neuron, one column per input. $W_{ji}$ says how strongly input $i$ pushes neuron $j$, and in which direction.',
};
const x: SymbolDefinition = {
  id: 'x',
  label: 'Input',
  latex: '\\mathbf{x}',
  role: 'input',
  shape: '[inputs]',
  operationId: 'product',
  meaning: 'The numbers coming in: features of an example, or the outputs of the layer before.',
};
const b: SymbolDefinition = {
  id: 'b',
  label: 'Bias',
  latex: '\\mathbf{b}',
  role: 'param',
  shape: '[neurons]',
  operationId: 'bias',
  meaning: 'Added after the weighted sum. It moves the point at which a neuron switches on.',
};
const z: SymbolDefinition = {
  id: 'z',
  label: 'Pre-activation',
  latex: '\\mathbf{z}',
  role: 'hidden',
  shape: '[neurons]',
  operationId: 'sum',
  meaning: 'The weighted sum plus the bias, before the activation function.',
};
const a: SymbolDefinition = {
  id: 'a',
  label: 'Activation',
  latex: '\\mathbf{a}',
  role: 'output',
  shape: '[neurons]',
  operationId: 'activate',
  meaning: 'What the layer passes on.',
};
const phi: SymbolDefinition = {
  id: 'phi',
  label: 'Activation function',
  latex: '\\phi',
  operationId: 'activate',
  meaning: 'A fixed nonlinear function applied to each entry of $\\mathbf{z}$ separately.',
};

export const denseLayerEquations: EquationDefinition[] = [
  {
    id: 'dense-layer',
    title: 'A dense layer',
    latex:
      '\\sym{z}{\\mathbf{z}} = \\sym{w}{W}\\,\\sym{x}{\\mathbf{x}} + \\sym{b}{\\mathbf{b}}, \\qquad \\sym{a}{\\mathbf{a}} = \\sym{phi}{\\phi}(\\mathbf{z})',
    explanation:
      'Each neuron takes a weighted sum of all the inputs, adds its bias and applies the activation.',
    symbols: [z, w, x, b, a, phi],
    steps: [
      {
        latex: 'z_j = \\sum_i W_{ji}\\,x_i + b_j',
        note: 'One neuron is one row of $W$ dotted with the input.',
      },
      {
        latex: 'Z = X W^{\\top} + \\mathbf{b}',
        note: 'For a batch with one example per row of $X$, the same calculation for every row at once.',
      },
    ],
  },
];

export const activationEquations: EquationDefinition[] = [
  {
    id: 'activation',
    title: 'Value and slope',
    latex:
      "\\sym{a}{a} = \\sym{phi}{\\phi}(\\sym{z}{z}), \\qquad \\sym{d}{\\frac{da}{dz}} = \\phi'(z)",
    explanation:
      'The value is what flows forward. The slope is what the gradient gets multiplied by on the way back.',
    symbols: [
      { ...a, latex: 'a', shape: 'scalar', operationId: 'evaluate' },
      { ...phi, operationId: 'evaluate' },
      {
        id: 'z',
        label: 'Input z',
        latex: 'z',
        role: 'input',
        shape: 'scalar',
        operationId: 'evaluate',
        meaning: 'The weighted sum arriving at the neuron.',
      },
      {
        id: 'd',
        label: 'Slope',
        latex: "\\phi'(z)",
        role: 'grad',
        shape: 'scalar',
        operationId: 'slope',
        meaning: 'How much the output changes per unit change of $z$, at this $z$.',
      },
    ],
    steps: [
      {
        latex: '\\sigma(z) = \\frac{1}{1+e^{-z}}, \\quad \\sigma^{\\prime} = \\sigma(1-\\sigma)',
        note: 'Sigmoid squashes into 0 to 1.',
      },
      {
        latex: '\\tanh z, \\quad \\tanh^{\\prime} = 1-\\tanh^2 z',
        note: 'Tanh squashes into −1 to 1.',
      },
      {
        latex: '\\mathrm{ReLU}(z) = \\max(0, z)',
        note: 'The slope is 1 above 0 and 0 below. At exactly 0 there is no derivative; this site uses 0.',
      },
      {
        latex: '\\mathrm{SiLU}(z) = z\\,\\sigma(z), \\quad \\mathrm{GELU}(z) = z\\,\\Phi(z)',
        note: '$\\Phi$ is the standard normal cumulative distribution. Both are smooth versions of ReLU.',
      },
    ],
  },
];

export const forwardPassEquations: EquationDefinition[] = [
  {
    id: 'forward-pass',
    title: 'Forward propagation',
    latex:
      '\\sym{z}{\\mathbf{z}^{(l)}} = \\sym{w}{W^{(l)}}\\,\\sym{prev}{\\mathbf{a}^{(l-1)}} + \\sym{b}{\\mathbf{b}^{(l)}}, \\qquad \\sym{a}{\\mathbf{a}^{(l)}} = \\sym{phi}{\\phi}(\\mathbf{z}^{(l)})',
    explanation:
      'Start with the input as the activation of layer 0, then apply one layer after another.',
    symbols: [
      { ...z, latex: '\\mathbf{z}^{(l)}', operationId: 'affine' },
      { ...w, latex: 'W^{(l)}', operationId: 'affine', shape: '[size of l, size of l−1]' },
      {
        id: 'prev',
        label: 'Previous activation',
        latex: '\\mathbf{a}^{(l-1)}',
        role: 'input',
        operationId: 'affine',
        meaning:
          'The output of the layer before. For the first layer it is the input $\\mathbf{x}$.',
      },
      { ...b, latex: '\\mathbf{b}^{(l)}', operationId: 'affine' },
      { ...a, latex: '\\mathbf{a}^{(l)}', role: 'hidden' },
      phi,
    ],
  },
];

export const backpropEquations: EquationDefinition[] = [
  {
    id: 'backprop-neuron',
    title: 'One neuron, backwards',
    latex:
      "\\begin{aligned}\\sym{dw}{\\frac{\\partial L}{\\partial w}} &= \\sym{dLa}{(a - y)} \\cdot \\sym{local}{\\phi'(z)} \\cdot \\sym{x}{x} \\\\[0.9em] \\sym{db}{\\frac{\\partial L}{\\partial b}} &= (a-y)\\cdot\\phi'(z) \\cdot 1\\end{aligned}",
    explanation:
      'Start at the loss and multiply local slopes on the way back to each parameter. The two share their first factors, which backpropagation computes once.',
    symbols: [
      {
        id: 'dw',
        label: 'Gradient for w',
        latex: '\\partial L/\\partial w',
        role: 'grad',
        operationId: 'backward',
        meaning: 'How much the loss changes per unit change of the weight.',
      },
      {
        id: 'dLa',
        label: 'Error signal',
        latex: 'a - y',
        role: 'grad',
        operationId: 'backward',
        meaning: 'The slope of $\\tfrac12(a-y)^2$ with respect to $a$.',
      },
      {
        id: 'local',
        label: 'Activation slope',
        latex: "\\phi'(z)",
        role: 'grad',
        operationId: 'backward',
        meaning: 'The local derivative of the activation at the current $z$.',
      },
      {
        id: 'x',
        label: 'Input',
        latex: 'x',
        role: 'input',
        operationId: 'backward',
        meaning: 'Because $z = wx + b$, the local derivative of $z$ with respect to $w$ is $x$.',
      },
      {
        id: 'db',
        label: 'Gradient for b',
        latex: '\\partial L/\\partial b',
        role: 'grad',
        operationId: 'backward',
        meaning: 'The same product, with local derivative 1 at the end.',
      },
    ],
  },
  {
    id: 'accumulation',
    title: 'A value used twice',
    latex:
      '\\sym{total}{\\frac{\\partial L}{\\partial v}} = \\sum_{\\sym{use}{u}} \\sym{up}{\\frac{\\partial L}{\\partial u}}\\,\\sym{loc}{\\frac{\\partial u}{\\partial v}}',
    explanation:
      'A value that feeds several operations receives one contribution from each, and they add.',
    symbols: [
      {
        id: 'total',
        label: 'Gradient of v',
        latex: '\\partial L/\\partial v',
        role: 'grad',
        operationId: 'backward',
        meaning: 'The sum over every place $v$ is used.',
      },
      {
        id: 'use',
        label: 'Uses of v',
        latex: 'u',
        meaning: 'Every operation that takes $v$ as an input.',
      },
      {
        id: 'up',
        label: 'Upstream gradient',
        latex: '\\partial L/\\partial u',
        role: 'grad',
        operationId: 'backward',
        meaning:
          'Already computed by the time $v$ is reached, because backpropagation goes in reverse order.',
      },
      {
        id: 'loc',
        label: 'Local derivative',
        latex: '\\partial u/\\partial v',
        role: 'grad',
        operationId: 'backward',
        meaning: 'Depends only on the operation $u$ and its inputs.',
      },
    ],
  },
  {
    id: 'gradient-step',
    title: 'One gradient step',
    latex:
      '\\sym{new}{w_{\\text{new}}} = \\sym{old}{w} - \\sym{eta}{\\eta}\\,\\sym{g}{\\frac{\\partial L}{\\partial w}}',
    explanation: 'Move each parameter a small distance against its gradient.',
    symbols: [
      {
        id: 'new',
        label: 'New weight',
        latex: 'w_{\\text{new}}',
        role: 'param',
        operationId: 'update',
        meaning: 'The weight after the step.',
      },
      {
        id: 'old',
        label: 'Old weight',
        latex: 'w',
        role: 'param',
        operationId: 'update',
        meaning: 'The weight used in the forward pass.',
      },
      {
        id: 'eta',
        label: 'Learning rate',
        latex: '\\eta',
        operationId: 'update',
        meaning: 'How far to move. Too large a value can raise the loss.',
      },
      {
        id: 'g',
        label: 'Gradient',
        latex: '\\partial L/\\partial w',
        role: 'grad',
        operationId: 'update',
        meaning: 'Computed by the backward pass.',
      },
    ],
  },
];

export const trainingEquations: EquationDefinition[] = [
  {
    id: 'training-loss',
    title: 'The loss being lowered',
    latex:
      '\\begin{gathered}\\sym{loss}{L} = \\frac1N\\sum_{n=1}^{N} \\ell_n, \\qquad \\sym{p}{p_n} = \\sigma(\\sym{z}{z_n}) \\\\ \\ell_n = -\\sym{y}{y_n}\\ln p_n - (1-y_n)\\ln(1-p_n)\\end{gathered}',
    explanation:
      'Binary cross entropy, averaged over the points. The network gives a logit $z$ for each point and the sigmoid turns it into a probability of class 1.',
    symbols: [
      {
        id: 'loss',
        label: 'Loss',
        latex: 'L',
        role: 'loss',
        operationId: 'loss',
        meaning: 'One number that is small when the probabilities agree with the labels.',
      },
      {
        id: 'y',
        label: 'Label',
        latex: 'y_n',
        role: 'input',
        operationId: 'loss',
        meaning: 'The true class of point $n$: 0 or 1.',
      },
      {
        id: 'p',
        label: 'Predicted probability',
        latex: 'p_n',
        role: 'output',
        operationId: 'forward',
        meaning: 'The network’s probability that point $n$ belongs to class 1.',
      },
      {
        id: 'z',
        label: 'Logit',
        latex: 'z_n',
        role: 'hidden',
        operationId: 'forward',
        meaning: 'The single number coming out of the last layer, before the sigmoid.',
      },
    ],
  },
  {
    id: 'training-update',
    title: 'One update, from one mini-batch',
    latex:
      '\\sym{w}{w} \\leftarrow w - \\sym{eta}{\\eta}\\Big(\\sym{g}{\\frac{\\partial L_B}{\\partial w}} + \\sym{lambda}{\\lambda}\\,w\\Big)',
    explanation:
      'Plain gradient descent with an L2 penalty. Momentum, RMSProp and Adam replace the bracket with a running average or a rescaled version of it, and AdamW applies the decay term separately.',
    symbols: [
      {
        id: 'w',
        label: 'Weight',
        latex: 'w',
        role: 'param',
        operationId: 'update',
        meaning: 'Any one weight of the network. Biases are updated the same way, without decay.',
      },
      {
        id: 'eta',
        label: 'Learning rate',
        latex: '\\eta',
        operationId: 'update',
        meaning: 'How far each update moves.',
      },
      {
        id: 'g',
        label: 'Mini-batch gradient',
        latex: '\\partial L_B/\\partial w',
        role: 'grad',
        operationId: 'backward',
        meaning: 'The gradient of the average loss over the points $B$ in this batch.',
      },
      {
        id: 'lambda',
        label: 'Weight decay',
        latex: '\\lambda',
        operationId: 'update',
        meaning: 'Pulls weights towards zero. At 0 it does nothing.',
      },
    ],
  },
];
