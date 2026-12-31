import type { EquationDefinition, SymbolDefinition } from '../types';

const theta = (op: string): SymbolDefinition => ({
  id: 'theta',
  label: 'Parameters',
  latex: '\\theta_t',
  role: 'param',
  operationId: op,
  meaning: 'The numbers being learned, after $t$ updates.',
});
const eta: SymbolDefinition = {
  id: 'eta',
  label: 'Learning rate',
  latex: '\\eta',
  role: 'param',
  operationId: 'update',
  meaning: 'How large a step to take. It is chosen by you, not learned.',
};
const grad: SymbolDefinition = {
  id: 'g',
  label: 'Gradient',
  latex: 'g_t',
  role: 'grad',
  operationId: 'gradient',
  meaning: 'The gradient of the loss at the parameters before this step.',
};
const eps: SymbolDefinition = {
  id: 'eps',
  label: 'Epsilon',
  latex: '\\epsilon',
  meaning: 'A tiny constant, often $10^{-8}$, that prevents division by zero.',
};

export const gradientDescentEquations: EquationDefinition[] = [
  {
    id: 'gradient-descent',
    title: 'Gradient descent',
    latex:
      '\\sym{theta}{\\theta_{t}} = \\theta_{t-1} - \\sym{eta}{\\eta}\\,\\sym{g}{g_t}, \\quad g_t = \\nabla \\sym{loss}{L}(\\theta_{t-1})',
    explanation: 'Measure the slope where you are, then move a little way against it.',
    symbols: [
      theta('update'),
      eta,
      grad,
      {
        id: 'loss',
        label: 'Loss',
        latex: 'L',
        role: 'loss',
        operationId: 'loss',
        meaning: 'The number training tries to make small.',
      },
    ],
  },
];

export const momentumEquations: EquationDefinition[] = [
  {
    id: 'momentum',
    title: 'Momentum',
    latex:
      '\\begin{gathered} \\sym{vel}{u_t} = \\sym{beta}{\\beta}\\, u_{t-1} + \\sym{g}{g_t} \\\\ \\sym{theta}{\\theta_t} = \\theta_{t-1} - \\sym{eta}{\\eta}\\, u_t \\end{gathered}',
    explanation:
      'The step follows a running total of past gradients. PyTorch uses this form; some texts multiply the gradient by 1 minus beta, which changes what a given learning rate means.',
    symbols: [
      {
        id: 'vel',
        label: 'Velocity',
        latex: 'u_t',
        role: 'hidden',
        operationId: 'velocity',
        meaning: 'The accumulated gradient, starting from zero.',
      },
      {
        id: 'beta',
        label: 'Momentum coefficient',
        latex: '\\beta',
        operationId: 'velocity',
        meaning: 'How much of the old velocity survives each step, often 0.9.',
      },
      grad,
      theta('update'),
      eta,
    ],
  },
];

export const rmspropEquations: EquationDefinition[] = [
  {
    id: 'rmsprop',
    title: 'RMSProp',
    latex:
      '\\begin{gathered} \\sym{v}{s_t} = \\sym{rho}{\\rho}\\, s_{t-1} + (1-\\rho)\\, \\sym{g}{g_t}^2 \\\\ \\sym{theta}{\\theta_t} = \\theta_{t-1} - \\sym{eta}{\\eta}\\,\\frac{g_t}{\\sqrt{s_t} + \\sym{eps}{\\epsilon}} \\end{gathered}',
    explanation:
      'Each parameter is divided by the typical size of its own gradient, element by element.',
    symbols: [
      {
        id: 'v',
        label: 'Mean squared gradient',
        latex: 's_t',
        role: 'hidden',
        operationId: 'second',
        meaning: 'A running average of each squared gradient component.',
      },
      {
        id: 'rho',
        label: 'Decay rate',
        latex: '\\rho',
        operationId: 'second',
        meaning: 'How long the average remembers. PyTorch calls it `alpha`.',
      },
      grad,
      theta('update'),
      eta,
      eps,
    ],
  },
];

export const adamEquations: EquationDefinition[] = [
  {
    id: 'adam-moments',
    title: 'Adam: two running averages',
    latex:
      '\\begin{gathered} \\sym{m}{m_t} = \\sym{b1}{\\beta_1} m_{t-1} + (1-\\beta_1)\\,\\sym{g}{g_t} \\\\ \\sym{v}{v_t} = \\sym{b2}{\\beta_2} v_{t-1} + (1-\\beta_2)\\, g_t^2 \\end{gathered}',
    explanation:
      'One average of the gradient and one of its square. Both start at zero, and squaring is element by element.',
    symbols: [
      {
        id: 'm',
        label: 'First moment',
        latex: 'm_t',
        role: 'hidden',
        operationId: 'moment',
        meaning: 'A running mean of the gradient: the direction.',
      },
      {
        id: 'v',
        label: 'Second moment',
        latex: 'v_t',
        role: 'hidden',
        operationId: 'second',
        meaning: 'A running mean of the squared gradient: the typical size.',
      },
      {
        id: 'b1',
        label: 'Beta 1',
        latex: '\\beta_1',
        operationId: 'moment',
        meaning: 'Decay of the first moment, 0.9 by default.',
      },
      {
        id: 'b2',
        label: 'Beta 2',
        latex: '\\beta_2',
        operationId: 'second',
        meaning: 'Decay of the second moment, 0.999 by default.',
      },
      grad,
    ],
  },
  {
    id: 'adam-step',
    title: 'Adam: bias correction and step',
    latex:
      '\\begin{gathered} \\sym{mhat}{\\hat m_t} = \\frac{m_t}{1-\\beta_1^t}, \\quad \\sym{vhat}{\\hat v_t} = \\frac{v_t}{1-\\beta_2^t} \\\\ \\sym{theta}{\\theta_t} = \\theta_{t-1} - \\sym{eta}{\\eta}\\,\\frac{\\hat m_t}{\\sqrt{\\hat v_t} + \\sym{eps}{\\epsilon}} \\end{gathered}',
    explanation:
      'Averages that started at zero are too small at first. Dividing by one minus beta to the power t undoes that.',
    symbols: [
      {
        id: 'mhat',
        label: 'Corrected first moment',
        latex: '\\hat m_t',
        role: 'hidden',
        operationId: 'correct',
        meaning: 'The first moment with the pull towards zero removed.',
      },
      {
        id: 'vhat',
        label: 'Corrected second moment',
        latex: '\\hat v_t',
        role: 'hidden',
        operationId: 'correct',
        meaning: 'The second moment with the pull towards zero removed.',
      },
      theta('update'),
      eta,
      eps,
    ],
    steps: [
      {
        latex: 'v_t = (1-\\beta_2)\\sum_{i=1}^{t} \\beta_2^{\\,t-i} g_i^2',
        note: 'Unroll the recursion from $v_0 = 0$.',
      },
      {
        latex: '\\mathbb{E}[v_t] = \\mathbb{E}[g^2]\\,(1-\\beta_2^{\\,t})',
        note: 'If the squared gradients have the same average at every step, the weights add up to $1-\\beta_2^t$.',
      },
      {
        latex: '\\mathbb{E}[\\hat v_t] = \\mathbb{E}[g^2]',
        note: 'So dividing by $1-\\beta_2^t$ gives an estimate of the right size. The same holds for $m_t$.',
      },
    ],
  },
];

export const adamwEquations: EquationDefinition[] = [
  {
    id: 'adamw',
    title: 'AdamW: decoupled weight decay',
    latex:
      '\\begin{aligned} \\sym{theta}{\\theta_t} = \\theta_{t-1} - \\sym{eta}{\\eta}\\,\\sym{wd}{\\lambda}\\,\\theta_{t-1} \\\\ &\\quad - \\eta\\,\\frac{\\hat m_t}{\\sqrt{\\hat v_t} + \\epsilon} \\end{aligned}',
    explanation:
      'The weights shrink directly, outside the adaptive fraction. The two moments are built from the loss gradient alone. This is the form PyTorch uses.',
    symbols: [
      theta('update'),
      eta,
      {
        id: 'wd',
        label: 'Weight decay',
        latex: '\\lambda',
        role: 'param',
        operationId: 'decay',
        meaning: 'The strength of the pull towards zero.',
      },
    ],
  },
];

export const miniBatchEquations: EquationDefinition[] = [
  {
    id: 'mini-batch',
    title: 'Mini-batch gradient',
    latex:
      '\\sym{gb}{\\hat g} = \\frac{1}{\\sym{B}{|B|}} \\sum_{i \\in B} \\sym{gi}{\\nabla \\ell_i(\\theta)}',
    explanation:
      'Average the gradient over a sample of the examples. With all $n$ examples it is the exact gradient of the mean loss.',
    symbols: [
      {
        id: 'gb',
        label: 'Batch gradient',
        latex: '\\hat g',
        role: 'grad',
        operationId: 'gradient',
        meaning: 'An estimate of the full gradient.',
      },
      {
        id: 'B',
        label: 'Batch size',
        latex: '|B|',
        operationId: 'sample',
        meaning: 'How many examples are used for one update.',
      },
      {
        id: 'gi',
        label: 'Gradient of one example',
        latex: '\\nabla \\ell_i',
        role: 'grad',
        operationId: 'gradient',
        meaning: 'For this model, $\\ell_i = (w x_i + b - y_i)^2$.',
      },
    ],
  },
];

export const scheduleEquations: EquationDefinition[] = [
  {
    id: 'warmup-cosine',
    title: 'Linear warm-up, then cosine decay',
    latex:
      '\\sym{lr}{\\eta_t} = \\begin{cases} \\eta\\,\\dfrac{t+1}{\\sym{W}{W}} & t < W \\\\[0.9em] \\dfrac{\\eta}{2}\\left(1 + \\cos\\dfrac{\\pi (t - W)}{\\sym{T}{T} - W}\\right) & t \\ge W \\end{cases}',
    explanation: 'Here t counts updates from 0 and the rate decays to zero.',
    symbols: [
      {
        id: 'lr',
        label: 'Rate at step t',
        latex: '\\eta_t',
        role: 'param',
        operationId: 'schedule',
        meaning: 'The learning rate used for this update.',
      },
      {
        id: 'W',
        label: 'Warm-up steps',
        latex: 'W',
        operationId: 'schedule',
        meaning: 'Updates spent raising the rate from near zero.',
      },
      {
        id: 'T',
        label: 'Total steps',
        latex: 'T',
        operationId: 'schedule',
        meaning: 'The planned length of the run.',
      },
    ],
  },
  {
    id: 'clip-by-norm',
    title: 'Clipping by norm',
    latex:
      '\\sym{used}{\\tilde g} = \\sym{g}{g}\\,\\min\\!\\left(1, \\frac{\\sym{c}{c}}{\\|g\\|}\\right)',
    explanation:
      'A gradient longer than the threshold c is shortened to length c. Its direction is kept.',
    symbols: [
      {
        id: 'used',
        label: 'Clipped gradient',
        latex: '\\tilde g',
        role: 'grad',
        operationId: 'clip',
        meaning: 'What the optimizer receives.',
      },
      grad,
      {
        id: 'c',
        label: 'Threshold',
        latex: 'c',
        operationId: 'clip',
        meaning: 'The largest gradient length allowed.',
      },
    ],
  },
];

export const gradientFlowEquations: EquationDefinition[] = [
  {
    id: 'gradient-chain',
    title: 'One backward step through a layer',
    latex:
      "\\sym{below}{\\frac{\\partial L}{\\partial h_{l-1}}} = \\sym{W}{W_l^\\top} \\left( \\sym{slope}{\\phi'(z_l)} \\odot \\sym{above}{\\frac{\\partial L}{\\partial h_l}} \\right)",
    explanation:
      'Each layer computes a weighted sum and then an activation, so every layer multiplies the gradient once more. The product over many layers can shrink towards zero or grow without limit.',
    symbols: [
      {
        id: 'below',
        label: 'Gradient at the layer input',
        latex: '\\partial L / \\partial h_{l-1}',
        role: 'grad',
        operationId: 'backward',
        meaning: 'What the layer below receives.',
      },
      {
        id: 'W',
        label: 'Weights of layer l',
        latex: 'W_l',
        role: 'param',
        operationId: 'weights',
        meaning: 'Their size is set by the weight scale.',
      },
      {
        id: 'slope',
        label: 'Activation slope',
        latex: "\\phi'(z_l)",
        role: 'hidden',
        operationId: 'slope',
        meaning: 'At most 0.25 for a sigmoid and 1 for tanh or ReLU.',
      },
      {
        id: 'above',
        label: 'Gradient from above',
        latex: '\\partial L / \\partial h_l',
        role: 'grad',
        operationId: 'backward',
        meaning: 'It has length 1 at the output in this lab.',
      },
    ],
  },
];
