import type { EquationDefinition } from '../types';

export const activationEquations: EquationDefinition[] = [
  {
    id: 'unit-activation',
    title: 'What a hidden unit computes',
    latex:
      '\\sym{h}{h_j(\\mathbf{x})} = \\sym{phi}{\\phi}\\!\\left(\\sym{w}{\\mathbf{w}_j}\\cdot\\sym{x}{\\mathbf{x}} + \\sym{b}{b_j}\\right)',
    explanation:
      'Recording this number for many inputs is all that activation inspection does at its simplest.',
    symbols: [
      {
        id: 'h',
        label: 'Activation of unit j',
        latex: 'h_j(\\mathbf{x})',
        role: 'hidden',
        shape: 'scalar',
        operationId: 'forward',
        meaning: 'The value of unit $j$ when the network is given $\\mathbf{x}$.',
      },
      {
        id: 'phi',
        label: 'Activation function',
        latex: '\\phi',
        operationId: 'forward',
        meaning: 'tanh or ReLU here.',
      },
      {
        id: 'w',
        label: 'Incoming weights',
        latex: '\\mathbf{w}_j',
        role: 'param',
        shape: '[inputs]',
        meaning: 'Fixed after training.',
      },
      {
        id: 'x',
        label: 'Input',
        latex: '\\mathbf{x}',
        role: 'input',
        shape: '[inputs]',
        meaning: 'One example.',
      },
      {
        id: 'b',
        label: 'Bias',
        latex: 'b_j',
        role: 'param',
        shape: 'scalar',
        meaning: 'The unit’s offset.',
      },
    ],
  },
  {
    id: 'pearson',
    title: 'Correlation between two units',
    latex:
      '\\sym{r}{r_{jk}} = \\frac{\\sum_n \\sym{hj}{\\tilde h_j^{(n)}}\\, \\sym{hk}{\\tilde h_k^{(n)}}}{\\sqrt{\\sum_n (\\tilde h_j^{(n)})^2 \\, \\sum_n (\\tilde h_k^{(n)})^2}}',
    explanation:
      'The Pearson correlation over the examples, where a tilde means the unit’s mean has been subtracted. If either unit is constant the denominator is 0 and r is undefined.',
    symbols: [
      {
        id: 'r',
        label: 'Correlation',
        latex: 'r_{jk}',
        shape: 'scalar from -1 to 1',
        operationId: 'correlation',
        meaning: 'How closely the two values follow one straight line across these examples.',
      },
      {
        id: 'hj',
        label: 'Unit j on example n, mean removed',
        latex: '\\tilde h_j^{(n)}',
        role: 'hidden',
        operationId: 'correlation',
        meaning: 'Its value on one example, minus its mean over all of them.',
      },
      {
        id: 'hk',
        label: 'Unit k on example n, mean removed',
        latex: '\\tilde h_k^{(n)}',
        role: 'hidden',
        operationId: 'correlation',
        meaning: 'The second unit, on the same examples.',
      },
    ],
  },
];

export const featureVisualizationEquations: EquationDefinition[] = [
  {
    id: 'activation-maximisation',
    title: 'Gradient ascent on the input, with a norm limit',
    latex:
      '\\sym{next}{\\mathbf{x}_{t+1}} = \\sym{proj}{\\Pi_R}\\!\\left(\\sym{xt}{\\mathbf{x}_t} + \\sym{s}{s}\\,\\frac{\\sym{g}{\\nabla_{\\mathbf{x}} h_j(\\mathbf{x}_t)}}{\\|\\nabla_{\\mathbf{x}} h_j(\\mathbf{x}_t)\\|}\\right)',
    explanation:
      'The weights stay fixed; the input is what changes. A step that would lower the unit is retried at half the length.',
    symbols: [
      {
        id: 'next',
        label: 'Next input',
        latex: '\\mathbf{x}_{t+1}',
        role: 'input',
        operationId: 'step',
        meaning: 'The input after this step.',
      },
      {
        id: 'proj',
        label: 'Projection onto the limit',
        latex: '\\Pi_R',
        operationId: 'project',
        meaning: 'If $\\|\\mathbf{x}\\| > R$, rescale it to length $R$; otherwise leave it.',
      },
      {
        id: 'xt',
        label: 'Current input',
        latex: '\\mathbf{x}_t',
        role: 'input',
        operationId: 'step',
        meaning: 'Where this step starts.',
      },
      {
        id: 's',
        label: 'Step length',
        latex: 's',
        role: 'param',
        operationId: 'step',
        meaning: 'How far one step moves before projection.',
      },
      {
        id: 'g',
        label: 'Gradient of the unit with respect to the input',
        latex: '\\nabla_{\\mathbf{x}} h_j',
        role: 'grad',
        operationId: 'gradient',
        meaning: 'The direction in input space that raises the unit fastest.',
      },
    ],
  },
];

export const ablationEquations: EquationDefinition[] = [
  {
    id: 'ablation-effect',
    title: 'The effect of removing a set of units',
    latex:
      '\\sym{delta}{\\Delta L_S} = \\sym{La}{L\\big(f \\mid h_j = c_j,\\ j \\in S\\big)} - \\sym{L}{L(f)}, \\qquad \\sym{c}{c_j} \\in \\{0,\\ \\bar h_j\\}',
    explanation:
      'Overwrite the chosen units, recompute everything after them, and compare. Nothing is retrained.',
    symbols: [
      {
        id: 'delta',
        label: 'Change in loss',
        latex: '\\Delta L_S',
        role: 'loss',
        operationId: 'compare',
        meaning: 'Positive when removing the set $S$ makes the network worse on these examples.',
      },
      {
        id: 'La',
        label: 'Loss with units overwritten',
        latex: 'L(f \\mid h = c)',
        role: 'loss',
        operationId: 'recompute',
        meaning: 'Mean binary cross entropy with the replacement values in place.',
      },
      {
        id: 'L',
        label: 'Loss of the intact network',
        latex: 'L(f)',
        role: 'loss',
        operationId: 'compare',
        meaning: 'The same loss with nothing changed.',
      },
      {
        id: 'c',
        label: 'Replacement value',
        latex: 'c_j',
        role: 'hidden',
        operationId: 'replace',
        meaning: 'Zero, or the unit’s mean over the training examples.',
      },
    ],
  },
];

export const attributionEquations: EquationDefinition[] = [
  {
    id: 'integrated-gradients',
    title: 'Integrated gradients',
    latex:
      "\\begin{gathered} \\sym{ig}{\\mathrm{IG}_i} = (\\sym{x}{x_i} - \\sym{base}{x'_i}) \\int_0^1 \\sym{g}{\\partial_i F}(\\mathbf{z}_\\alpha)\\, d\\alpha \\\\ \\mathbf{z}_\\alpha = \\mathbf{x}' + \\alpha(\\mathbf{x}-\\mathbf{x}') \\end{gathered}",
    explanation:
      'The gradient is averaged along the straight line from the baseline to the input. The lab approximates the integral with the midpoint rule.',
    symbols: [
      {
        id: 'ig',
        label: 'Attribution to input i',
        latex: '\\mathrm{IG}_i',
        role: 'output',
        operationId: 'integrate',
        meaning: 'The share of $F(\\mathbf{x}) - F(\\mathbf{x}′)$ given to input $i$.',
      },
      {
        id: 'x',
        label: 'Input i',
        latex: 'x_i',
        role: 'input',
        meaning: 'The value being explained.',
      },
      {
        id: 'base',
        label: 'Baseline i',
        latex: "x'_i",
        role: 'input',
        operationId: 'baseline',
        meaning: 'The reference value. An input equal to it receives 0.',
      },
      {
        id: 'g',
        label: 'Gradient along the path',
        latex: '\\partial_i F',
        role: 'grad',
        operationId: 'integrate',
        meaning: 'The slope of the output with respect to input $i$ at a point between the two.',
      },
    ],
    steps: [
      {
        latex:
          "F(\\mathbf{x}) - F(\\mathbf{x}') = \\int_0^1 \\frac{d}{d\\alpha} F\\big(\\mathbf{x}' + \\alpha(\\mathbf{x}-\\mathbf{x}')\\big)\\, d\\alpha",
        note: 'The fundamental theorem of calculus along the straight line.',
      },
      {
        latex: "= \\sum_i (x_i - x'_i) \\int_0^1 \\frac{\\partial F}{\\partial x_i}\\, d\\alpha",
        note: 'The chain rule. Each term of the sum is one input’s attribution, so they add up to the difference.',
      },
    ],
  },
  {
    id: 'gradient-and-occlusion',
    title: 'Gradient times input, and occlusion',
    latex:
      "\\sym{gxi}{G_i} = x_i\\,\\frac{\\partial F(\\mathbf{x})}{\\partial x_i}, \\qquad \\sym{occ}{O_i} = F(\\mathbf{x}) - F(\\mathbf{x}\\text{ with } x_i \\to x'_i)",
    explanation:
      'The first uses only the slope at the input. The second changes one input at a time and measures the output. Neither has to add up to anything.',
    symbols: [
      {
        id: 'gxi',
        label: 'Gradient times input',
        latex: 'G_i',
        role: 'grad',
        operationId: 'gradient',
        meaning: 'Near 0 wherever the output is flat at this input, whatever happened on the way.',
      },
      {
        id: 'occ',
        label: 'Occlusion',
        latex: 'O_i',
        role: 'output',
        operationId: 'occlude',
        meaning: 'How far the output falls when input $i$ alone is reset to its baseline.',
      },
    ],
  },
];

export const attentionExplanationEquations: EquationDefinition[] = [
  {
    id: 'attention-output',
    title: 'One attention output',
    latex: '\\sym{o}{\\mathbf{o}} = \\sum_j \\sym{a}{\\alpha_j}\\, \\sym{v}{\\mathbf{v}_j}',
    explanation:
      'Only the sum leaves the attention step, so it depends on each value vector as much as on each weight.',
    symbols: [
      {
        id: 'o',
        label: 'Output',
        latex: '\\mathbf{o}',
        role: 'output',
        operationId: 'sum',
        meaning: 'What later layers receive.',
      },
      {
        id: 'a',
        label: 'Attention weight on token j',
        latex: '\\alpha_j',
        operationId: 'weights',
        meaning: 'Non-negative, and the weights add up to 1.',
      },
      {
        id: 'v',
        label: 'Value vector of token j',
        latex: '\\mathbf{v}_j',
        role: 'input',
        operationId: 'values',
        meaning: 'What token $j$ offers to be mixed in.',
      },
    ],
  },
  {
    id: 'same-output',
    title: 'Different weights, same output',
    latex:
      '\\begin{gathered} \\sum_j (\\alpha_j + \\sym{t}{t}\\,\\sym{n}{n_j})\\,\\mathbf{v}_j = \\mathbf{o} \\\\ \\text{when}\\ \\sum_j n_j \\mathbf{v}_j = \\mathbf{0} \\text{ and } \\sum_j n_j = 0 \\end{gathered}',
    explanation:
      'With more tokens than value dimensions plus one, such a direction n always exists. The new weights must also stay non-negative.',
    symbols: [
      {
        id: 't',
        label: 'Amount of shift',
        latex: 't',
        role: 'param',
        operationId: 'shift',
        meaning: 'How far to move the weights along $\\mathbf{n}$.',
      },
      {
        id: 'n',
        label: 'Direction that changes nothing',
        latex: '\\mathbf{n}',
        operationId: 'shift',
        meaning: 'It adds to some weights exactly what, in value space, it takes from others.',
      },
    ],
  },
];
