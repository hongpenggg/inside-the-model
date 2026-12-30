import type { EquationDefinition } from '../types';

export const derivativeEquations: EquationDefinition[] = [
  {
    id: 'derivative-limit',
    title: 'Derivative',
    latex:
      "\\sym{slope}{f'(x)} = \\lim_{\\sym{h}{h}\\to 0} \\frac{\\sym{fxh}{f(x+h)} - \\sym{fx}{f(x)}}{\\sym{h}{h}}",
    explanation:
      'The slope of the line through two points on the curve, as the two points move together.',
    symbols: [
      {
        id: 'slope',
        label: 'Derivative at x',
        latex: "f'(x)",
        role: 'grad',
        shape: 'scalar',
        operationId: 'derivative',
        meaning: 'The slope of the tangent line: how fast $f$ changes per unit of $x$.',
      },
      {
        id: 'h',
        label: 'Step h',
        latex: 'h',
        shape: 'scalar',
        operationId: 'difference',
        meaning: 'The horizontal distance between the two points.',
      },
      {
        id: 'fxh',
        label: 'Value one step ahead',
        latex: 'f(x+h)',
        role: 'output',
        shape: 'scalar',
        operationId: 'difference',
        meaning: 'The height of the curve at the second point.',
      },
      {
        id: 'fx',
        label: 'Value at x',
        latex: 'f(x)',
        role: 'output',
        shape: 'scalar',
        operationId: 'function',
        meaning: 'The height of the curve at the point you are dragging.',
      },
    ],
  },
  {
    id: 'central-difference',
    title: 'Central difference',
    latex:
      "\\sym{central}{D_h f(x)} = \\frac{f(x+\\sym{h}{h}) - f(x-\\sym{h}{h})}{2\\sym{h}{h}} \\approx \\sym{slope}{f'(x)}",
    explanation:
      'Stepping both ways cancels the largest part of the error, so halving h cuts the error to about a quarter. Gradient checks use this form.',
    symbols: [
      {
        id: 'central',
        label: 'Central difference estimate',
        latex: 'D_h f(x)',
        shape: 'scalar',
        operationId: 'difference',
        meaning: 'A numerical estimate that needs only values of $f$, not its formula.',
      },
      {
        id: 'h',
        label: 'Step h',
        latex: 'h',
        shape: 'scalar',
        operationId: 'difference',
        meaning: 'The distance stepped to each side.',
      },
      {
        id: 'slope',
        label: 'Derivative at x',
        latex: "f'(x)",
        role: 'grad',
        shape: 'scalar',
        operationId: 'derivative',
        meaning: 'The exact value the estimate approaches.',
      },
    ],
  },
];

export const gradientEquations: EquationDefinition[] = [
  {
    id: 'gradient',
    title: 'Gradient',
    latex:
      '\\sym{grad}{\\nabla f} = \\begin{bmatrix} \\sym{dx}{\\dfrac{\\partial f}{\\partial x}} \\\\[2ex] \\sym{dy}{\\dfrac{\\partial f}{\\partial y}} \\end{bmatrix}',
    explanation: 'One partial derivative for each input, collected into a vector.',
    symbols: [
      {
        id: 'grad',
        label: 'Gradient of f',
        latex: '\\nabla f',
        role: 'grad',
        shape: '[2]',
        operationId: 'gradient',
        meaning: 'Points in the direction in which $f$ increases fastest.',
      },
      {
        id: 'dx',
        label: 'Partial derivative in x',
        latex: '\\partial f/\\partial x',
        role: 'grad',
        shape: 'scalar',
        operationId: 'partial',
        meaning: 'The slope when only $x$ changes and $y$ is held fixed.',
      },
      {
        id: 'dy',
        label: 'Partial derivative in y',
        latex: '\\partial f/\\partial y',
        role: 'grad',
        shape: 'scalar',
        operationId: 'partial',
        meaning: 'The slope when only $y$ changes and $x$ is held fixed.',
      },
    ],
  },
  {
    id: 'directional-derivative',
    title: 'Slope in any direction',
    latex:
      '\\sym{slope}{D_{\\mathbf{u}} f} = \\sym{grad}{\\nabla f} \\cdot \\sym{u}{\\mathbf{u}} = \\|\\sym{grad}{\\nabla f}\\| \\cos \\sym{phi}{\\varphi}',
    explanation:
      'The dot product is largest when the direction lines up with the gradient, and most negative when it points the opposite way.',
    symbols: [
      {
        id: 'slope',
        label: 'Directional derivative',
        latex: 'D_{\\mathbf{u}} f',
        shape: 'scalar',
        operationId: 'direction',
        meaning: 'How fast $f$ changes per unit of distance moved along $\\mathbf{u}$.',
      },
      {
        id: 'grad',
        label: 'Gradient of f',
        latex: '\\nabla f',
        role: 'grad',
        shape: '[2]',
        operationId: 'gradient',
        meaning: 'The vector of partial derivatives.',
      },
      {
        id: 'u',
        label: 'Direction',
        latex: '\\mathbf{u}',
        shape: '[2], length 1',
        operationId: 'direction',
        meaning: 'The direction you choose to move in.',
      },
      {
        id: 'phi',
        label: 'Angle from the gradient',
        latex: '\\varphi',
        shape: 'angle',
        operationId: 'direction',
        meaning: 'The angle between your direction and the gradient.',
      },
    ],
  },
  {
    id: 'descent-step',
    title: 'One step downhill',
    latex:
      "\\sym{next}{\\mathbf{p}'} = \\sym{point}{\\mathbf{p}} - \\sym{eta}{\\eta}\\, \\sym{grad}{\\nabla f(\\mathbf{p})}",
    explanation:
      'Move against the gradient. For a small step, f changes by about minus the step size times the squared length of the gradient.',
    symbols: [
      {
        id: 'next',
        label: 'New point',
        latex: "\\mathbf{p}'",
        role: 'input',
        shape: '[2]',
        operationId: 'step',
        meaning: 'Where the step lands.',
      },
      {
        id: 'point',
        label: 'Current point',
        latex: '\\mathbf{p}',
        role: 'input',
        shape: '[2]',
        operationId: 'evaluate',
        meaning: 'The point $(x, y)$ you are at.',
      },
      {
        id: 'eta',
        label: 'Step size',
        latex: '\\eta',
        shape: 'scalar',
        operationId: 'step',
        meaning: 'How far to go for each unit of gradient. In training it is the learning rate.',
      },
      {
        id: 'grad',
        label: 'Gradient at p',
        latex: '\\nabla f(\\mathbf{p})',
        role: 'grad',
        shape: '[2]',
        operationId: 'gradient',
        meaning: 'The direction of steepest increase at the current point.',
      },
    ],
  },
];

export const chainRuleEquations: EquationDefinition[] = [
  {
    id: 'composition',
    title: 'Forward: a composition',
    latex: '\\sym{u}{u} = \\sym{g}{g}(\\sym{x}{x}), \\qquad \\sym{y}{y} = \\sym{f}{f}(\\sym{u}{u})',
    explanation: 'The output of the inner function is the input of the outer one.',
    symbols: [
      {
        id: 'x',
        label: 'Input x',
        latex: 'x',
        role: 'input',
        shape: 'scalar',
        meaning: 'The number fed in.',
      },
      {
        id: 'g',
        label: 'Inner function',
        latex: 'g',
        operationId: 'inner',
        meaning: 'Applied first.',
      },
      {
        id: 'u',
        label: 'Intermediate value u',
        latex: 'u',
        role: 'hidden',
        shape: 'scalar',
        operationId: 'inner',
        meaning: 'The value between the two functions. The backward pass needs it again.',
      },
      {
        id: 'f',
        label: 'Outer function',
        latex: 'f',
        operationId: 'outer',
        meaning: 'Applied to the result of $g$.',
      },
      {
        id: 'y',
        label: 'Output y',
        latex: 'y',
        role: 'output',
        shape: 'scalar',
        operationId: 'outer',
        meaning: 'The final value.',
      },
    ],
  },
  {
    id: 'chain-rule',
    title: 'Backward: the chain rule',
    latex:
      '\\sym{dydx}{\\frac{dy}{dx}} = \\sym{dydu}{\\frac{dy}{du}} \\cdot \\sym{dudx}{\\frac{du}{dx}}',
    explanation: 'Multiply the local slopes along the path from the output back to the input.',
    symbols: [
      {
        id: 'dydx',
        label: 'Derivative of y with respect to x',
        latex: 'dy/dx',
        role: 'grad',
        shape: 'scalar',
        operationId: 'backward',
        meaning: 'How fast the output changes when the input changes.',
      },
      {
        id: 'dydu',
        label: 'Outer local derivative',
        latex: "dy/du = f'(u)",
        role: 'grad',
        shape: 'scalar',
        operationId: 'backward',
        meaning: 'The slope of $f$, measured at the value $u$ from the forward pass.',
      },
      {
        id: 'dudx',
        label: 'Inner local derivative',
        latex: "du/dx = g'(x)",
        role: 'grad',
        shape: 'scalar',
        operationId: 'backward',
        meaning: 'The slope of $g$ at $x$.',
      },
    ],
  },
];
