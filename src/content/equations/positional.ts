import type { EquationDefinition } from '../types';

export const sinusoidalEquation: EquationDefinition = {
  id: 'sinusoidal-encoding',
  title: 'Sinusoidal positional encoding',
  latex:
    '\\sym{pe}{PE}_{(\\sym{pos}{pos},\\,2\\sym{i}{i})} = \\sin\\!\\left(\\frac{pos}{10000^{2i/\\sym{d}{d_{\\text{model}}}}}\\right),\\qquad PE_{(pos,\\,2i+1)} = \\cos\\!\\left(\\frac{pos}{10000^{2i/d_{\\text{model}}}}\\right)',
  explanation:
    'Each pair of dimensions is a sine and a cosine of the position, with its own wavelength (Vaswani et al. 2017, section 3.5). The vector is added to the token embedding.',
  symbols: [
    {
      id: 'pe',
      label: 'Positional encoding',
      latex: 'PE',
      role: 'input',
      shape: '[sequence, d_model]',
      operationId: 'encode',
      meaning: 'One row per position. It depends on the position only, never on the token.',
    },
    {
      id: 'pos',
      label: 'Position',
      latex: 'pos',
      shape: '0 to sequence − 1',
      operationId: 'encode',
      meaning: 'The index of the token in the sequence, counted from 0.',
    },
    {
      id: 'i',
      label: 'Pair index',
      latex: 'i',
      shape: '0 to d_model/2 − 1',
      meaning: 'Which sine and cosine pair. Larger $i$ gives a longer wavelength.',
    },
    {
      id: 'd',
      label: 'Model width',
      latex: 'd_{\\text{model}}',
      shape: 'scalar',
      meaning: 'The width of the token embeddings, so the two can be added.',
    },
  ],
};

export const learnedPositionEquation: EquationDefinition = {
  id: 'learned-positions',
  title: 'Learned positional embeddings',
  latex:
    '\\sym{h}{H}_{pos} = \\sym{x}{X}_{pos} + \\sym{p}{P}_{pos},\\qquad pos < \\sym{L}{L_{\\max}}',
  explanation:
    'A table with one trainable vector per position. Nothing is defined for positions past the end of the table.',
  symbols: [
    {
      id: 'h',
      label: 'Input to the first layer',
      latex: 'H',
      role: 'hidden',
      shape: '[sequence, d_model]',
      operationId: 'add',
      meaning: 'Token embedding plus position embedding, row by row.',
    },
    {
      id: 'x',
      label: 'Token embeddings',
      latex: 'X',
      role: 'input',
      shape: '[sequence, d_model]',
      operationId: 'add',
      meaning: 'What each token is.',
    },
    {
      id: 'p',
      label: 'Position table',
      latex: 'P',
      role: 'param',
      shape: '[L_max, d_model]',
      operationId: 'encode',
      meaning: 'Trained like any other weights. Row $pos$ is used for the token at that position.',
    },
    {
      id: 'L',
      label: 'Maximum length',
      latex: 'L_{\\max}',
      shape: 'scalar',
      meaning: 'The number of rows in the table, fixed when the model is built.',
    },
  ],
};

export const ropeEquation: EquationDefinition = {
  id: 'rotary-embedding',
  title: 'Rotary position embedding, one pair',
  latex:
    '\\sym{dot}{\\big(R_{m\\theta}\\,q\\big)^{\\top}\\big(R_{n\\theta}\\,k\\big)} = \\sym{q}{q}^{\\top} R_{(\\sym{n}{n}-\\sym{m}{m})\\sym{theta}{\\theta}}\\,\\sym{k}{k},\\qquad R_{\\alpha} = \\sym{rot}{\\begin{pmatrix}\\cos\\alpha & -\\sin\\alpha\\\\ \\sin\\alpha & \\cos\\alpha\\end{pmatrix}}',
  explanation:
    'The query is rotated by its position and the key by its own. In their dot product only the difference of the two positions survives (Su et al. 2021, sections 3.2 and 3.4).',
  symbols: [
    {
      id: 'dot',
      label: 'Attention score of the pair',
      latex: '(R_{m\\theta}q)^{\\top}(R_{n\\theta}k)',
      role: 'output',
      shape: 'scalar',
      operationId: 'dot',
      meaning: 'This pair’s share of the query-key score.',
    },
    {
      id: 'q',
      label: 'Query pair',
      latex: 'q',
      role: 'param',
      shape: '[2]',
      operationId: 'rotate',
      meaning: 'Two neighbouring components of a query vector.',
    },
    {
      id: 'k',
      label: 'Key pair',
      latex: 'k',
      role: 'param',
      shape: '[2]',
      operationId: 'rotate',
      meaning: 'The same two components of a key vector.',
    },
    {
      id: 'm',
      label: 'Query position',
      latex: 'm',
      shape: 'scalar',
      operationId: 'rotate',
      meaning: 'Where the query token is.',
    },
    {
      id: 'n',
      label: 'Key position',
      latex: 'n',
      shape: 'scalar',
      operationId: 'rotate',
      meaning: 'Where the key token is.',
    },
    {
      id: 'theta',
      label: 'Angle per position',
      latex: '\\theta',
      shape: 'radians',
      operationId: 'rotate',
      meaning:
        'Each pair $i = 1,\\dots,d/2$ has its own $\\theta_i = 10000^{-2(i-1)/d}$, so the pairs turn at different speeds.',
    },
    {
      id: 'rot',
      label: 'Rotation matrix',
      latex: 'R_{\\alpha}',
      shape: '[2, 2]',
      operationId: 'rotate',
      meaning: 'Turns a vector counterclockwise by $\\alpha$ without changing its length.',
    },
  ],
};
