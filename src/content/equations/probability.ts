import type { EquationDefinition } from '../types';

export const softmaxEquations: EquationDefinition[] = [
  {
    id: 'softmax',
    title: 'Softmax with temperature',
    latex:
      '\\sym{p}{p_i} = \\frac{\\exp(\\sym{z}{z_i} / \\sym{temperature}{T})}{\\sym{total}{\\sum_j \\exp(z_j / T)}}',
    explanation:
      'Exponentiate every score to make it positive, then divide by the sum so the results add to 1.',
    symbols: [
      {
        id: 'p',
        label: 'Probability of class i',
        latex: 'p_i',
        role: 'output',
        shape: 'between 0 and 1',
        operationId: 'normalise',
        meaning: 'The share given to class $i$. All shares add to 1.',
      },
      {
        id: 'z',
        label: 'Logit of class i',
        latex: 'z_i',
        role: 'input',
        shape: 'any real number',
        operationId: 'scale',
        meaning: 'The raw score before softmax.',
      },
      {
        id: 'temperature',
        label: 'Temperature',
        latex: 'T',
        role: 'param',
        shape: 'above 0',
        operationId: 'scale',
        meaning:
          'Divides every logit. Small values sharpen the result and large values flatten it.',
      },
      {
        id: 'total',
        label: 'Sum of exponentials',
        latex: '\\sum_j \\exp(z_j / T)',
        role: 'hidden',
        shape: 'positive scalar',
        operationId: 'normalise',
        meaning:
          'The normaliser. The lab displays it after subtracting the largest logit, which scales it but not the probabilities.',
      },
    ],
    steps: [
      {
        latex: 'p_i = \\frac{e^{(z_i - m)/T}\\, e^{m/T}}{\\sum_j e^{(z_j - m)/T}\\, e^{m/T}}',
        note: 'Write each exponential with the largest logit $m$ split off.',
      },
      {
        latex: 'p_i = \\frac{e^{(z_i - m)/T}}{\\sum_j e^{(z_j - m)/T}}',
        note: 'The common factor cancels. No exponent is now above 0, so nothing can overflow. The same argument shows that adding a constant to every logit changes nothing.',
      },
    ],
  },
  {
    id: 'log-softmax',
    title: 'Log probability',
    latex:
      '\\sym{logp}{\\log p_i} = \\frac{\\sym{z}{z_i} - \\sym{max}{m}}{T} - \\log \\sum_j \\exp\\!\\left(\\frac{z_j - m}{T}\\right)',
    explanation:
      'Computing the logarithm directly stays finite even when the probability itself rounds to 0.',
    symbols: [
      {
        id: 'logp',
        label: 'Log probability',
        latex: '\\log p_i',
        role: 'output',
        shape: '0 or below',
        operationId: 'log',
        meaning: 'The natural logarithm of $p_i$. Cross-entropy loss is built from it.',
      },
      {
        id: 'z',
        label: 'Logit of class i',
        latex: 'z_i',
        role: 'input',
        operationId: 'scale',
        meaning: 'The raw score.',
      },
      {
        id: 'max',
        label: 'Largest logit',
        latex: 'm',
        role: 'input',
        operationId: 'shift',
        meaning: 'The largest of the logits, $m = \\max_j z_j$.',
      },
    ],
  },
  {
    id: 'entropy',
    title: 'Entropy',
    latex: '\\sym{entropy}{H(p)} = -\\sum_i \\sym{p}{p_i} \\log p_i',
    explanation:
      'The average surprise of a distribution. It is 0 when one class is certain and largest when all are equal.',
    symbols: [
      {
        id: 'entropy',
        label: 'Entropy',
        latex: 'H(p)',
        shape: '0 to log n, in nats',
        operationId: 'entropy',
        meaning:
          'With the natural logarithm the unit is the nat. A term with $p_i = 0$ counts as 0.',
      },
      {
        id: 'p',
        label: 'Probability of class i',
        latex: 'p_i',
        role: 'output',
        operationId: 'normalise',
        meaning: 'The probability of class $i$.',
      },
    ],
  },
];
