import type { EquationDefinition, Role, SymbolDefinition } from '../types';

const sym = (
  id: string,
  label: string,
  latex: string,
  meaning: string,
  shape: string,
  role?: Role,
  operationId?: string,
): SymbolDefinition => ({ id, label, latex, meaning, shape, role, operationId });

const count = sym('n', 'Number of elements', 'n', 'How many values are averaged.', 'whole number');
const prediction = sym(
  'prediction',
  'Prediction',
  '\\hat{y}_i',
  'What the model produced for element $i$.',
  '[n]',
  'output',
);
const target = sym(
  'target',
  'Target',
  'y_i',
  'The value element $i$ should have had.',
  '[n]',
  'input',
);

export const mseEquations: EquationDefinition[] = [
  {
    id: 'mse',
    title: 'Mean squared error',
    latex:
      '\\sym{loss}{L} = \\frac{1}{\\sym{n}{n}}\\sum_i (\\sym{prediction}{\\hat{y}_i} - \\sym{target}{y_i})^2',
    explanation: 'Subtract each target from its prediction, square the result and average.',
    symbols: [
      sym('loss', 'Loss', 'L', 'One number: the mean of the squares.', 'scalar', 'loss', 'mean'),
      count,
      { ...prediction, operationId: 'residual' },
      { ...target, operationId: 'residual' },
    ],
  },
  {
    id: 'mse-gradient',
    title: 'Gradient',
    latex:
      '\\sym{grad}{\\frac{\\partial L}{\\partial \\hat{y}_i}} = \\frac{2}{\\sym{n}{n}}(\\sym{prediction}{\\hat{y}_i} - \\sym{target}{y_i})',
    explanation: 'The push on each prediction grows in proportion to how far off it is.',
    symbols: [
      sym(
        'grad',
        'Gradient',
        '\\partial L/\\partial \\hat{y}_i',
        'How fast the loss rises as this prediction rises.',
        '[n]',
        'grad',
        'grad',
      ),
      count,
      prediction,
      target,
    ],
  },
];

export const maeEquations: EquationDefinition[] = [
  {
    id: 'mae',
    title: 'Mean absolute error',
    latex:
      '\\sym{loss}{L} = \\frac{1}{\\sym{n}{n}}\\sum_i |\\sym{prediction}{\\hat{y}_i} - \\sym{target}{y_i}|',
    explanation: 'Average the distances, ignoring their signs.',
    symbols: [
      sym('loss', 'Loss', 'L', 'The mean distance.', 'scalar', 'loss', 'mean'),
      count,
      { ...prediction, operationId: 'residual' },
      { ...target, operationId: 'residual' },
    ],
  },
  {
    id: 'mae-gradient',
    title: 'Subgradient',
    latex:
      '\\sym{grad}{\\frac{\\partial L}{\\partial \\hat{y}_i}} = \\frac{1}{\\sym{n}{n}}\\,\\mathrm{sign}(\\sym{prediction}{\\hat{y}_i} - \\sym{target}{y_i})',
    explanation:
      'Every miss pushes equally hard. At an exact hit the slope does not exist, and sign(0) = 0 is used.',
    symbols: [
      sym(
        'grad',
        'Subgradient',
        '\\partial L/\\partial \\hat{y}_i',
        '$+1/n$, $-1/n$ or 0.',
        '[n]',
        'grad',
        'grad',
      ),
      count,
      prediction,
      target,
    ],
  },
];

const probability = sym(
  'p',
  'Predicted probability',
  'p',
  'The sigmoid of the logit: the model’s probability for label 1.',
  '0 to 1',
  'output',
  'sigmoid',
);
const logit = sym('z', 'Logit', 'z', 'The raw score of the model.', 'any real number', 'hidden');
const label = sym('y', 'Label', 'y', 'The true class, 0 or 1.', '0 or 1', 'input');

export const bceEquations: EquationDefinition[] = [
  {
    id: 'bce',
    title: 'Binary cross entropy',
    latex:
      '\\sym{loss}{L} = -\\big[\\sym{y}{y}\\ln \\sym{p}{p} + (1-\\sym{y}{y})\\ln(1-\\sym{p}{p})\\big]',
    explanation: 'Minus the log of the probability given to the true label.',
    symbols: [
      sym('loss', 'Loss', 'L', 'The surprise at the true label.', '0 or more', 'loss', 'loss'),
      label,
      probability,
    ],
  },
  {
    id: 'bce-logits',
    title: 'The same loss from the logit',
    latex:
      '\\sym{loss}{L} = \\sym{y}{y}\\,\\mathrm{softplus}(-\\sym{z}{z}) + (1-\\sym{y}{y})\\,\\mathrm{softplus}(\\sym{z}{z})',
    explanation:
      'softplus(x) = ln(1 + eˣ) can be computed without overflow, so this form is finite for every logit.',
    symbols: [
      sym('loss', 'Loss', 'L', 'Equal to the form above.', '0 or more', 'loss', 'loss'),
      label,
      logit,
    ],
  },
  {
    id: 'bce-gradient',
    title: 'Gradient for the logit',
    latex: '\\sym{grad}{\\frac{\\partial L}{\\partial z}} = \\sym{p}{p} - \\sym{y}{y}',
    explanation: 'Predicted minus true. It never exceeds 1 in size.',
    symbols: [
      sym(
        'grad',
        'Gradient',
        '\\partial L/\\partial z',
        'Between −1 and 1.',
        'scalar',
        'grad',
        'grad',
      ),
      probability,
      label,
    ],
  },
];

const classLogits = sym(
  'z',
  'Logits',
  'z_i',
  'One raw score per class.',
  '[classes]',
  'hidden',
  'softmax',
);
const classProbs = sym(
  'p',
  'Probabilities',
  'p_i',
  'The softmax of the logits.',
  '[classes]',
  'output',
  'softmax',
);
const targetIndex = sym(
  't',
  'Target class',
  't',
  'The index of the correct class.',
  'whole number',
  'input',
  'pick',
);

export const crossEntropyEquations: EquationDefinition[] = [
  {
    id: 'cross-entropy',
    title: 'Categorical cross entropy',
    latex:
      '\\sym{loss}{L} = -\\ln \\sym{p}{p}_{\\sym{t}{t}} = \\ln\\sum_j e^{\\sym{z}{z_j}} - z_{t}',
    explanation: 'Minus the log of the probability of the correct class.',
    symbols: [
      sym('loss', 'Loss', 'L', 'One number for the example.', '0 or more', 'loss', 'pick'),
      classProbs,
      targetIndex,
      classLogits,
    ],
  },
  {
    id: 'cross-entropy-gradient',
    title: 'Gradient for the logits',
    latex: '\\sym{grad}{\\frac{\\partial L}{\\partial z_i}} = \\sym{p}{p_i} - \\sym{y}{y_i}',
    explanation: 'Predicted probability minus the one-hot target.',
    symbols: [
      sym(
        'grad',
        'Gradient',
        '\\partial L/\\partial z_i',
        'Adds to 0 over the classes.',
        '[classes]',
        'grad',
        'grad',
      ),
      classProbs,
      sym(
        'y',
        'One-hot target',
        'y_i',
        '1 at the correct class and 0 elsewhere.',
        '[classes]',
        'input',
      ),
    ],
  },
];

const logProbs = sym(
  'logp',
  'Log-probabilities',
  '\\ell_i',
  'The logarithm of each probability. All are 0 or below.',
  '[classes]',
  'output',
  'logsoftmax',
);

export const nllEquations: EquationDefinition[] = [
  {
    id: 'log-softmax',
    title: 'Log-softmax',
    latex: '\\sym{logp}{\\ell_i} = \\sym{z}{z_i} - \\ln\\sum_j e^{z_j}',
    explanation: 'The log of softmax, computed without forming the probabilities first.',
    symbols: [logProbs, { ...classLogits, operationId: 'logsoftmax' }],
  },
  {
    id: 'nll',
    title: 'Negative log-likelihood',
    latex: '\\sym{loss}{L} = -\\sym{logp}{\\ell}_{\\sym{t}{t}}',
    explanation: 'Read the entry for the correct class and change its sign.',
    symbols: [
      sym('loss', 'Loss', 'L', 'Equals cross entropy of the logits.', '0 or more', 'loss', 'pick'),
      logProbs,
      targetIndex,
    ],
  },
];

const dist = (id: 'p' | 'q', meaning: string, role: Role) =>
  sym(
    id,
    id === 'p' ? 'Distribution P' : 'Distribution Q',
    `${id}_i`,
    meaning,
    '[outcomes]',
    role,
    'ratio',
  );

export const klEquations: EquationDefinition[] = [
  {
    id: 'kl',
    title: 'Kullback–Leibler divergence',
    latex:
      '\\sym{loss}{D_{\\mathrm{KL}}(P\\,\\|\\,Q)} = \\sum_i \\sym{p}{p_i}\\ln\\frac{\\sym{p}{p_i}}{\\sym{q}{q_i}}',
    explanation:
      'The average, under P, of how many more nats Q charges for an outcome than P would.',
    symbols: [
      sym(
        'loss',
        'KL divergence',
        'D_{\\mathrm{KL}}',
        '0 or more, and 0 only when P equals Q.',
        'nats',
        'loss',
        'sum',
      ),
      dist('p', 'The reference distribution, usually the data or a teacher.', 'input'),
      dist('q', 'The approximation, usually the model.', 'output'),
    ],
  },
  {
    id: 'kl-cross-entropy',
    title: 'Relation to cross entropy',
    latex: '\\sym{ce}{H(P,Q)} = \\sym{entropy}{H(P)} + \\sym{loss}{D_{\\mathrm{KL}}(P\\,\\|\\,Q)}',
    explanation:
      'If P is fixed, lowering cross entropy and lowering KL divergence are the same thing.',
    symbols: [
      sym('ce', 'Cross entropy', 'H(P,Q)', 'The average cost of coding P with Q.', 'nats'),
      sym(
        'entropy',
        'Entropy',
        'H(P)',
        'The uncertainty in P itself, which Q cannot reduce.',
        'nats',
      ),
      sym(
        'loss',
        'KL divergence',
        'D_{\\mathrm{KL}}',
        'The extra cost of using Q.',
        'nats',
        'loss',
        'sum',
      ),
    ],
  },
];

export const infoNceEquations: EquationDefinition[] = [
  {
    id: 'info-nce',
    title: 'InfoNCE, one direction',
    latex:
      '\\sym{loss}{L} = -\\frac{1}{\\sym{n}{N}}\\sum_{i=1}^{N} \\ln\\frac{\\exp(\\sym{s}{s_{ii}}/\\sym{tau}{\\tau})}{\\sum_{j=1}^{N}\\exp(\\sym{s}{s_{ij}}/\\sym{tau}{\\tau})}',
    explanation:
      'Each anchor must pick its own positive out of all N positives. The other N − 1 act as negatives.',
    symbols: [
      sym('loss', 'Loss', 'L', 'Mean cross entropy over the rows.', 'scalar', 'loss', 'loss'),
      sym('n', 'Number of pairs', 'N', 'The batch size.', 'whole number'),
      sym(
        's',
        'Similarity',
        's_{ij}',
        'Cosine similarity of anchor $i$ and positive $j$.',
        '[N, N]',
        'hidden',
        'similarity',
      ),
      sym(
        'tau',
        'Temperature',
        '\\tau',
        'Divides every similarity before softmax.',
        'above 0',
        'param',
        'softmax',
      ),
    ],
  },
  {
    id: 'cosine',
    title: 'Cosine similarity',
    latex: '\\sym{s}{s_{ij}} = \\frac{\\sym{a}{a_i}\\cdot \\sym{b}{b_j}}{\\|a_i\\|\\,\\|b_j\\|}',
    explanation: 'Both vectors are scaled to length 1, so only direction counts.',
    symbols: [
      sym('s', 'Similarity', 's_{ij}', 'From −1 to 1.', '[N, N]', 'hidden', 'similarity'),
      sym(
        'a',
        'Anchor',
        'a_i',
        'The embedding that is searching.',
        '[dimensions]',
        'input',
        'normalise',
      ),
      sym(
        'b',
        'Positive',
        'b_j',
        'A candidate. Number $i$ belongs to anchor $i$.',
        '[dimensions]',
        'output',
        'normalise',
      ),
    ],
  },
];

export const hingeEquations: EquationDefinition[] = [
  {
    id: 'hinge',
    title: 'Hinge loss',
    latex: '\\sym{loss}{L} = \\max(0,\\; 1 - \\sym{y}{y}\\,\\sym{s}{s})',
    explanation: 'No cost once the score is on the right side by a margin of 1 or more.',
    symbols: [
      sym('loss', 'Loss', 'L', 'A straight line, then flat.', '0 or more', 'loss', 'hinge'),
      sym('y', 'Label', 'y', 'The true class, written as −1 or +1.', '−1 or +1', 'input', 'margin'),
      sym(
        's',
        'Score',
        's',
        'The raw output of the classifier.',
        'any real number',
        'output',
        'margin',
      ),
    ],
  },
];
