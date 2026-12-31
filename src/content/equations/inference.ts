import type { EquationDefinition } from '../types';

export const temperatureEquation: EquationDefinition = {
  id: 'temperature-softmax',
  title: 'Next-token probabilities with temperature',
  latex:
    '\\sym{p}{p_w} = \\frac{\\exp(\\sym{z}{z_w} / \\sym{T}{T})}{\\sum_{v \\in \\sym{K}{\\mathcal{K}}} \\exp(\\sym{z}{z_v} / \\sym{T}{T})}',
  explanation:
    'Divide each logit by the temperature, then apply softmax over the tokens that are still allowed.',
  symbols: [
    {
      id: 'p',
      label: 'Probability of token w',
      latex: 'p_w',
      role: 'output',
      shape: '[vocabulary]',
      operationId: 'sample',
      meaning: 'The chance that token w is appended. A token that was removed has probability 0.',
    },
    {
      id: 'z',
      label: 'Logit',
      latex: 'z_w',
      role: 'hidden',
      shape: '[vocabulary]',
      operationId: 'logits',
      meaning: 'One score per vocabulary token, produced by the model from the context.',
    },
    {
      id: 'T',
      label: 'Temperature',
      latex: 'T',
      role: 'param',
      shape: 'positive scalar',
      operationId: 'temperature',
      meaning:
        'Below 1 it sharpens the distribution and above 1 it flattens it. It never changes which token is the most likely.',
    },
    {
      id: 'K',
      label: 'Allowed tokens',
      latex: '\\mathcal{K}',
      shape: 'set of tokens',
      operationId: 'filter',
      meaning: 'The whole vocabulary, or the k tokens with the highest logits under top-k.',
    },
  ],
};

export const countModelEquation: EquationDefinition = {
  id: 'count-model-logits',
  title: 'The logits of the counting model',
  latex:
    '\\sym{z}{z_w} = \\log \\frac{\\sym{c}{c(h, w)} + \\sym{k}{\\kappa}}{\\sym{ch}{c(h)} + \\sym{k}{\\kappa}\\,\\sym{V}{V}}',
  explanation:
    'This toy model only counts. A Transformer computes its logits from the context with learned weights instead.',
  symbols: [
    {
      id: 'z',
      label: 'Logit',
      latex: 'z_w',
      role: 'hidden',
      operationId: 'logits',
      meaning: 'The natural logarithm of the smoothed probability.',
    },
    {
      id: 'c',
      label: 'Count of w after h',
      latex: 'c(h, w)',
      role: 'input',
      operationId: 'count',
      meaning:
        'How often token w followed the history h (the last one or two tokens) in the corpus.',
    },
    {
      id: 'ch',
      label: 'Count of the history',
      latex: 'c(h)',
      role: 'input',
      operationId: 'count',
      meaning: 'How often the history was followed by anything.',
    },
    {
      id: 'k',
      label: 'Smoothing constant',
      latex: '\\kappa',
      role: 'param',
      meaning:
        'Added to every count, so that a token never seen after h keeps a small probability.',
    },
    { id: 'V', label: 'Vocabulary size', latex: 'V', meaning: 'The number of different tokens.' },
  ],
};

export const kvCacheEquations: EquationDefinition[] = [
  {
    id: 'kv-cache-append',
    title: 'Append one key and one value',
    latex:
      '\\sym{K}{K_t} = \\begin{bmatrix} K_{t-1} \\\\ \\sym{x}{\\mathbf{x}_t} \\sym{WK}{W_K} \\end{bmatrix}, \\qquad \\sym{V}{V_t} = \\begin{bmatrix} V_{t-1} \\\\ \\sym{x}{\\mathbf{x}_t} \\sym{WV}{W_V} \\end{bmatrix}',
    explanation: 'Earlier rows are copied unchanged. Only the last row is new.',
    symbols: [
      {
        id: 'K',
        label: 'Cached keys',
        latex: 'K_t',
        role: 'hidden',
        shape: '[t, d_model]',
        operationId: 'append',
        meaning: 'One key row per position up to t.',
      },
      {
        id: 'V',
        label: 'Cached values',
        latex: 'V_t',
        role: 'hidden',
        shape: '[t, d_model]',
        operationId: 'append',
        meaning: 'One value row per position up to t.',
      },
      {
        id: 'x',
        label: 'New token vector',
        latex: '\\mathbf{x}_t',
        role: 'input',
        shape: '[d_model]',
        meaning: 'The input of the layer at position t.',
      },
      {
        id: 'WK',
        label: 'Key projection',
        latex: 'W_K',
        role: 'param',
        shape: '[d_model, d_model]',
        meaning: 'Fixed during decoding, which is why old keys stay valid.',
      },
      {
        id: 'WV',
        label: 'Value projection',
        latex: 'W_V',
        role: 'param',
        shape: '[d_model, d_model]',
        meaning: 'Also fixed during decoding.',
      },
    ],
  },
  {
    id: 'kv-cache-attend',
    title: 'One query against the whole cache',
    latex:
      '\\sym{o}{\\mathbf{o}_t} = \\operatorname{softmax}\\!\\left(\\frac{\\sym{q}{\\mathbf{q}_t} \\sym{K}{K_t}^{\\top}}{\\sqrt{\\sym{dk}{d_k}}}\\right) \\sym{V}{V_t}',
    explanation:
      'Written for one head. No mask is needed, because the cache holds nothing after position t.',
    symbols: [
      {
        id: 'o',
        label: 'Head output',
        latex: '\\mathbf{o}_t',
        role: 'output',
        shape: '[d_k]',
        operationId: 'attend',
        meaning: 'The weighted sum of the cached values.',
      },
      {
        id: 'q',
        label: 'New query',
        latex: '\\mathbf{q}_t',
        role: 'input',
        shape: '[d_k]',
        operationId: 'query',
        meaning: 'The query of the newest position. It is used once and not cached.',
      },
      {
        id: 'K',
        label: 'Cached keys',
        latex: 'K_t',
        role: 'hidden',
        shape: '[t, d_k]',
        operationId: 'append',
        meaning: 'The keys of one head.',
      },
      {
        id: 'V',
        label: 'Cached values',
        latex: 'V_t',
        role: 'hidden',
        shape: '[t, d_k]',
        operationId: 'append',
        meaning: 'The values of one head.',
      },
      {
        id: 'dk',
        label: 'Head width',
        latex: 'd_k',
        shape: 'd_model / heads',
        meaning: 'The number of components of each key in one head.',
      },
    ],
  },
];

export const complexityEquations: EquationDefinition[] = [
  {
    id: 'score-memory',
    title: 'Memory of the score matrices of one layer',
    latex:
      '\\sym{S}{M_{S}} = \\sym{B}{B} \\cdot \\sym{h}{h} \\cdot \\sym{n}{n}^2 \\cdot \\sym{b}{b}',
    explanation:
      'What it costs to hold every query-key score at once. Some implementations never do.',
    symbols: [
      {
        id: 'S',
        label: 'Score matrix bytes',
        latex: 'M_S',
        role: 'output',
        operationId: 'scores',
        meaning: 'Bytes for the score matrices of one layer.',
      },
      { id: 'B', label: 'Batch size', latex: 'B', meaning: 'Sequences processed together.' },
      { id: 'h', label: 'Heads', latex: 'h', meaning: 'Attention heads in the layer.' },
      {
        id: 'n',
        label: 'Sequence length',
        latex: 'n',
        role: 'input',
        meaning: 'Number of tokens. It appears squared.',
      },
      {
        id: 'b',
        label: 'Bytes per number',
        latex: 'b',
        meaning: '4 for fp32, 2 for fp16 or bf16.',
      },
    ],
  },
  {
    id: 'kv-memory',
    title: 'Size of the key-value cache',
    latex:
      '\\sym{C}{M_{KV}} = \\sym{B}{B} \\cdot \\sym{L}{L} \\cdot \\sym{h}{h} \\cdot \\sym{n}{n} \\cdot \\sym{dh}{d_{\\text{head}}} \\cdot 2 \\cdot \\sym{b}{b}',
    explanation: 'The factor 2 is for keys and values. Length appears once, so growth is linear.',
    symbols: [
      {
        id: 'C',
        label: 'Cache bytes',
        latex: 'M_{KV}',
        role: 'hidden',
        operationId: 'cache',
        meaning: 'Bytes to keep all keys and values of all layers.',
      },
      { id: 'B', label: 'Batch size', latex: 'B', meaning: 'Sequences being decoded together.' },
      { id: 'L', label: 'Layers', latex: 'L', meaning: 'Each layer has its own cache.' },
      {
        id: 'h',
        label: 'Heads',
        latex: 'h',
        meaning: 'Key-value heads. Here equal to the query heads.',
      },
      {
        id: 'n',
        label: 'Sequence length',
        latex: 'n',
        role: 'input',
        meaning: 'Cached positions.',
      },
      {
        id: 'dh',
        label: 'Head width',
        latex: 'd_{\\text{head}}',
        meaning: 'Here d_model divided by the number of heads.',
      },
      { id: 'b', label: 'Bytes per number', latex: 'b', meaning: 'Depends on the precision.' },
    ],
  },
  {
    id: 'attention-multiply-adds',
    title: 'Multiply-adds of one dense attention layer',
    latex:
      '\\sym{M}{C} = \\underbrace{4\\,\\sym{n}{n}\\,\\sym{d}{d}^2}_{\\text{four projections}} + \\underbrace{2\\,\\sym{n}{n}^2 \\sym{d}{d}}_{\\text{scores and weighted sums}}',
    explanation:
      'One sequence, with heads times head width equal to d. Bias, softmax and masking are left out.',
    symbols: [
      {
        id: 'M',
        label: 'Multiply-adds',
        latex: 'C',
        role: 'output',
        operationId: 'flops',
        meaning: 'One multiplication followed by one addition counts as one.',
      },
      {
        id: 'n',
        label: 'Sequence length',
        latex: 'n',
        role: 'input',
        meaning: 'Number of tokens.',
      },
      { id: 'd', label: 'Model width', latex: 'd', meaning: 'Width of each token vector.' },
    ],
  },
];

export const onlineSoftmaxEquation: EquationDefinition = {
  id: 'online-softmax',
  title: 'Softmax one key block at a time',
  latex:
    "\\begin{aligned} \\sym{mn}{m'} &= \\max(\\sym{m}{m}, \\max \\sym{S}{S_j}) \\\\ \\sym{ln}{\\ell'} &= e^{\\sym{m}{m} - \\sym{mn}{m'}} \\sym{l}{\\ell} + \\textstyle\\sum e^{\\sym{S}{S_j} - \\sym{mn}{m'}} \\\\ \\sym{On}{\\mathbf{o}'} &= \\frac{e^{\\sym{m}{m} - \\sym{mn}{m'}} \\sym{l}{\\ell}\\,\\sym{O}{\\mathbf{o}} + e^{\\sym{S}{S_j} - \\sym{mn}{m'}} \\sym{V}{V_j}}{\\sym{ln}{\\ell'}} \\end{aligned}",
  explanation:
    'For one query, with S_j its scores against key block j. Start from a maximum of minus infinity and a sum of 0.',
  symbols: [
    {
      id: 'mn',
      label: 'New running maximum',
      latex: "m'",
      operationId: 'max',
      meaning: 'The largest score this query has seen, this block included.',
    },
    {
      id: 'm',
      label: 'Old running maximum',
      latex: 'm',
      operationId: 'max',
      meaning: 'The largest score of the earlier blocks.',
    },
    {
      id: 'S',
      label: 'Scores of this block',
      latex: 'S_j',
      role: 'hidden',
      operationId: 'tile',
      meaning: 'This query against the keys of block j, divided by the square root of d.',
    },
    {
      id: 'ln',
      label: 'New running sum',
      latex: "\\ell'",
      operationId: 'sum',
      meaning: 'The softmax denominator so far, measured relative to the new maximum.',
    },
    {
      id: 'l',
      label: 'Old running sum',
      latex: '\\ell',
      operationId: 'sum',
      meaning: 'The denominator of the earlier blocks, relative to the old maximum.',
    },
    {
      id: 'On',
      label: 'New running output',
      latex: "\\mathbf{o}'",
      role: 'output',
      operationId: 'output',
      meaning: 'Exactly the attention output over the keys seen so far.',
    },
    {
      id: 'O',
      label: 'Old running output',
      latex: '\\mathbf{o}',
      role: 'output',
      operationId: 'output',
      meaning: 'The output over the earlier blocks.',
    },
    {
      id: 'V',
      label: 'Values of this block',
      latex: 'V_j',
      role: 'hidden',
      operationId: 'tile',
      meaning: 'One value row per key in block j.',
    },
  ],
};
