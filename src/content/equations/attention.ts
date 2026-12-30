import type { EquationDefinition } from '../types';

export const attentionEquation: EquationDefinition = {
  id: 'scaled-dot-product-attention',
  title: 'Scaled dot-product attention',
  latex:
    '\\sym{out}{\\operatorname{Attention}(Q,K,V)} = \\sym{weights}{\\operatorname{softmax}}\\!\\left(\\frac{\\sym{Q}{Q}\\,\\sym{K}{K}^{\\top}}{\\sqrt{\\sym{dk}{d_k}}}\\right)\\sym{V}{V}',
  explanation:
    'Every query is compared with every key. The comparisons become weights that sum to 1, and those weights average the values.',
  symbols: [
    {
      id: 'Q',
      label: 'Queries',
      latex: 'Q',
      role: 'param',
      shape: '[sequence, d_k]',
      operationId: 'scores',
      meaning: 'One row per token: what that token is looking for.',
    },
    {
      id: 'K',
      label: 'Keys',
      latex: 'K',
      role: 'param',
      shape: '[sequence, d_k]',
      operationId: 'scores',
      meaning: 'One row per token: what that token can be matched on.',
    },
    {
      id: 'dk',
      label: 'Key width',
      latex: 'd_k',
      shape: 'scalar',
      operationId: 'scores',
      meaning:
        'The number of components in each key. Dividing by its square root keeps the scores from growing with width.',
    },
    {
      id: 'weights',
      label: 'Attention weights',
      latex: '\\operatorname{softmax}',
      role: 'hidden',
      shape: '[sequence, sequence]',
      operationId: 'weights',
      meaning: 'Softmax over each row, so every query has weights that sum to 1.',
    },
    {
      id: 'V',
      label: 'Values',
      latex: 'V',
      role: 'input',
      shape: '[sequence, d_v]',
      operationId: 'output',
      meaning: 'One row per token: the information that gets mixed.',
    },
    {
      id: 'out',
      label: 'Output',
      latex: '\\operatorname{Attention}(Q,K,V)',
      role: 'output',
      shape: '[sequence, d_v]',
      operationId: 'output',
      meaning: 'For each query, a weighted average of all the values.',
    },
  ],
};
