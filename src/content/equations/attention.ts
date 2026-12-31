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

const symbol = (id: string) => {
  const found = attentionEquation.symbols.find((s) => s.id === id);
  if (!found) throw new Error(`Unknown attention symbol ${id}`);
  return found;
};

export const projectionEquation: EquationDefinition = {
  id: 'query-key-value',
  title: 'Queries, keys and values',
  latex:
    '\\sym{Q}{Q} = \\sym{X}{X}\\,\\sym{WQ}{W_Q},\\qquad \\sym{K}{K} = \\sym{X}{X}\\,\\sym{WK}{W_K},\\qquad \\sym{V}{V} = \\sym{X}{X}\\,\\sym{WV}{W_V}',
  explanation:
    'In self-attention all three come from the same tokens, each through its own learned matrix. A token is a row, so the matrices multiply on the right.',
  symbols: [
    {
      id: 'X',
      label: 'Token vectors',
      latex: 'X',
      role: 'input',
      shape: '[sequence, d_model]',
      operationId: 'input',
      meaning: 'One row per token: its embedding, or the output of the previous layer.',
    },
    { ...symbol('Q'), operationId: 'project' },
    { ...symbol('K'), operationId: 'project' },
    { ...symbol('V'), operationId: 'project' },
    {
      id: 'WQ',
      label: 'Query projection',
      latex: 'W_Q',
      role: 'param',
      shape: '[d_model, d_k]',
      operationId: 'project',
      meaning: 'Learned weights that turn a token vector into its query.',
    },
    {
      id: 'WK',
      label: 'Key projection',
      latex: 'W_K',
      role: 'param',
      shape: '[d_model, d_k]',
      operationId: 'project',
      meaning: 'Learned weights that turn a token vector into its key.',
    },
    {
      id: 'WV',
      label: 'Value projection',
      latex: 'W_V',
      role: 'param',
      shape: '[d_model, d_v]',
      operationId: 'project',
      meaning: 'Learned weights that turn a token vector into its value.',
    },
  ],
};

export const maskedAttentionEquation: EquationDefinition = {
  id: 'masked-attention',
  title: 'Attention with a mask',
  latex:
    '\\sym{out}{\\operatorname{Attention}(Q,K,V)} = \\sym{weights}{\\operatorname{softmax}}\\!\\left(\\frac{\\sym{Q}{Q}\\,\\sym{K}{K}^{\\top}}{\\sym{dk}{\\sqrt{d_k}}} + \\sym{M}{M}\\right)\\sym{V}{V}',
  explanation:
    'The mask $M$ is added before the softmax. An entry of 0 changes nothing. An entry of $-\\infty$ makes that weight exactly 0, and the other weights in the row still sum to 1.',
  symbols: [
    symbol('Q'),
    symbol('K'),
    { ...symbol('dk'), latex: '\\sqrt{d_k}', label: 'Scaling factor', operationId: 'scale' },
    {
      id: 'M',
      label: 'Mask',
      latex: 'M',
      shape: '[queries, keys]',
      operationId: 'mask',
      meaning: 'Says which keys each query may use: 0 to keep, $-\\infty$ to remove.',
    },
    symbol('weights'),
    symbol('V'),
    symbol('out'),
  ],
};

export const multiHeadEquation: EquationDefinition = {
  id: 'multi-head-attention',
  title: 'Multi-head attention',
  latex:
    '\\sym{head}{\\mathrm{head}_i} = \\sym{attn}{\\operatorname{Attention}}(QW_i^Q,\\,KW_i^K,\\,VW_i^V),\\qquad \\sym{out}{\\operatorname{MultiHead}(Q,K,V)} = \\sym{concat}{\\operatorname{Concat}(\\mathrm{head}_1,\\dots,\\mathrm{head}_h)}\\,\\sym{WO}{W^O}',
  explanation:
    'Each head has its own projections and runs attention by itself. The head outputs are placed side by side and mixed by one more matrix (Vaswani et al. 2017, section 3.2.2). In self-attention $Q$, $K$ and $V$ are all the token matrix $X$.',
  symbols: [
    {
      id: 'head',
      label: 'Head output',
      latex: '\\mathrm{head}_i',
      role: 'hidden',
      shape: '[sequence, d_v]',
      operationId: 'heads',
      meaning: 'The result of head $i$ of $h$. In the equal-width setup $d_k = d_v = d_{model}/h$.',
    },
    {
      id: 'attn',
      label: 'Scaled dot-product attention',
      latex: '\\operatorname{Attention}',
      role: 'hidden',
      operationId: 'heads',
      meaning: 'The same softmax of scaled scores, applied separately in every head.',
    },
    {
      id: 'concat',
      label: 'Concatenation',
      latex: '\\operatorname{Concat}',
      role: 'hidden',
      shape: '[sequence, h d_v]',
      operationId: 'concat',
      meaning: 'Head outputs joined along the feature axis. No arithmetic happens here.',
    },
    {
      id: 'WO',
      label: 'Output projection',
      latex: 'W^O',
      role: 'param',
      shape: '[h d_v, d_model]',
      operationId: 'output',
      meaning: 'A learned matrix that lets information from different heads combine.',
    },
    {
      id: 'out',
      label: 'Output',
      latex: '\\operatorname{MultiHead}(Q,K,V)',
      role: 'output',
      shape: '[sequence, d_model]',
      operationId: 'output',
      meaning: 'One vector per token, as wide as the input.',
    },
  ],
};
