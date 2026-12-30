import type { EquationDefinition } from '../types';

export const postNormEquation: EquationDefinition = {
  id: 'post-layernorm-block',
  title: 'Post-LayerNorm block',
  latex:
    '\\begin{aligned}\\sym{h}{h} &= \\sym{n1}{\\mathrm{LN}_1}\\big(\\sym{x}{x} + \\sym{att}{\\mathrm{Attention}(x)}\\big)\\\\ \\sym{y}{y} &= \\sym{n2}{\\mathrm{LN}_2}\\big(h + \\sym{ffn}{\\mathrm{FFN}(h)}\\big)\\end{aligned}',
  explanation:
    'The ordering of Vaswani et al. (2017). Each sublayer adds to the residual stream, then the sum is normalized.',
  symbols: [
    {
      id: 'x',
      label: 'Block input',
      latex: 'x',
      role: 'input',
      shape: '[positions, d_model]',
      operationId: 'input',
      meaning: 'One row per position: the residual stream entering the block.',
    },
    {
      id: 'att',
      label: 'Self-attention',
      latex: '\\mathrm{Attention}(x)',
      role: 'hidden',
      shape: '[positions, d_model]',
      operationId: 'attention',
      meaning: 'Multi-head attention, the only part that moves information between positions.',
    },
    {
      id: 'n1',
      label: 'First LayerNorm',
      latex: '\\mathrm{LN}_1',
      role: 'param',
      operationId: 'norm1',
      meaning: 'LayerNorm with its own gain and bias.',
    },
    {
      id: 'h',
      label: 'Middle of the block',
      latex: 'h',
      role: 'hidden',
      shape: '[positions, d_model]',
      operationId: 'add1',
      meaning: 'The residual stream between the two sublayers.',
    },
    {
      id: 'ffn',
      label: 'Feed-forward network',
      latex: '\\mathrm{FFN}(h)',
      role: 'hidden',
      shape: '[positions, d_model]',
      operationId: 'ffn',
      meaning: 'The same small network applied to every position separately.',
    },
    {
      id: 'n2',
      label: 'Second LayerNorm',
      latex: '\\mathrm{LN}_2',
      role: 'param',
      operationId: 'norm2',
      meaning: 'A second LayerNorm with separate parameters.',
    },
    {
      id: 'y',
      label: 'Block output',
      latex: 'y',
      role: 'output',
      shape: '[positions, d_model]',
      operationId: 'add2',
      meaning: 'Same shape as the input, so blocks can be stacked.',
    },
  ],
};

export const preNormEquation: EquationDefinition = {
  id: 'pre-layernorm-block',
  title: 'Pre-LayerNorm block',
  latex:
    '\\begin{aligned}\\sym{h}{h} &= \\sym{x}{x} + \\sym{att}{\\mathrm{Attention}}\\big(\\sym{n1}{\\mathrm{LN}_1}(x)\\big)\\\\ \\sym{y}{y} &= h + \\sym{ffn}{\\mathrm{FFN}}\\big(\\sym{n2}{\\mathrm{LN}_2}(h)\\big)\\end{aligned}',
  explanation:
    'Normalization moves inside the residual branch, so the stream itself is only ever added to. A stack of these usually ends with one more LayerNorm.',
  symbols: postNormEquation.symbols.map((s) =>
    s.id === 'att'
      ? { ...s, latex: '\\mathrm{Attention}' }
      : s.id === 'ffn'
        ? { ...s, latex: '\\mathrm{FFN}' }
        : s,
  ),
};

export const layerNormEquation: EquationDefinition = {
  id: 'layer-norm',
  title: 'Layer normalization',
  latex:
    '\\begin{aligned}\\sym{out}{\\mathrm{LN}(x)_j} &= \\sym{gain}{\\gamma_j}\\,\\frac{\\sym{x}{x_j} - \\sym{mu}{\\mu}}{\\sqrt{\\sym{var}{\\sigma^2} + \\sym{eps}{\\epsilon}}} + \\sym{bias}{\\beta_j} \\\\[4pt] \\mu &= \\frac{1}{d}\\sum_{k=1}^{d} x_k \\\\ \\sigma^2 &= \\frac{1}{d}\\sum_{k=1}^{d} (x_k - \\mu)^2\\end{aligned}',
  explanation:
    'Applied to one position at a time: the mean and variance are taken over its d features.',
  symbols: [
    {
      id: 'out',
      label: 'Normalized value',
      latex: '\\mathrm{LN}(x)_j',
      role: 'output',
      operationId: 'norm1',
      meaning: 'Feature number $j$ of the result.',
    },
    {
      id: 'x',
      label: 'Feature',
      latex: 'x_j',
      role: 'input',
      meaning: 'Feature number $j$ of one position.',
    },
    { id: 'mu', label: 'Mean', latex: '\\mu', meaning: 'Mean of this position’s features.' },
    {
      id: 'var',
      label: 'Variance',
      latex: '\\sigma^2',
      meaning: 'Population variance of this position’s features (divided by $d$).',
    },
    {
      id: 'eps',
      label: 'Epsilon',
      latex: '\\epsilon',
      meaning: 'A small constant that prevents division by zero. Here $10^{-5}$.',
    },
    {
      id: 'gain',
      label: 'Gain',
      latex: '\\gamma_j',
      role: 'param',
      shape: '[d_model]',
      meaning: 'Learned scale, one per feature. It starts at 1.',
    },
    {
      id: 'bias',
      label: 'Bias',
      latex: '\\beta_j',
      role: 'param',
      shape: '[d_model]',
      meaning: 'Learned shift, one per feature. It starts at 0.',
    },
  ],
};

export const rmsNormEquation: EquationDefinition = {
  id: 'rms-norm',
  title: 'RMSNorm',
  latex:
    '\\sym{out}{\\mathrm{RMSNorm}(x)_j} = \\sym{gain}{g_j}\\,\\frac{\\sym{x}{x_j}}{\\sqrt{\\sym{ms}{\\frac{1}{d}\\sum_k x_k^2} + \\epsilon}}',
  explanation: 'No mean is subtracted and there is no bias.',
  symbols: [
    {
      id: 'out',
      label: 'Normalized value',
      latex: '\\mathrm{RMSNorm}(x)_j',
      role: 'output',
      meaning: 'Feature number $j$ of the result.',
    },
    { id: 'x', label: 'Feature', latex: 'x_j', role: 'input', meaning: 'One input feature.' },
    {
      id: 'ms',
      label: 'Mean square',
      latex: '\\frac{1}{d}\\sum_k x_k^2',
      meaning: 'The mean of the squared features of this position.',
    },
    { id: 'gain', label: 'Gain', latex: 'g_j', role: 'param', meaning: 'Learned scale.' },
  ],
};

export const ffnEquation: EquationDefinition = {
  id: 'feed-forward',
  title: 'Position-wise feed-forward network',
  latex:
    '\\sym{out}{\\mathrm{FFN}(x)} = \\sym{act}{\\phi}\\big(\\sym{x}{x}\\,\\sym{w1}{W_1} + b_1\\big)\\,\\sym{w2}{W_2} + b_2',
  explanation:
    'Widen each position from d_model to d_ff, apply a nonlinearity, and project back. A token is a row, so weights multiply on the right.',
  symbols: [
    {
      id: 'x',
      label: 'Input',
      latex: 'x',
      role: 'input',
      shape: '[positions, d_model]',
      operationId: 'input',
      meaning: 'Each row is processed on its own.',
    },
    {
      id: 'w1',
      label: 'First weights',
      latex: 'W_1',
      role: 'param',
      shape: '[d_model, d_ff]',
      operationId: 'projected',
      meaning: 'Widens each position, with bias $b_1$ of shape [d_ff].',
    },
    {
      id: 'act',
      label: 'Activation',
      latex: '\\phi',
      role: 'hidden',
      operationId: 'activated',
      meaning: 'ReLU in the original paper, GELU in BERT and GPT-2.',
    },
    {
      id: 'w2',
      label: 'Second weights',
      latex: 'W_2',
      role: 'param',
      shape: '[d_ff, d_model]',
      operationId: 'output',
      meaning: 'Projects back to the model width, with bias $b_2$ of shape [d_model].',
    },
    {
      id: 'out',
      label: 'Output',
      latex: '\\mathrm{FFN}(x)',
      role: 'output',
      shape: '[positions, d_model]',
      operationId: 'output',
      meaning: 'Added to the residual stream by the block.',
    },
  ],
};

export const swigluEquation: EquationDefinition = {
  id: 'swiglu',
  title: 'SwiGLU feed-forward network',
  latex:
    '\\sym{out}{\\mathrm{FFN}_{\\mathrm{SwiGLU}}(x)} = \\big(\\sym{act}{\\mathrm{Swish}_1}(\\sym{x}{x}\\,\\sym{w}{W}) \\odot \\sym{v}{x V}\\big)\\,\\sym{w2}{W_2}',
  explanation:
    'One projection is passed through Swish and multiplied element by element with a second, plain projection (Shazeer 2020). No bias terms.',
  symbols: [
    {
      id: 'x',
      label: 'Input',
      latex: 'x',
      role: 'input',
      shape: '[positions, d_model]',
      operationId: 'input',
      meaning: 'Each row is processed on its own.',
    },
    {
      id: 'w',
      label: 'Gate weights',
      latex: 'W',
      role: 'param',
      shape: '[d_model, d_ff]',
      operationId: 'projected',
      meaning: 'Produces the numbers that become the gate.',
    },
    {
      id: 'act',
      label: 'Swish',
      latex: '\\mathrm{Swish}_1',
      role: 'hidden',
      operationId: 'activated',
      meaning: '$z\\,\\sigma(z)$, also called SiLU. It can be negative or larger than 1.',
    },
    {
      id: 'v',
      label: 'Gated values',
      latex: 'x V',
      role: 'param',
      shape: '[positions, d_ff]',
      operationId: 'gate',
      meaning: 'A second linear projection, with its own weights $V$ and no activation.',
    },
    {
      id: 'w2',
      label: 'Output weights',
      latex: 'W_2',
      role: 'param',
      shape: '[d_ff, d_model]',
      operationId: 'output',
      meaning: 'Projects the gated hidden vector back to the model width.',
    },
    {
      id: 'out',
      label: 'Output',
      latex: '\\mathrm{FFN}_{\\mathrm{SwiGLU}}(x)',
      role: 'output',
      shape: '[positions, d_model]',
      operationId: 'output',
      meaning: 'Added to the residual stream by the block.',
    },
  ],
};

export const geluEquation: EquationDefinition = {
  id: 'gelu',
  title: 'GELU',
  latex:
    '\\sym{g}{\\mathrm{GELU}(z)} = \\sym{z}{z}\\,\\sym{phi}{\\Phi(z)} = \\frac{z}{2}\\Big(1 + \\mathrm{erf}\\frac{z}{\\sqrt{2}}\\Big)',
  explanation: 'The input weighted by the probability that a standard normal falls below it.',
  symbols: [
    { id: 'g', label: 'GELU', latex: '\\mathrm{GELU}(z)', role: 'output', meaning: 'The result.' },
    { id: 'z', label: 'Input', latex: 'z', role: 'input', meaning: 'One pre-activation.' },
    {
      id: 'phi',
      label: 'Normal CDF',
      latex: '\\Phi(z)',
      meaning: 'The standard normal cumulative distribution, between 0 and 1.',
    },
  ],
};

export const decoderStackEquation: EquationDefinition = {
  id: 'decoder-only-model',
  title: 'A decoder-only model',
  latex:
    '\\begin{aligned}\\sym{h0}{H_0} &= \\sym{e}{E}[t] + \\sym{p}{P}\\\\ H_\\ell &= \\sym{b}{\\mathrm{Block}_\\ell}(H_{\\ell-1})\\\\ \\sym{pr}{p} & = \\mathrm{softmax}\\big(\\mathrm{LN}(H_L)\\,\\sym{o}{W_{\\mathrm{out}}}\\big)\\end{aligned}',
  explanation:
    'Embed the token ids, add positions, run L blocks, normalize (for pre-norm), project to the vocabulary and apply softmax to each row.',
  symbols: [
    {
      id: 'h0',
      label: 'First block input',
      latex: 'H_0',
      role: 'hidden',
      shape: '[positions, d_model]',
      operationId: 'embed',
      meaning: 'The residual stream before the first block.',
    },
    {
      id: 'e',
      label: 'Embedding table',
      latex: 'E',
      role: 'param',
      shape: '[vocab, d_model]',
      operationId: 'embed',
      meaning: '$E[t]$ picks the rows for the token ids $t$.',
    },
    {
      id: 'p',
      label: 'Position information',
      latex: 'P',
      shape: '[positions, d_model]',
      operationId: 'embed',
      meaning: 'Sinusoidal or learned. Some models rotate queries and keys instead.',
    },
    {
      id: 'b',
      label: 'Block',
      latex: '\\mathrm{Block}_\\ell',
      role: 'hidden',
      operationId: 'blocks',
      meaning: 'Block number $\\ell$, with its own weights.',
    },
    {
      id: 'o',
      label: 'Output projection',
      latex: 'W_{\\mathrm{out}}',
      role: 'param',
      shape: '[d_model, vocab]',
      operationId: 'logits',
      meaning: 'Often tied to the transpose of $E$.',
    },
    {
      id: 'pr',
      label: 'Next-token probabilities',
      latex: 'p',
      role: 'output',
      shape: '[positions, vocab]',
      operationId: 'softmax',
      meaning: 'One distribution per position.',
    },
  ],
};
