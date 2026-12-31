import type { LessonDefinition } from '../../types';
import { decoderStackEquation } from '../../equations/transformer';

export const lesson: LessonDefinition = {
  slug: 'transformer-architecture',
  lastReviewed: '2026-12-30',
  objectives: [
    'Follow token ids to output probabilities',
    'Tell encoder-only, decoder-only and encoder-decoder models apart',
    'Say what cross-attention reads from where',
  ],
  sections: [
    {
      id: 'path',
      title: 'From tokens to probabilities',
      body: `
A tokenizer turns text into **token ids**. An embedding table gives each id a vector, and position information is added or applied, because attention on its own ignores order.

The vectors then pass through a stack of blocks. A final projection turns each position into one score, or *logit*, per vocabulary entry, and softmax turns the scores into probabilities.`,
      equations: [decoderStackEquation],
      labId: 'architecture-explorer',
      tryThis:
        'Select Token embedding, then Output projection. With the output tied to the embedding, the projection has no parameters of its own.',
    },
    {
      id: 'families',
      title: 'Three arrangements',
      body: `
- **Decoder-only**: self-attention with a causal mask, so each position predicts from the past. GPT-2 is an example.
- **Encoder-only**: self-attention without that mask, so each position reads both sides. BERT is an example. It is used to produce representations for other tasks, not to write text left to right.
- **Encoder-decoder**: the original 2017 Transformer, built for translation. An encoder reads the source sentence and a decoder writes the target.

Not every modern Transformer has both an encoder and a decoder. The names describe which parts of the original design a model keeps.`,
      labId: 'architecture-explorer',
      labConfig: { mode: 'encoder' },
      tryThis:
        'Switch between Encoder-only and Decoder-only with the same sizes and select the attention box. The shapes are the same; the mask is what differs.',
    },
    {
      id: 'cross',
      title: 'Cross-attention',
      body: `
Each decoder block of an encoder-decoder has a third sublayer. Its **queries** come from the decoder, and its **keys and values** come from the output of the encoder.

With a source of 12 tokens and a target of 10, the cross-attention weights have shape [10, 12] for each head. Every target position may read the whole source, so there is no causal mask here.`,
      labId: 'architecture-explorer',
      labConfig: {
        mode: 'encoder-decoder',
        layers: '6',
        vocab: 37000,
        ffn: 'relu',
        norm: 'post',
        positions: 'sinusoidal',
      },
      tryThis:
        'Select Cross-attention and check its shapes. The total is 63,045,632 parameters; the paper reports 65 million for its base model.',
      advanced: `
Parameter counts here come from the sizes alone. Published models differ in details. For example, GPT-2 small's code has bias terms in attention: without them this page counts 124,402,944 parameters, and the 36,864 biases bring it to 124,439,808.

Real models may also rotate queries and keys by position (RoPE) instead of adding position vectors at the input.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'bert',
      question: 'Which arrangement does BERT use?',
      options: ['Decoder-only', 'Encoder-only', 'Encoder-decoder'],
      answer: 1,
      explanation: 'BERT is a stack of encoder blocks that read in both directions.',
    },
    {
      kind: 'choice',
      id: 'cross-source',
      question: 'In cross-attention, where do the keys come from?',
      options: ['The decoder stream', 'The embedding table', 'The encoder output'],
      answer: 2,
      explanation:
        'The decoder asks with its queries; the encoder output supplies keys and values.',
    },
    {
      kind: 'numeric',
      id: 'logits',
      question:
        'A model with a 1,000-token vocabulary reads 6 tokens. How many logits does it compute in total?',
      answer: 6000,
      tolerance: 0,
      explanation: 'One row of 1,000 scores for each of the 6 positions.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al. (2017), Attention Is All You Need',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'The encoder-decoder architecture, cross-attention, tied embeddings and base model sizes.',
    },
    {
      title: 'Devlin et al. (2018), BERT',
      url: 'https://arxiv.org/abs/1810.04805',
      note: 'An encoder-only, bidirectional model and its sizes.',
    },
    {
      title: 'GPT-2 model code, OpenAI',
      url: 'https://github.com/openai/gpt-2/blob/master/src/model.py',
      note: 'A decoder-only stack: its sizes, learned positions and tied output.',
    },
  ],
};
