import type { Concept } from '../types';

const c = (
  slug: string,
  title: string,
  definition: string,
  prerequisites: string[],
  related: string[],
  topics: string[],
): Concept => ({ slug, title, definition, group: 'Inference', prerequisites, related, topics });

export const concepts: Concept[] = [
  c(
    'autoregressive-generation',
    'Autoregressive generation',
    'Producing a sequence one token at a time: predict a distribution from the tokens so far, pick a token, append it and repeat. Each choice becomes input to the next prediction.',
    ['softmax', 'logits'],
    ['temperature', 'context-window'],
    ['text-generation'],
  ),
  c(
    'context-window',
    'Context window',
    'The most recent tokens a model is given when it predicts the next one. A token outside the window cannot affect the prediction.',
    [],
    ['autoregressive-generation', 'kv-cache', 'causal-mask'],
    ['text-generation'],
  ),
  c(
    'top-k-sampling',
    'Top-k sampling',
    'Keep only the $k$ most likely tokens, renormalise their probabilities and draw from them. It stops very unlikely tokens from ever being chosen.',
    ['autoregressive-generation'],
    ['temperature'],
    ['text-generation'],
  ),
  c(
    'kv-cache',
    'Key-value cache',
    'The keys and values of earlier positions, stored during decoding so that each step projects only the newest token. It grows linearly with the number of tokens.',
    ['autoregressive-generation', 'query-key-value'],
    ['context-window', 'computational-complexity', 'causal-mask'],
    ['kv-cache'],
  ),
  c(
    'computational-complexity',
    'Computational complexity',
    'How the amount of work or memory grows as the input grows. Full attention compares every pair of tokens, so it grows with the square of the sequence length. This says nothing on its own about seconds.',
    [],
    ['flash-attention', 'kv-cache'],
    ['attention-complexity'],
  ),
  c(
    'flash-attention',
    'FlashAttention',
    'An exact way to compute attention in tiles that keeps only a running maximum, sum and output for each query, so the full score matrix is never written to slow memory (Dao et al., 2022).',
    ['self-attention', 'computational-complexity'],
    ['kv-cache'],
    ['flash-attention'],
  ),
];
