import type { Concept } from '../types';

const c = (
  slug: string,
  title: string,
  definition: string,
  prerequisites: string[],
  related: string[],
  topics: string[],
): Concept => ({ slug, title, definition, group: 'Transformers', prerequisites, related, topics });

export const concepts: Concept[] = [
  c(
    'residual-connection',
    'Residual connection',
    'A path that adds a layer’s input to its output, giving $x + f(x)$. The layer only has to compute a change, and gradients have a direct route backwards.',
    ['layer'],
    ['transformer-block'],
    ['transformer-block'],
  ),
  c(
    'layer-normalization',
    'Layer normalization',
    'Subtracting the mean and dividing by the standard deviation of one vector’s features, then applying a learned gain and bias. Each token position is normalized on its own.',
    ['tensor'],
    ['residual-connection'],
    ['layer-normalization'],
  ),
  c(
    'feed-forward-network',
    'Feed-forward network',
    'In a Transformer, a two-layer network applied to every position separately with the same weights: widen, apply a nonlinearity, project back.',
    ['layer', 'activation-function'],
    ['swiglu'],
    ['feed-forward-networks'],
  ),
  c(
    'swiglu',
    'SwiGLU',
    'A feed-forward network in which the Swish of one linear projection multiplies a second projection entry by entry, before projecting back. It has three weight matrices.',
    ['feed-forward-network'],
    ['relu'],
    ['feed-forward-networks'],
  ),
  c(
    'transformer-block',
    'Transformer block',
    'One layer of a Transformer: self-attention and a feed-forward network, each with a residual connection and layer normalization. Input and output have the same shape.',
    ['multi-head-attention', 'residual-connection', 'layer-normalization', 'feed-forward-network'],
    ['encoder', 'decoder'],
    ['transformer-block'],
  ),
  c(
    'encoder',
    'Encoder',
    'A stack of blocks whose self-attention sees the whole input. It turns a sequence into one contextual vector per position.',
    ['transformer-block'],
    ['decoder'],
    ['transformer-architecture'],
  ),
  c(
    'decoder',
    'Decoder',
    'A stack of blocks with causal self-attention, so a position sees only itself and earlier ones. In an encoder-decoder it also reads the encoder output through cross-attention.',
    ['transformer-block'],
    ['encoder'],
    ['transformer-architecture'],
  ),
  c(
    'transformer',
    'Transformer',
    'A neural network built from attention and position-wise feed-forward layers, introduced by Vaswani et al. in 2017. Modern models may keep only the encoder or only the decoder of the original design.',
    ['transformer-block', 'embedding', 'positional-encoding'],
    ['encoder', 'decoder'],
    ['transformer-architecture'],
  ),
];
