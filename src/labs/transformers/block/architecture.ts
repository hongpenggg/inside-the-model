import type { ModelConfig, ParameterCounts } from '@/engine/transformer';

/** What the diagram says about one component. Shapes leave out the batch axis. */
export interface Part {
  id: string;
  label: string;
  what: string;
  input: string;
  output: string;
  mask: string;
  /** Weights in this component across all blocks. */
  params: number;
  /** Topic slug of the lesson that teaches it. */
  lesson: string;
  op: 'embed' | 'blocks' | 'logits' | 'softmax';
}

export type Side = 'encoder' | 'decoder';

export interface Sizes {
  sourceLength: number;
  targetLength: number;
}

const shape = (...xs: (number | string)[]) => `[${xs.join(', ')}]`;

/** Every component of the model described by `c`, keyed by id. */
export function describeParts(
  c: ModelConfig,
  counts: ParameterCounts,
  { sourceLength, targetLength }: Sizes,
): Map<string, Part> {
  const parts: Part[] = [];
  const d = c.dModel;
  const pre = c.norm === 'pre';
  const perBlockNorm = 2 * d * c.layers;
  const add = (p: Part) => parts.push(p);
  const sides: Side[] =
    c.mode === 'decoder'
      ? ['decoder']
      : c.mode === 'encoder'
        ? ['encoder']
        : ['encoder', 'decoder'];

  for (const side of sides) {
    const enc = side === 'encoder';
    const n = enc ? sourceLength : targetLength;
    const x = shape(n, d);
    const selfMask = enc
      ? 'No causal mask: every position sees the whole sequence. Padding, if any, is hidden.'
      : 'Causal mask: position i sees positions up to i only. Padding, if any, is hidden too.';
    const who = enc ? 'Encoder' : 'Decoder';

    add({
      id: `${side}-tokens`,
      label: enc ? 'Input token ids' : 'Output token ids so far',
      what: 'A tokenizer turns text into whole numbers, one per token.',
      input: 'text',
      output: shape(n),
      mask: 'None.',
      params: 0,
      lesson: 'transformer-architecture',
      op: 'embed',
    });
    add({
      id: `${side}-embed`,
      label: 'Token embedding',
      what:
        c.mode === 'encoder-decoder'
          ? 'Looks up one row of the embedding table per token id. Here both sides share one table.'
          : 'Looks up one row of the embedding table per token id.',
      input: shape(n),
      output: x,
      mask: 'None.',
      // The shared table is counted once, on the first side that uses it.
      params: counts.tokenEmbedding,
      lesson: 'transformer-architecture',
      op: 'embed',
    });
    add({
      id: `${side}-position`,
      label: c.positions === 'learned' ? 'Learned positions' : 'Sinusoidal positions',
      what:
        c.positions === 'learned'
          ? `Adds a learned vector for each position, from a table of ${c.maxLength} rows.`
          : 'Adds fixed sine and cosine values that depend on the position. Nothing is learned.',
      input: x,
      output: x,
      mask: 'None.',
      params: counts.positionEmbedding,
      lesson: 'positional-encoding',
      op: 'embed',
    });

    const norm = (id: string, before: string): void => {
      add({
        id,
        label: 'LayerNorm',
        what: pre
          ? `Pre-norm: normalizes each position before ${before} reads it.`
          : `Post-norm: normalizes each position after ${before} has been added to the stream.`,
        input: x,
        output: x,
        mask: 'None. Each position is normalized on its own.',
        params: perBlockNorm,
        lesson: 'layer-normalization',
        op: 'blocks',
      });
    };
    const residual = (id: string): void => {
      add({
        id,
        label: 'Add residual',
        what: 'Adds the sublayer output to the stream that skipped around it.',
        input: `two tensors of shape ${x}`,
        output: x,
        mask: 'None.',
        params: 0,
        lesson: 'transformer-block',
        op: 'blocks',
      });
    };

    norm(`${side}-norm1`, 'self-attention');
    add({
      id: `${side}-attention`,
      label: enc ? 'Self-attention' : 'Masked self-attention',
      what: `${c.heads} heads of width ${d / c.heads}. Queries, keys and values all come from this stack.`,
      input: x,
      output: `${x}, with weights ${shape(c.heads, n, n)}`,
      mask: selfMask,
      params: enc ? counts.encoderSelfAttention : counts.decoderSelfAttention,
      lesson: 'multi-head-attention',
      op: 'blocks',
    });
    residual(`${side}-add1`);

    if (!enc && c.mode === 'encoder-decoder') {
      norm('cross-norm', 'cross-attention');
      add({
        id: 'cross-attention',
        label: 'Cross-attention',
        what: 'Queries come from the decoder; keys and values come from the encoder output.',
        input: `queries from ${x}, keys and values from ${shape(sourceLength, d)}`,
        output: `${x}, with weights ${shape(c.heads, n, sourceLength)}`,
        mask: 'No causal mask: the whole source sequence is visible. Source padding is hidden.',
        params: counts.crossAttention,
        lesson: 'attention',
        op: 'blocks',
      });
      residual('cross-add');
    }

    norm(`${side}-norm2`, 'the feed-forward network');
    add({
      id: `${side}-ffn`,
      label: 'Feed-forward',
      what:
        c.ffn === 'swiglu'
          ? `SwiGLU with hidden width ${c.dff}, applied to each position separately.`
          : `Widens to ${c.dff}, applies ${c.ffn === 'gelu' ? 'GELU' : 'ReLU'} and returns to ${d}, one position at a time.`,
      input: x,
      output: x,
      mask: 'None. Positions do not interact here.',
      params: enc ? counts.encoderFeedForward : counts.decoderFeedForward,
      lesson: 'feed-forward-networks',
      op: 'blocks',
    });
    residual(`${side}-add2`);

    if (pre)
      add({
        id: `${side}-final`,
        label: 'Final LayerNorm',
        what: `${who} stacks that normalize inside the branches need one more LayerNorm at the top.`,
        input: x,
        output: x,
        mask: 'None.',
        params: 2 * d,
        lesson: 'layer-normalization',
        op: 'blocks',
      });
  }

  const n = c.mode === 'encoder' ? sourceLength : targetLength;
  add({
    id: 'projection',
    label: 'Output projection',
    what: `Turns each position into one score per vocabulary entry. ${
      c.tieWeights
        ? 'It reuses the embedding table, so it adds no weights.'
        : 'It has its own weights.'
    }${c.mode === 'encoder' ? ' Encoder models put a task-specific head here; a word predictor is one example.' : ''}`,
    input: shape(n, d),
    output: shape(n, c.vocabSize),
    mask: 'None.',
    params: counts.outputProjection,
    lesson: 'transformer-architecture',
    op: 'logits',
  });
  add({
    id: 'softmax',
    label: 'Softmax',
    what: 'Turns each row of scores into probabilities that sum to 1.',
    input: shape(n, c.vocabSize),
    output: shape(n, c.vocabSize),
    mask: 'None.',
    params: 0,
    lesson: 'softmax',
    op: 'softmax',
  });
  return new Map(parts.map((p) => [p.id, p]));
}

export const COUNT_LABELS: [keyof ParameterCounts, string][] = [
  ['tokenEmbedding', 'Token embedding'],
  ['positionEmbedding', 'Position table'],
  ['encoderSelfAttention', 'Encoder self-attention'],
  ['encoderFeedForward', 'Encoder feed-forward'],
  ['encoderNorms', 'Encoder LayerNorms'],
  ['decoderSelfAttention', 'Decoder self-attention'],
  ['crossAttention', 'Cross-attention'],
  ['decoderFeedForward', 'Decoder feed-forward'],
  ['decoderNorms', 'Decoder LayerNorms'],
  ['outputProjection', 'Output projection'],
];
