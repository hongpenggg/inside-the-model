import { assert, at, range, sum } from '../core';

/**
 * A toy next-token model that is nothing but counting: how often did each token follow the last one or
 * two tokens in a small corpus. It is deterministic and it is not a trained neural language model.
 */
export const TOY_CORPUS: readonly string[] = [
  'the cat sat on the mat .',
  'the cat chased the mouse .',
  'the dog sat on the rug .',
  'the dog chased the cat .',
  'a mouse ran under the mat .',
  'a cat ran to the dog .',
  'the mouse sat under the rug .',
  'a dog slept on the mat .',
];

/** The full stop. It ends a sentence and is the context from which the next sentence starts. */
export const STOP = '.';

export const tokenize = (text: string): string[] =>
  text.toLowerCase().replaceAll('.', ' . ').split(/\s+/).filter(Boolean);

export interface CountModel {
  /** 2 looks at one previous token (bigram), 3 at two (trigram). */
  order: 2 | 3;
  /** Added to every count before normalising, so no token has probability 0. */
  k: number;
  vocab: string[];
  /** Next-token counts by history, for every history length from 0 to order - 1. */
  counts: Map<string, number[]>;
}

const key = (history: readonly string[]) => history.join(' ');

/** Counts over the corpus read as one stream that starts with a full stop. */
export function trainCountModel(
  sentences: readonly string[],
  { order = 3, k = 0.1 }: { order?: 2 | 3; k?: number } = {},
): CountModel {
  assert(k > 0, `The smoothing constant must be greater than 0 (got ${k}).`);
  const stream = [STOP, ...sentences.flatMap(tokenize)];
  const vocab = [...new Set(stream)];
  const counts = new Map<string, number[]>();
  stream.forEach((token, i) => {
    if (i === 0) return;
    for (let length = 0; length < order && length <= i; length++) {
      const h = key(stream.slice(i - length, i));
      const row = counts.get(h) ?? vocab.map(() => 0);
      const j = vocab.indexOf(token);
      row[j] = at(row, j) + 1;
      counts.set(h, row);
    }
  });
  return { order, k, vocab, counts };
}

export interface NextTokenStats {
  /** The tokens the prediction actually depends on: at most order - 1, taken from the end. */
  history: string[];
  counts: number[];
  total: number;
  probabilities: number[];
  /** Natural logarithms of the smoothed probabilities. */
  logits: number[];
}

/** (count + k) / (total + k V). A history that never occurred gives a uniform distribution. */
export function nextTokenStats(model: CountModel, context: readonly string[]): NextTokenStats {
  const unknown = context.filter((t) => !model.vocab.includes(t));
  assert(
    unknown.length === 0,
    `"${unknown[0]}" is not in the vocabulary. The model only knows: ${model.vocab.join(' ')}`,
  );
  const length = Math.min(model.order - 1, context.length);
  const history = context.slice(context.length - length);
  const counts = model.counts.get(key(history)) ?? range(model.vocab.length).map(() => 0);
  const total = sum(counts);
  const probabilities = counts.map((c) => (c + model.k) / (total + model.k * model.vocab.length));
  return { history, counts, total, probabilities, logits: probabilities.map(Math.log) };
}
