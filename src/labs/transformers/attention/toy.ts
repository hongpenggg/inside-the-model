/**
 * Invented numbers for the attention labs: word vectors and projection matrices. Nothing here was
 * learned from data. All arithmetic on them happens in the engine.
 */
import { createRng, range } from '@/engine/core';

export const TOY_WIDTH = 4;
export const MIN_TOKENS = 3;
export const MAX_TOKENS = 6;
const MAX_WORD = 12;

/** A few words are written by hand so that related words get similar rows. */
const PRESET_WORDS: Record<string, number[]> = {
  the: [0.1, 0.1, 0.9, 0],
  a: [0.1, 0, 0.8, 0.1],
  cat: [1, 0.2, 0, 0.5],
  dog: [0.9, 0.3, 0, 0.4],
  sat: [0.1, 1, 0, 0.2],
  saw: [0.2, 0.9, 0.1, 0.1],
  it: [0.7, 0.1, 0.2, 0.4],
  was: [0, 0.5, 0.6, 0.1],
  tired: [0.3, 0.1, 0, 1],
  river: [-0.6, 0.1, 0.1, 0.8],
  money: [0.8, -0.5, 0.1, -0.3],
  bank: [0.2, -0.2, 0.2, 0.3],
  '<pad>': [0, 0, 0, 0],
};

const hash = (word: string) =>
  [...word].reduce((h, c) => Math.imul(h ^ c.codePointAt(0)!, 16777619) >>> 0, 2166136261);

/** The row for a word: your edit, else the preset, else numbers seeded by the word itself. */
export function embedWord(
  word: string,
  edits: Record<string, number[]> = {},
  width = TOY_WIDTH,
): number[] {
  const key = word.toLowerCase();
  if (width === TOY_WIDTH) {
    const known = Object.hasOwn(edits, key)
      ? edits[key]
      : Object.hasOwn(PRESET_WORDS, key)
        ? PRESET_WORDS[key]
        : undefined;
    if (known) return [...known];
  }
  const rng = createRng(hash(key));
  return range(width).map(() => Math.round(rng.uniform(-1, 1) * 10) / 10);
}

export function parseSentence(text: string): { tokens: string[]; error: string | null } {
  const tokens = text.split(/\s+/).filter(Boolean);
  const long = tokens.find((t) => t.length > MAX_WORD);
  const error =
    tokens.length < MIN_TOKENS || tokens.length > MAX_TOKENS
      ? `Use ${MIN_TOKENS} to ${MAX_TOKENS} words separated by spaces. This has ${tokens.length}.`
      : long
        ? `“${long}” is longer than ${MAX_WORD} characters.`
        : null;
  return { tokens, error };
}

/** [d_model, 4]. A key width of d_k uses the first d_k columns. */
const WQ = [
  [2, 0, 0, 0.5],
  [0, 1.5, 0.5, 0],
  [0.5, 0, 1, 0],
  [1, 0.5, 0, 1.5],
];
const WK = [
  [1.5, 0, 0.5, 0],
  [0, 1.5, 0, 0.5],
  [0, 0.5, 1, 0],
  [1, 0, 0, 1.5],
];
const WV = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
];
export function projections(dk: number) {
  const first = (w: number[][]) => w.map((row) => row.slice(0, dk));
  return { wq: first(WQ), wk: first(WK), wv: first(WV) };
}
