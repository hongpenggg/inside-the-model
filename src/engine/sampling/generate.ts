import { assert, at, range } from '../core';
import { nextTokenStats, STOP, type CountModel, type NextTokenStats } from './count-model';
import { draws, sampleLogits, type SampleTrace, type SamplingOptions } from './sample';

export interface GenerationStep {
  /** All tokens so far, including the opening full stop. */
  tokens: string[];
  /** The last `window` of them: everything the model is allowed to see. */
  context: string[];
  stats: NextTokenStats;
  sample: SampleTrace;
  /** The token appended by this step. */
  token: string;
}

/**
 * Autoregressive generation: predict a distribution from the context, pick one token, append it, repeat.
 * Step i uses the i-th number of the seeded stream, so a run can be repeated exactly.
 */
export function generate(
  model: CountModel,
  prompt: readonly string[],
  options: SamplingOptions & { steps: number; window: number; seed: number },
): GenerationStep[] {
  const { steps, window, seed } = options;
  assert(Number.isInteger(window) && window >= 1, 'The context window must hold at least 1 token.');
  const u = draws(seed, steps);
  let tokens = [STOP, ...prompt];
  return range(steps).map((i) => {
    const context = tokens.slice(-window);
    const stats = nextTokenStats(model, context);
    const sample = sampleLogits(stats.logits, options, at(u, i));
    const token = at(model.vocab, sample.chosen);
    const step = { tokens, context, stats, sample, token };
    tokens = [...tokens, token];
    return step;
  });
}
