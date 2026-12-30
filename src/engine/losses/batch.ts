import { bceWithLogits } from './classification';
import { mse } from './regression';

/** What a training loop needs: the mean loss and its gradient for each network output. */
export interface LossAndGrad {
  value: number;
  gradOutput: number[];
}

/**
 * Mean squared error over every element. For a batch with several outputs per example, pass the
 * outputs flattened in row-major order; the mean is over all of them.
 */
export function mseLoss(outputs: readonly number[], targets: readonly number[]): LossAndGrad {
  const r = mse(outputs, targets);
  return { value: r.value, gradOutput: r.gradPredictions };
}

/** Binary cross entropy from logits, mean over every element. Targets lie between 0 and 1. */
export function bceWithLogitsLoss(
  logits: readonly number[],
  targets: readonly number[],
): LossAndGrad {
  const r = bceWithLogits(logits, targets);
  return { value: r.value, gradOutput: r.gradLogits };
}
