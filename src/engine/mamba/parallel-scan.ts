/**
 * Why a selective scan can be computed in parallel. One step for one state component is the affine
 * map h → a h + b, with a = Ā_t and b = B̄_t u_t. Composing affine maps gives another affine map, and
 * composition is associative, so the maps can be combined in a tree in any grouping.
 *
 * This is the Kogge-Stone scheme, chosen because it is easy to draw. It does more compositions in
 * total than the work-efficient Blelloch scan. Neither is Mamba's published CUDA kernel.
 */
import { assert, at, range } from '../core';
import type { ScanTrace } from './selective-scan';

export interface Affine {
  a: number;
  b: number;
}

/** The map "first `earlier`, then `later`": (a₂, b₂) ∘ (a₁, b₁) = (a₂a₁, a₂b₁ + b₂). */
export const composeAffine = (later: Affine, earlier: Affine): Affine => ({
  a: later.a * earlier.a,
  b: later.a * earlier.b + later.b,
});

export interface Segment extends Affine {
  /** The map covers positions from..to, inclusive, counted from 0. */
  from: number;
  to: number;
  /** True if this entry was composed at this level. */
  combined: boolean;
}

export interface ParallelScanTrace {
  /** levels[0] holds the single steps. In the last level every entry starts at position 0. */
  levels: Segment[][];
  /** The state after each position. */
  states: number[];
  /** Rounds of work that must follow one another: ceil(log2 L). */
  depth: number;
  compositions: number;
}

export function parallelScan(maps: readonly Affine[], h0 = 0): ParallelScanTrace {
  assert(maps.length > 0, 'The scan needs at least one step.');
  const levels: Segment[][] = [maps.map((m, i) => ({ ...m, from: i, to: i, combined: false }))];
  let compositions = 0;
  for (let offset = 1; offset < maps.length; offset *= 2) {
    const prev = at(levels, levels.length - 1);
    levels.push(
      prev.map((later, i) => {
        if (i < offset) return { ...later, combined: false };
        const earlier = at(prev, i - offset);
        compositions++;
        return {
          ...composeAffine(later, earlier),
          from: earlier.from,
          to: later.to,
          combined: true,
        };
      }),
    );
  }
  const states = at(levels, levels.length - 1).map((s) => s.a * h0 + s.b);
  return { levels, states, depth: levels.length - 1, compositions };
}

/** The affine maps of one state component (channel d, component n) of a scan. */
export function scanAffineMaps(trace: ScanTrace, channel: number, component: number): Affine[] {
  return range(trace.steps.length).map((t) => {
    const step = at(trace.steps, t);
    return {
      a: at(at(step.Abar, channel), component),
      b: at(at(step.written, channel), component),
    };
  });
}
