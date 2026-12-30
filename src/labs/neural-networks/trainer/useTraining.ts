import { useEffect, useRef, useState } from 'react';
import {
  createTrainer,
  trainEpoch,
  type Dataset,
  type TrainerConfig,
  type TrainerState,
} from '@/engine/training';
import type { Mlp } from '@/engine/neural-network';
import { useReducedMotion } from '@/lib/hooks';

export const MAX_EPOCHS = 2000;
/** Few enough that the boundary visibly moves, and a budget so a slow device still responds. */
const EPOCHS_PER_FRAME = 2;
const FRAME_BUDGET_MS = 8;
/** Redrawing costs more than training, so the picture updates at most about 15 times a second. */
const DRAW_MS = 66;
/** With reduced motion, training runs as fast but the picture changes this seldom. */
const CALM_MS = 700;

/** Changing any of these starts again. The learning rate, batch size and weight decay may change mid-run. */
export const runKey = ({ data, hidden, activation, optimizer, seed }: TrainerConfig) =>
  JSON.stringify([data, hidden, activation, optimizer, seed]);

interface Run {
  key: string;
  /** Changes on every restart, so a finishing animation frame cannot overwrite the new run. */
  id: number;
  state: TrainerState;
  running: boolean;
  /** Set when a change of settings threw away some training. */
  restarted: boolean;
}

export function useTraining(config: TrainerConfig, data: Dataset) {
  const key = runKey(config);
  const fresh = (id: number, restarted: boolean, mlp?: Mlp): Run => ({
    key,
    id,
    state: createTrainer(config, data, mlp),
    running: false,
    restarted,
  });
  const [run, setRun] = useState<Run>(() => fresh(0, false));
  // Adjusted during render, so the old network is never shown with the new data.
  let current = run;
  if (run.key !== key) {
    current = fresh(run.id + 1, run.restarted || run.state.epoch > 0);
    setRun(current);
  }

  const latest = useRef({ config, data });
  useEffect(() => {
    latest.current = { config, data };
  });
  const reduced = useReducedMotion();
  const { id, running } = current;
  const start = useRef(current.state);
  useEffect(() => {
    start.current = current.state;
  });

  useEffect(() => {
    if (!running) return;
    let state = start.current;
    let frame = 0;
    let shown = performance.now();
    const commit = (stop: boolean) =>
      setRun((r) =>
        r.id === id && state.epoch >= r.state.epoch
          ? { ...r, state, running: r.running && !stop, restarted: false }
          : r,
      );
    const tick = () => {
      const began = performance.now();
      let done = false;
      for (let e = 0; e < EPOCHS_PER_FRAME && !done; e++) {
        state = trainEpoch(state, latest.current.data, latest.current.config);
        done = state.status !== 'ok' || state.epoch >= MAX_EPOCHS;
        if (performance.now() - began > FRAME_BUDGET_MS) break;
      }
      if (done || began - shown >= (reduced ? CALM_MS : DRAW_MS)) {
        shown = began;
        commit(done);
      }
      if (!done) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    const onHide = () => {
      if (document.hidden) setRun((r) => ({ ...r, running: false }));
    };
    document.addEventListener('visibilitychange', onHide);
    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener('visibilitychange', onHide);
      commit(false);
    };
  }, [running, id, reduced]);

  return {
    state: current.state,
    running,
    restarted: current.restarted,
    play: () => setRun((r) => ({ ...r, running: true })),
    pause: () => setRun((r) => ({ ...r, running: false })),
    step: () =>
      setRun((r) => ({
        ...r,
        state: r.state.epoch < MAX_EPOCHS ? trainEpoch(r.state, data, config) : r.state,
        restarted: false,
      })),
    reset: () => setRun((r) => fresh(r.id + 1, false)),
    /** Starts a run for another configuration from given weights, e.g. after an import. */
    load: (next: TrainerConfig, nextData: Dataset, mlp?: Mlp) =>
      setRun((r) => ({
        key: runKey(next),
        id: r.id + 1,
        state: createTrainer(next, nextData, mlp),
        running: false,
        restarted: false,
      })),
  };
}
