import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react';

export function useMediaQuery(query: string): boolean {
  const subscribe = useCallback(
    (l: () => void) => {
      const m = window.matchMedia?.(query);
      m?.addEventListener('change', l);
      return () => m?.removeEventListener('change', l);
    },
    [query],
  );
  return useSyncExternalStore(
    subscribe,
    () => window.matchMedia?.(query).matches ?? false,
    () => false,
  );
}
export const useReducedMotion = () => useMediaQuery('(prefers-reduced-motion: reduce)');

/** Measured width of an element, for charts that draw at true pixel size. */
export function useWidth<E extends HTMLElement>(fallback = 640) {
  const ref = useRef<E>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.max(1, Math.round(entry.contentRect.width)));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

/** Calls fn every ms while active. Stops while the tab is hidden, so nothing runs unseen. */
export function useTicker(fn: () => void, ms: number, active: boolean) {
  const latest = useRef(fn);
  useEffect(() => {
    latest.current = fn;
  });
  useEffect(() => {
    if (!active) return;
    let timer: ReturnType<typeof setInterval> | undefined;
    const sync = () => {
      clearInterval(timer);
      timer = document.hidden ? undefined : setInterval(() => latest.current(), ms);
    };
    sync();
    document.addEventListener('visibilitychange', sync);
    return () => {
      clearInterval(timer);
      document.removeEventListener('visibilitychange', sync);
    };
  }, [ms, active]);
}

export interface Playback {
  /** Current step, 0..length-1. */
  index: number;
  length: number;
  playing: boolean;
  speed: number;
  atEnd: boolean;
  play(): void;
  pause(): void;
  next(): void;
  previous(): void;
  reset(): void;
  seek(index: number): void;
  setSpeed(speed: number): void;
}

/**
 * Steps through a precomputed trace. The index is clamped when the trace gets shorter. Pressing play
 * at the end starts again from the beginning.
 */
export function usePlayback(length: number, { stepMs = 900, initial = 0 } = {}): Playback {
  const [raw, setRaw] = useState(initial);
  const [wantsPlay, setWantsPlay] = useState(false);
  const [speed, setSpeed] = useState(1);
  const last = Math.max(0, length - 1);
  const index = Math.min(raw, last);
  const atEnd = index >= last;
  const playing = wantsPlay && !atEnd;
  useTicker(
    () => {
      const next = Math.min(index + 1, last);
      setRaw(next);
      // Finished, so a trace that later gets longer does not start playing by itself.
      if (next === last) setWantsPlay(false);
    },
    stepMs / speed,
    playing,
  );
  const go = (i: number) => {
    setWantsPlay(false);
    setRaw(Math.min(last, Math.max(0, i)));
  };
  return {
    index,
    length,
    playing,
    speed,
    atEnd,
    play: () => {
      if (atEnd) setRaw(0);
      setWantsPlay(true);
    },
    pause: () => setWantsPlay(false),
    next: () => go(index + 1),
    previous: () => go(index - 1),
    reset: () => go(0),
    seek: go,
    setSpeed,
  };
}
