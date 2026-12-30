import { useSyncExternalStore } from 'react';
import { create } from 'zustand';

/** Short, non-blocking messages, e.g. when saved data could not be read. */
export const useNotices = create<{
  notices: { id: number; text: string }[];
  notify: (text: string) => void;
  dismiss: (id: number) => void;
}>((set) => ({
  notices: [],
  notify: (text) =>
    set((s) =>
      s.notices.some((n) => n.text === text)
        ? s
        : { notices: [...s.notices, { id: Date.now() + s.notices.length, text }] },
    ),
  dismiss: (id) => set((s) => ({ notices: s.notices.filter((n) => n.id !== id) })),
}));
export const notify = (text: string) => useNotices.getState().notify(text);

const PREFIX = 'itm:';

interface StoredOptions<T> {
  key: string;
  version: number;
  fallback: T;
  /** Validate data of the current version. Return undefined if it is unusable. */
  parse(data: unknown): T | undefined;
  /** Convert data written by an older version into the current shape. */
  migrate?(data: unknown, fromVersion: number): unknown;
}

export interface Stored<T> {
  get(): T;
  set(update: T | ((prev: T) => T)): void;
  subscribe(listener: () => void): () => void;
}

export type ReadResult<T> = { value: T; status: 'ok' | 'empty' | 'corrupt' };

/** Pure decoding step, separate from localStorage so it can be tested directly. */
export function decodeStored<T>(raw: string | null, o: StoredOptions<T>): ReadResult<T> {
  if (raw === null) return { value: o.fallback, status: 'empty' };
  try {
    const envelope: unknown = JSON.parse(raw);
    if (
      typeof envelope === 'object' &&
      envelope !== null &&
      'v' in envelope &&
      'data' in envelope
    ) {
      const { v, data } = envelope;
      const current =
        v === o.version
          ? data
          : typeof v === 'number' && v < o.version
            ? o.migrate?.(data, v)
            : undefined;
      const value = o.parse(current);
      if (value !== undefined) return { value, status: 'ok' };
    }
  } catch {
    // Not JSON: treated as corrupt below.
  }
  return { value: o.fallback, status: 'corrupt' };
}

/** A versioned, validated value in localStorage that stays in sync across components and tabs. */
export function createStored<T>(o: StoredOptions<T>): Stored<T> {
  const storageKey = PREFIX + o.key;
  const listeners = new Set<() => void>();
  let cache: { value: T } | null = null;

  const read = (): T => {
    let raw: string | null = null;
    try {
      raw = localStorage.getItem(storageKey);
    } catch {
      return o.fallback; // Storage is blocked; the app still works without persistence.
    }
    const result = decodeStored(raw, o);
    if (result.status === 'corrupt') {
      notify('Some saved data could not be read, so the defaults are being used.');
    }
    return result.value;
  };
  const emit = () => listeners.forEach((l) => l());

  if (typeof window !== 'undefined') {
    window.addEventListener('storage', (e) => {
      if (e.key === storageKey || e.key === null) {
        cache = null;
        emit();
      }
    });
  }

  const get = () => (cache ??= { value: read() }).value;
  return {
    get,
    set: (update) => {
      const value = typeof update === 'function' ? (update as (p: T) => T)(get()) : update;
      cache = { value };
      try {
        localStorage.setItem(storageKey, JSON.stringify({ v: o.version, data: value }));
      } catch {
        notify('This browser is not allowing the site to save, so changes last until you leave.');
      }
      emit();
    },
    subscribe: (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
  };
}

export const useStored = <T>(s: Stored<T>): T => useSyncExternalStore(s.subscribe, s.get, s.get);
