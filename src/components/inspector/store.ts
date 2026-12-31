import { createContext, useContext, useEffect } from 'react';
import { createStore, useStore, type StoreApi } from 'zustand';
import type { Role } from '@/content/types';

export interface NamedTensor {
  id: string;
  name: string;
  shape: readonly number[];
  /** Meaning of each axis, same length as shape, e.g. ['query token', 'key token']. */
  axes: readonly string[];
  /** Row-major values. */
  data: readonly number[];
  role?: Role;
  operationId?: string;
  /** How it was produced, including any broadcasting or change of shape. */
  note?: string;
  rowLabels?: readonly string[];
  colLabels?: readonly string[];
}

/** The one place that holds what is selected and what the lab last computed, for all four views. */
export interface InspectorState {
  activeOp: string | null;
  symbolId: string | null;
  /** Current values by symbol id, already formatted. */
  symbols: Record<string, string>;
  tensors: NamedTensor[];
  setActiveOp(id: string | null): void;
  /** Selecting also highlights the symbol's operation; passing null clears both. */
  selectSymbol(id: string | null, operationId?: string): void;
  publish(p: { symbols?: Record<string, string>; tensors?: NamedTensor[] }): void;
}

export type InspectorStore = StoreApi<InspectorState>;

export const createInspectorStore = (): InspectorStore =>
  createStore((set) => ({
    activeOp: null,
    symbolId: null,
    symbols: {},
    tensors: [],
    setActiveOp: (activeOp) => set({ activeOp }),
    selectSymbol: (symbolId, operationId) =>
      set(operationId ? { symbolId, activeOp: symbolId && operationId } : { symbolId }),
    publish: (p) => set({ symbols: p.symbols ?? {}, tensors: p.tensors ?? [] }),
  }));

const fallback = createInspectorStore();
export const InspectorContext = createContext<InspectorStore>(fallback);

export const useInspector = <T>(selector: (s: InspectorState) => T): T =>
  useStore(useContext(InspectorContext), selector);

/** The operation highlighted across views, and its setter. */
export const useActiveOp = () =>
  [useInspector((s) => s.activeOp), useInspector((s) => s.setActiveOp)] as const;

/**
 * Sends the lab's current numbers to the inspector. Build the argument with useMemo from the engine's
 * result, so the inspector always shows the same values as the visualization.
 */
export function usePublish(p: { symbols?: Record<string, string>; tensors?: NamedTensor[] }) {
  const publish = useInspector((s) => s.publish);
  useEffect(() => publish(p), [p, publish]);
}
