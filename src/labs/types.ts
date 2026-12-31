import type { ComponentType } from 'react';
import type { CodeSample, EquationDefinition } from '@/content/types';
import type { ConfigSchema } from '@/lib/config';

export interface LabProps<C> {
  config: C;
  /** Merge a change into the configuration. All controls go through this. */
  set: (patch: Partial<C>) => void;
}

export interface LabDefinition<C extends object> {
  /** Must match the file name: <id>.lab.tsx */
  id: string;
  title: string;
  summary: string;
  config: ConfigSchema<C>;
  Component: ComponentType<LabProps<C>>;
  presets?: { id: string; label: string; config: Partial<C> }[];
  equations: EquationDefinition[];
  code: CodeSample[];
  /** What this lab simplifies or leaves out, stated plainly. */
  simplifications?: string[];
  /** Short guidance shown in the Details tab. */
  notes?: string;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- labs have different config types
export type AnyLab = LabDefinition<any>;

export const defineLab = <C extends object>(lab: LabDefinition<C>): AnyLab => lab;
