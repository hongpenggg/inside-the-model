import { activationIds, getActivation } from '@/engine/activations';
import { fmt } from '@/lib/format';

export const activationOptions = activationIds.map((id) => ({
  value: id,
  label: getActivation(id).label,
}));

/** Two decimals, with negative numbers bracketed so a product reads unambiguously. */
export const bracket = (x: number) => (x < 0 ? `(${fmt(x, 2)})` : fmt(x, 2));

export const names = (prefix: string, n: number) =>
  Array.from({ length: n }, (_, i) => `${prefix}${i + 1}`);
