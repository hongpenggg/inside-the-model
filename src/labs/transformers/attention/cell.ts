import { fmt } from '@/lib/format';

/** Two fixed decimals in matrices, so a tiny value does not widen its column with an exponent. */
export const cellText = (v: number) => fmt(Number.isFinite(v) && Math.abs(v) < 0.005 ? 0 : v, 2);
