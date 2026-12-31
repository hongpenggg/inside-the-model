/**
 * Lab configuration schemas. A lab's configuration is plain JSON, so it can be put in a link, saved,
 * exported and restored. Everything read back in goes through parse().
 */
export interface Field<T> {
  default: T;
  /** Returns the value if valid, otherwise undefined. */
  parse(value: unknown): T | undefined;
  min?: number;
  max?: number;
}

const inRange = (v: unknown, min: number, max: number): v is number =>
  typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max;

export function num(
  def: number,
  { min, max, integer = false }: { min: number; max: number; integer?: boolean },
): Field<number> {
  return {
    default: def,
    min,
    max,
    parse: (v) => (inRange(v, min, max) && (!integer || Number.isInteger(v)) ? v : undefined),
  };
}

export const seed = (def = 42) => num(def, { min: 0, max: 999_999, integer: true });

export function bool(def: boolean): Field<boolean> {
  return { default: def, parse: (v) => (typeof v === 'boolean' ? v : undefined) };
}

export function choice<const T extends string>(options: readonly T[], def: NoInfer<T>): Field<T> {
  return { default: def, parse: (v) => options.find((o) => o === v) };
}

export function text(def: string, maxLength = 200): Field<string> {
  return {
    default: def,
    parse: (v) => (typeof v === 'string' && v.length <= maxLength ? v : undefined),
  };
}

export function vec(
  def: number[],
  o: { min: number; max: number; minLength?: number; maxLength?: number },
): Field<number[]> {
  const lo = o.minLength ?? def.length;
  const hi = o.maxLength ?? def.length;
  return {
    default: def,
    min: o.min,
    max: o.max,
    parse: (v) =>
      Array.isArray(v) &&
      v.length >= lo &&
      v.length <= hi &&
      v.every((x) => inRange(x, o.min, o.max))
        ? (v as number[])
        : undefined,
  };
}

export function mat(
  def: number[][],
  o: { min: number; max: number; maxRows?: number; maxCols?: number },
): Field<number[][]> {
  const maxRows = o.maxRows ?? def.length;
  const maxCols = o.maxCols ?? def[0]?.length ?? 0;
  return {
    default: def,
    min: o.min,
    max: o.max,
    parse: (v) => {
      if (!Array.isArray(v) || v.length < 1 || v.length > maxRows) return undefined;
      const cols = Array.isArray(v[0]) ? v[0].length : 0;
      const ok =
        cols >= 1 &&
        cols <= maxCols &&
        v.every(
          (r) => Array.isArray(r) && r.length === cols && r.every((x) => inRange(x, o.min, o.max)),
        );
      return ok ? (v as number[][]) : undefined;
    },
  };
}

/** Escape hatch for structured values such as layer lists. */
export const custom = <T>(def: T, parse: (v: unknown) => T | undefined): Field<T> => ({
  default: def,
  parse,
});

export interface ConfigSchema<C> {
  fields: { [K in keyof C]: Field<C[K]> };
  defaults: C;
  /** Invalid or missing fields fall back to their defaults and are reported by name. */
  parse(value: unknown): { config: C; invalid: string[] };
}

export function defineConfig<C extends object>(fields: {
  [K in keyof C]: Field<C[K]>;
}): ConfigSchema<C> {
  const keys = Object.keys(fields) as (keyof C & string)[];
  const defaults = Object.fromEntries(keys.map((k) => [k, fields[k].default])) as C;
  return {
    fields,
    defaults,
    parse: (value) => {
      const source =
        typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : {};
      const invalid: string[] = [];
      const entries = keys.map((k) => {
        if (!Object.hasOwn(source, k)) return [k, fields[k].default];
        const parsed = fields[k].parse(source[k]);
        if (parsed === undefined) invalid.push(k);
        return [k, parsed ?? fields[k].default];
      });
      return { config: Object.fromEntries(entries) as C, invalid };
    },
  };
}

/** Only the fields that differ from the defaults, to keep links short. */
export function configDiff<C extends object>(schema: ConfigSchema<C>, config: C): Partial<C> {
  const keys = Object.keys(schema.defaults) as (keyof C)[];
  return Object.fromEntries(
    keys
      .filter((k) => JSON.stringify(config[k]) !== JSON.stringify(schema.defaults[k]))
      .map((k) => [k, config[k]]),
  ) as Partial<C>;
}

/** undefined when there is no parameter, null when it cannot be read. */
export function parseConfigParam(param: string | null): unknown {
  if (!param) return undefined;
  try {
    return JSON.parse(param);
  } catch {
    return null;
  }
}
