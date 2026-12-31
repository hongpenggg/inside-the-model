import { describe, expect, it } from 'vitest';
import { configDiff, defineConfig, mat, num, parseConfigParam, choice } from './config';
import { fmt, fmtCell } from './format';
import { expandSyms, stackClauses, stripSyms, symIds } from './latex';
import { extent, linearScale, ticks } from './scale';
import { decodeStored } from './storage';

describe('defineConfig', () => {
  const schema = defineConfig({
    lr: num(0.1, { min: 0, max: 1 }),
    mode: choice(['a', 'b'], 'a'),
    W: mat([[1, 0]], { min: -5, max: 5 }),
  });
  it('accepts valid values and falls back field by field', () => {
    expect(schema.parse({ lr: 0.5, mode: 'z', W: [[9, 0]], extra: 1 })).toEqual({
      config: { lr: 0.5, mode: 'a', W: [[1, 0]] },
      invalid: ['mode', 'W'],
    });
  });
  it('survives junk', () => {
    for (const junk of [null, 'x', 3, [], undefined])
      expect(schema.parse(junk).config).toEqual(schema.defaults);
    expect(schema.parse({ lr: NaN }).invalid).toEqual(['lr']);
    // null marks an unreadable link, so the page can say so; undefined means there was none.
    expect(parseConfigParam('{bad')).toBeNull();
    expect(parseConfigParam(null)).toBeUndefined();
  });
  it('round-trips through the diff used in links', () => {
    const config = { ...schema.defaults, lr: 0.3 };
    expect(configDiff(schema, config)).toEqual({ lr: 0.3 });
    expect(schema.parse(configDiff(schema, config)).config).toEqual(config);
  });
});

describe('decodeStored', () => {
  const o = {
    key: 'k',
    version: 2,
    fallback: 0,
    parse: (d: unknown) => (typeof d === 'number' ? d : undefined),
    migrate: (d: unknown, from: number) => (from === 1 ? Number(d) : undefined),
  };
  it('reads the current version and migrates an older one', () => {
    expect(decodeStored('{"v":2,"data":5}', o)).toEqual({ value: 5, status: 'ok' });
    expect(decodeStored('{"v":1,"data":"7"}', o)).toEqual({ value: 7, status: 'ok' });
  });
  it('falls back for missing, corrupt, invalid or newer data', () => {
    expect(decodeStored(null, o).status).toBe('empty');
    for (const raw of ['{oops', 'null', '{"v":2,"data":"x"}', '{"v":3,"data":1}'])
      expect(decodeStored(raw, o)).toEqual({ value: 0, status: 'corrupt' });
  });
});

describe('latex symbols', () => {
  it('expands nested markers and strips them for copying', () => {
    const src = '\\frac{\\sym{a}{x_{\\sym{i}{i}}}}{2}';
    expect(symIds(src).sort()).toEqual(['a', 'i']);
    expect(stripSyms(src)).toBe('\\frac{x_{i}}{2}');
    expect(expandSyms('\\sym{a}{x}', () => 'param')).toBe(
      '\\htmlData{symbol=a}{\\htmlClass{role-param}{x}}',
    );
  });
});

describe('stackClauses', () => {
  it('puts statements on their own lines only when they are long', () => {
    expect(stackClauses('a = b, \\quad c = d')).toBe('a = b, \\quad c = d');
    expect(
      stackClauses('f(x, y) = \\frac{a, \\quad b}{c} + ddddddd, \\qquad g(x) = eeeeeeee'),
    ).toBe(
      '\\begin{gathered}f(x, y) = \\frac{a, \\quad b}{c} + ddddddd \\\\[0.5em] g(x) = eeeeeeee\\end{gathered}',
    );
  });
});

describe('scales and formatting', () => {
  it('maps, inverts and picks round ticks', () => {
    const s = linearScale([0, 10], [100, 0]);
    expect(s(5)).toBe(50);
    expect(s.invert(50)).toBe(5);
    expect(ticks([0, 1], 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(extent([1, NaN, 3])).toEqual([1, 3]);
  });
  it('formats edge values readably', () => {
    expect(fmt(-1.5, 1)).toBe('−1.5');
    expect(fmt(NaN)).toBe('undefined');
    expect(fmt(-Infinity)).toBe('−∞');
    expect(fmt(0.00001)).toBe('1.00e−5');
    expect(fmt(-0)).toBe('0.000');
    expect(fmtCell(-0.001, 2)).toBe('≈0');
    expect(fmtCell(0, 2)).toBe('0.00');
  });
});
