import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { labIds, loadLab } from '@/labs';
import { symIds, stripSyms } from '@/lib/latex';
import { parseCode } from '@/components/inspector/CodePanel';
import {
  concepts,
  getConcept,
  getTopic,
  learningPaths,
  lessonSlugs,
  loadLesson,
  playgrounds,
  topics,
} from '.';
import type { EquationDefinition } from './types';

const duplicates = (xs: string[]) => xs.filter((x, i) => xs.indexOf(x) !== i);
const missing = (xs: string[], exists: (s: string) => unknown) => xs.filter((s) => !exists(s));
const checkTex = (tex: string) =>
  katex.renderToString(tex, { throwOnError: true, strict: 'ignore', trust: true });
/** Every $...$ in lesson prose must be valid LaTeX. */
function checkProse(text = '') {
  for (const m of text.matchAll(/\$\$([\s\S]+?)\$\$|\$([^$]+)\$/g)) checkTex(m[1] ?? m[2] ?? '');
  for (const m of text.matchAll(/\]\((\/[^)]+)\)/g)) checkLink(m[1] ?? '');
}
function checkLink(href: string) {
  const [, section, slug = ''] = href.split(/[?#]/)[0]!.split('/');
  const path = href.split(/[?#]/)[0];
  if (section === 'learn' && slug) expect(lessonSlugs, href).toContain(slug);
  else if (section === 'concepts' && slug) expect(getConcept(slug), href).toBeDefined();
  else if (section === 'playground' && slug)
    expect(
      playgrounds.some((p) => p.path === path),
      href,
    ).toBe(true);
}
function checkEquation(eq: EquationDefinition) {
  checkTex(stripSyms(eq.latex));
  const ids = eq.symbols.map((s) => s.id);
  expect(
    missing(symIds(eq.latex), (s) => ids.includes(s)),
    `undefined symbols in ${eq.id}`,
  ).toEqual([]);
  expect(
    missing(ids, (s) => symIds(eq.latex).includes(s)),
    `unused symbols in ${eq.id}`,
  ).toEqual([]);
  eq.symbols.forEach((s) => {
    checkTex(s.latex);
    checkProse(s.meaning);
  });
  eq.steps?.forEach((s) => {
    checkTex(s.latex);
    checkProse(s.note);
  });
}

describe('catalog', () => {
  it('has unique slugs and resolvable references', () => {
    expect(duplicates(topics.map((t) => t.slug))).toEqual([]);
    expect(duplicates(concepts.map((c) => c.slug))).toEqual([]);
    for (const t of topics)
      expect(missing([...t.prerequisites, ...t.related], getTopic), t.slug).toEqual([]);
    for (const c of concepts) {
      expect(missing([...c.prerequisites, ...c.related], getConcept), c.slug).toEqual([]);
      expect(missing(c.topics, getTopic), c.slug).toEqual([]);
    }
    for (const p of learningPaths) expect(missing(p.topics, getTopic), p.slug).toEqual([]);
  });
  it('lists exactly the lessons that exist, and every topic has content', () => {
    expect(
      topics
        .filter((t) => t.minutes !== undefined)
        .map((t) => t.slug)
        .sort(),
    ).toEqual([...lessonSlugs].sort());
    for (const t of topics)
      expect(t.minutes !== undefined || t.playground !== undefined, t.slug).toBe(true);
  });
  it('has playgrounds that point at real labs, and topics that point at real playgrounds', () => {
    for (const p of playgrounds)
      expect(
        missing(
          p.labs.map((l) => l.id),
          (id) => labIds.includes(id),
        ),
        p.path,
      ).toEqual([]);
    for (const t of topics)
      if (t.playground) {
        const page = playgrounds.find((p) => p.path === t.playground?.path);
        expect(
          page?.labs.map((l) => l.id),
          t.slug,
        ).toContain(t.playground.labId);
      }
  });
  it.each([
    ['topics', topics.map((t) => [t.slug, t.prerequisites] as const)],
    ['concepts', concepts.map((c) => [c.slug, c.prerequisites] as const)],
  ])('has no prerequisite cycles among %s', (_, entries) => {
    const graph = new Map(entries);
    const state = new Map<string, 'open' | 'done'>();
    const visit = (s: string, trail: string[]): void => {
      if (state.get(s) === 'done') return;
      expect(state.get(s), `cycle: ${[...trail, s].join(' > ')}`).not.toBe('open');
      state.set(s, 'open');
      graph.get(s)?.forEach((p) => visit(p, [...trail, s]));
      state.set(s, 'done');
    };
    graph.forEach((_v, s) => visit(s, []));
  });
});

describe.each(lessonSlugs)('lesson %s', (slug) => {
  it('is well formed', async () => {
    const lesson = await loadLesson(slug)!;
    expect(lesson.slug).toBe(slug);
    expect(lesson.objectives.length).toBeGreaterThan(0);
    expect(lesson.checks.length).toBeGreaterThan(0);
    expect(duplicates([...lesson.sections.map((s) => s.id), 'check'])).toEqual([]);
    for (const s of lesson.sections) {
      [s.body, s.tryThis, s.advanced].forEach(checkProse);
      s.equations?.forEach(checkEquation);
      if (s.labId) {
        expect(labIds).toContain(s.labId);
        const lab = await loadLab(s.labId);
        expect(lab.config.parse(s.labConfig).invalid, `labConfig in ${s.id}`).toEqual([]);
        const unknown = missing(Object.keys(s.labConfig ?? {}), (k) => k in lab.config.fields);
        expect(unknown, `unknown labConfig keys in ${s.id}`).toEqual([]);
      }
    }
    for (const c of lesson.checks) {
      checkProse(c.question);
      checkProse(c.explanation);
      if (c.kind === 'choice') {
        expect(c.options[c.answer]).toBeDefined();
        c.options.forEach(checkProse);
      }
    }
    const topic = getTopic(slug);
    if (topic && ['Transformers', 'State-space models', 'Comparison'].includes(topic.category)) {
      expect(lesson.references?.length, 'architecture lessons need sources').toBeGreaterThan(0);
      expect(lesson.lastReviewed).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    }
  });
});

describe.each(labIds)('lab %s', (id) => {
  it('is well formed', async () => {
    const lab = await loadLab(id);
    expect(lab.id).toBe(id);
    expect(lab.config.parse(lab.config.defaults).invalid, 'defaults are valid').toEqual([]);
    for (const p of lab.presets ?? [])
      expect(lab.config.parse(p.config).invalid, `preset ${p.id}`).toEqual([]);
    lab.equations.forEach(checkEquation);
    checkProse(lab.notes);
    expect(lab.code.length).toBeGreaterThan(0);
    // An operation linked from an equation must exist in at least one code sample.
    const codeOps = new Set(lab.code.flatMap((c) => parseCode(c.code).map((l) => l.op)));
    const eqOps = lab.equations
      .flatMap((e) => e.symbols.map((s) => s.operationId))
      .filter((o) => o !== undefined);
    expect(
      missing(eqOps, (o) => codeOps.has(o)),
      'operations with no code line',
    ).toEqual([]);
  });
});
