import type { Role } from '@/content/types';

/** Reads a {...} group starting at the opening brace and returns its content and the index after it. */
function readGroup(s: string, open: number): [string, number] {
  if (s[open] !== '{') throw new Error(`Expected "{" at position ${open} in: ${s}`);
  let depth = 0;
  for (let i = open; i < s.length; i++) {
    if (s[i] === '\\') i++;
    else if (s[i] === '{') depth++;
    else if (s[i] === '}' && --depth === 0) return [s.slice(open + 1, i), i + 1];
  }
  throw new Error(`Unbalanced braces in: ${s}`);
}

function mapSyms(latex: string, f: (id: string, body: string) => string): string {
  const start = latex.indexOf('\\sym{');
  if (start === -1) return latex;
  const [id, afterId] = readGroup(latex, start + 4);
  const [body, afterBody] = readGroup(latex, afterId);
  return latex.slice(0, start) + f(id, mapSyms(body, f)) + mapSyms(latex.slice(afterBody), f);
}

/** \sym{id}{tex} becomes a selectable span in the symbol's role colour. */
export const expandSyms = (latex: string, roleOf: (id: string) => Role | undefined) =>
  mapSyms(latex, (id, body) => {
    const role = roleOf(id);
    const inner = role ? `\\htmlClass{role-${role}}{${body}}` : body;
    return `\\htmlData{symbol=${id}}{${inner}}`;
  });

/** Standard LaTeX without the \sym markers, for copying. */
export const stripSyms = (latex: string) => mapSyms(latex, (_, body) => body);

export function symIds(latex: string): string[] {
  const ids: string[] = [];
  mapSyms(latex, (id, body) => {
    ids.push(id);
    return body;
  });
  return ids;
}
