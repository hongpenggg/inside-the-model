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

/** Roughly how many characters wide an equation prints: commands count as one, markup as none. */
const printedLength = (latex: string) =>
  stripSyms(latex)
    .replace(/\\(left|right|operatorname|mathrm|mathbf|bar|hat|tilde|q?quad|[,;:!])/g, '')
    .replace(/\\[a-zA-Z]+/g, 'x')
    .replace(/[{}\s_^\\]/g, '').length;

/**
 * The equation panel is narrow. Statements separated by ", \quad" go on their own lines when together
 * they would not fit.
 */
export function stackClauses(latex: string, maxLength = 22): string {
  if (latex.includes('\\begin{') || printedLength(latex) <= maxLength) return latex;
  const clauses: string[] = [];
  let depth = 0;
  let from = 0;
  for (let i = 0; i < latex.length; i++) {
    const c = latex[i];
    if (c === '{' || c === '(') depth++;
    else if (c === '}' || c === ')') depth--;
    else if (c === ',' && depth === 0) {
      const gap = /^,\s*\\q?quad(?![a-zA-Z])\s*/.exec(latex.slice(i));
      if (gap) {
        clauses.push(latex.slice(from, i));
        from = i + gap[0].length;
        i = from - 1;
      }
    }
  }
  if (clauses.length === 0) return latex;
  clauses.push(latex.slice(from));
  return `\\begin{gathered}${clauses.join(' \\\\[0.5em] ')}\\end{gathered}`;
}
