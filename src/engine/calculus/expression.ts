/**
 * A small expression language in one variable, x. It is parsed by hand into a tree: user text is never
 * passed to eval or Function.
 */
import { EngineError, assert } from '../core/validation';

export const FUNCTION_NAMES = ['sin', 'cos', 'tan', 'exp', 'ln', 'sqrt', 'tanh', 'abs'] as const;
export type FunctionName = (typeof FUNCTION_NAMES)[number];

export type Node =
  | { kind: 'num'; value: number }
  | { kind: 'const'; name: 'pi' | 'e' }
  | { kind: 'x' }
  | { kind: 'neg'; arg: Node }
  | { kind: 'add' | 'sub' | 'mul' | 'div' | 'pow'; left: Node; right: Node }
  /** `sign` cannot be typed; it appears when abs is differentiated. */
  | { kind: 'call'; fn: FunctionName | 'sign'; arg: Node };

type BinaryKind = 'add' | 'sub' | 'mul' | 'div' | 'pow';

interface Token {
  type: 'num' | 'name' | 'symbol' | 'end';
  text: string;
  /** 1-based character position. */
  at: number;
}

const MAX_LENGTH = 200;

function tokenise(source: string): Token[] {
  const tokens: Token[] = [];
  const pattern =
    /(\s+)|((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|([A-Za-z]+)|(\*\*|[-+*/^()])|(.)/gu;
  for (const m of source.replaceAll('\u2212', '-').matchAll(pattern)) {
    const [, space, num, name, symbol, other] = m;
    const at = m.index + 1;
    if (space) continue;
    if (num) tokens.push({ type: 'num', text: num, at });
    else if (name) tokens.push({ type: 'name', text: name.toLowerCase(), at });
    else if (symbol) tokens.push({ type: 'symbol', text: symbol === '**' ? '^' : symbol, at });
    else throw new EngineError(`Unexpected character "${other}" at position ${at}.`);
  }
  tokens.push({ type: 'end', text: '', at: source.length + 1 });
  return tokens;
}

const describe = (t: Token) =>
  t.type === 'end' ? 'the end of the expression' : `"${t.text}" at position ${t.at}`;

export function parseExpression(source: string): Node {
  assert(source.trim() !== '', 'Type an expression in x, for example x^2 + 1.');
  assert(source.length <= MAX_LENGTH, `Use at most ${MAX_LENGTH} characters.`);
  const tokens = tokenise(source);
  let i = 0;
  const peek = () => tokens[i] ?? { type: 'end' as const, text: '', at: source.length + 1 };
  const take = () => {
    const t = peek();
    i++;
    return t;
  };
  const is = (text: string) => peek().type === 'symbol' && peek().text === text;

  const expectClose = (open: Token) => {
    if (!is(')'))
      throw new EngineError(
        `Expected ")" to close the "(" at position ${open.at}, but found ${describe(peek())}.`,
      );
    take();
  };

  function sum(): Node {
    let left = product();
    while (is('+') || is('-')) {
      const kind = take().text === '+' ? 'add' : 'sub';
      left = { kind, left, right: product() };
    }
    return left;
  }
  function product(): Node {
    let left = unary();
    while (is('*') || is('/')) {
      const kind = take().text === '*' ? 'mul' : 'div';
      left = { kind, left, right: unary() };
    }
    return left;
  }
  /** Binds less tightly than ^, so -x^2 means -(x^2). */
  function unary(): Node {
    if (is('-')) {
      take();
      return { kind: 'neg', arg: unary() };
    }
    if (is('+')) {
      take();
      return unary();
    }
    return power();
  }
  /** Right associative: 2^3^2 is 2^(3^2). */
  function power(): Node {
    const base = atom();
    if (!is('^')) return base;
    take();
    return { kind: 'pow', left: base, right: unary() };
  }
  function atom(): Node {
    const t = take();
    if (t.type === 'num') {
      const value = Number(t.text);
      assert(Number.isFinite(value), `The number at position ${t.at} is too large.`);
      return { kind: 'num', value };
    }
    if (t.type === 'name') {
      if (t.text === 'x') return { kind: 'x' };
      if (t.text === 'pi' || t.text === 'e') return { kind: 'const', name: t.text };
      const fn = FUNCTION_NAMES.find((f) => f === t.text);
      if (!fn)
        throw new EngineError(
          `Unknown name "${t.text}" at position ${t.at}. Use x, pi, e or one of ${FUNCTION_NAMES.join(', ')}.`,
        );
      if (!is('('))
        throw new EngineError(`Expected "(" after ${fn}, but found ${describe(peek())}.`);
      const open = take();
      const arg = sum();
      expectClose(open);
      return { kind: 'call', fn, arg };
    }
    if (t.type === 'symbol' && t.text === '(') {
      const inner = sum();
      expectClose(t);
      return inner;
    }
    throw new EngineError(`Expected a number, x or "(", but found ${describe(t)}.`);
  }

  const tree = sum();
  const rest = peek();
  if (rest.type !== 'end') {
    const hint =
      rest.type === 'num' || rest.type === 'name' || rest.text === '('
        ? ' Write multiplication with *, for example 2*x.'
        : '';
    throw new EngineError(`Unexpected ${describe(rest)}.${hint}`);
  }
  return tree;
}

/** Value at x. NaN or an infinity where the expression is undefined. */
export function evaluate(node: Node, x: number): number {
  switch (node.kind) {
    case 'num':
      return node.value;
    case 'const':
      return node.name === 'pi' ? Math.PI : Math.E;
    case 'x':
      return x;
    case 'neg':
      return -evaluate(node.arg, x);
    case 'add':
      return evaluate(node.left, x) + evaluate(node.right, x);
    case 'sub':
      return evaluate(node.left, x) - evaluate(node.right, x);
    case 'mul':
      return evaluate(node.left, x) * evaluate(node.right, x);
    case 'div':
      return evaluate(node.left, x) / evaluate(node.right, x);
    case 'pow':
      return Math.pow(evaluate(node.left, x), evaluate(node.right, x));
    case 'call': {
      const u = evaluate(node.arg, x);
      return {
        sin: Math.sin,
        cos: Math.cos,
        tan: Math.tan,
        exp: Math.exp,
        ln: Math.log,
        sqrt: Math.sqrt,
        tanh: Math.tanh,
        abs: Math.abs,
        sign: Math.sign,
      }[node.fn](u);
    }
  }
}

const num = (value: number): Node => ({ kind: 'num', value });
const neg = (arg: Node): Node => ({ kind: 'neg', arg });
const bin = (kind: BinaryKind, left: Node, right: Node): Node => ({ kind, left, right });
const call = (fn: FunctionName | 'sign', arg: Node): Node => ({ kind: 'call', fn, arg });
const isNum = (n: Node): n is Extract<Node, { kind: 'num' }> => n.kind === 'num';
/** A separate check, because failing it does not mean the node is not a number. */
const isValue = (n: Node, value: number) => n.kind === 'num' && n.value === value;

function dependsOnX(n: Node): boolean {
  if (n.kind === 'x') return true;
  if (n.kind === 'num' || n.kind === 'const') return false;
  if (n.kind === 'neg' || n.kind === 'call') return dependsOnX(n.arg);
  return dependsOnX(n.left) || dependsOnX(n.right);
}

/** Removes the clutter differentiation leaves behind: 0 + u, 1 * u, u^1 and the like. */
export function simplify(n: Node): Node {
  if (n.kind === 'num' || n.kind === 'const' || n.kind === 'x') return n;
  if (n.kind === 'call') return call(n.fn, simplify(n.arg));
  if (n.kind === 'neg') {
    const a = simplify(n.arg);
    if (a.kind === 'neg') return a.arg;
    if (isValue(a, 0)) return a;
    if (a.kind === 'mul' && isNum(a.left)) return bin('mul', num(-a.left.value), a.right);
    return neg(a);
  }
  const a = simplify(n.left);
  const b = simplify(n.right);
  if (isNum(a) && isNum(b)) {
    const v = evaluate(bin(n.kind, a, b), 0);
    // Keep fractions such as 1/3 as written; fold only results that stay exact.
    if (Number.isInteger(v)) return num(v);
  }
  switch (n.kind) {
    case 'add':
      if (isValue(a, 0)) return b;
      if (isValue(b, 0)) return a;
      if (b.kind === 'neg') return bin('sub', a, b.arg);
      break;
    case 'sub':
      if (isValue(b, 0)) return a;
      if (isValue(a, 0)) return simplify(neg(b));
      if (b.kind === 'neg') return bin('add', a, b.arg);
      break;
    case 'mul':
      if (isValue(a, 0) || isValue(b, 0)) return num(0);
      if (isValue(a, 1)) return b;
      if (isValue(b, 1)) return a;
      if (isValue(a, -1)) return simplify(neg(b));
      if (isValue(b, -1)) return simplify(neg(a));
      if (a.kind === 'neg') return simplify(neg(bin('mul', a.arg, b)));
      if (b.kind === 'neg') return simplify(neg(bin('mul', a, b.arg)));
      // Numbers go in front, and neighbouring numbers are multiplied together.
      if (isNum(b)) return simplify(bin('mul', b, a));
      if (isNum(a) && b.kind === 'mul' && isNum(b.left))
        return simplify(bin('mul', num(a.value * b.left.value), b.right));
      if (!isNum(a) && b.kind === 'mul' && isNum(b.left))
        return simplify(bin('mul', b.left, bin('mul', a, b.right)));
      break;
    case 'div':
      if (isValue(a, 0) && !isValue(b, 0)) return num(0);
      if (isValue(b, 1)) return a;
      if (a.kind === 'neg') return neg(bin('div', a.arg, b));
      break;
    case 'pow':
      if (isValue(b, 1)) return a;
      if (isValue(b, 0)) return num(1);
      break;
  }
  return bin(n.kind, a, b);
}

function derive(n: Node): Node {
  switch (n.kind) {
    case 'num':
    case 'const':
      return num(0);
    case 'x':
      return num(1);
    case 'neg':
      return neg(derive(n.arg));
    case 'add':
    case 'sub':
      return bin(n.kind, derive(n.left), derive(n.right));
    case 'mul':
      return bin('add', bin('mul', derive(n.left), n.right), bin('mul', n.left, derive(n.right)));
    case 'div':
      if (!dependsOnX(n.right)) return bin('div', derive(n.left), n.right);
      return bin(
        'div',
        bin('sub', bin('mul', derive(n.left), n.right), bin('mul', n.left, derive(n.right))),
        bin('pow', n.right, num(2)),
      );
    case 'pow': {
      const { left: u, right: v } = n;
      // Power rule: the exponent does not change with x.
      if (!dependsOnX(v))
        return bin('mul', bin('mul', v, bin('pow', u, simplify(bin('sub', v, num(1))))), derive(u));
      // Exponential rule: the base does not change with x.
      if (!dependsOnX(u)) {
        const log = u.kind === 'const' && u.name === 'e' ? num(1) : call('ln', u);
        return bin('mul', bin('mul', n, log), derive(v));
      }
      // Both change: differentiate exp(v ln u).
      return bin(
        'mul',
        n,
        bin('add', bin('mul', derive(v), call('ln', u)), bin('div', bin('mul', v, derive(u)), u)),
      );
    }
    case 'call': {
      const u = n.arg;
      const du = derive(u);
      const outer: Record<typeof n.fn, () => Node> = {
        sin: () => call('cos', u),
        cos: () => neg(call('sin', u)),
        tan: () => bin('div', num(1), bin('pow', call('cos', u), num(2))),
        exp: () => n,
        ln: () => bin('div', num(1), u),
        sqrt: () => bin('div', num(1), bin('mul', num(2), n)),
        tanh: () => bin('sub', num(1), bin('pow', n, num(2))),
        abs: () => call('sign', u),
        sign: () => num(0),
      };
      return bin('mul', outer[n.fn](), du);
    }
  }
}

/**
 * Symbolic derivative with respect to x, lightly simplified. At a corner of abs it evaluates to 0.
 * The result can be finite where the original expression is undefined (the derivative of ln x is
 * 1/x), so check the original first.
 */
export const differentiate = (node: Node): Node => simplify(derive(node));

const LEVEL = { add: 1, sub: 1, mul: 2, neg: 3, pow: 4, atom: 5 } as const;

function level(n: Node): number {
  if (n.kind === 'add' || n.kind === 'sub') return LEVEL.add;
  if (n.kind === 'mul') return LEVEL.mul;
  if (n.kind === 'neg' || (n.kind === 'num' && n.value < 0)) return LEVEL.neg;
  if (n.kind === 'pow' || (n.kind === 'call' && n.fn === 'exp')) return LEVEL.pow;
  return LEVEL.atom;
}

const paren = (s: string) => `\\left(${s}\\right)`;
/** Wraps a child that binds less tightly than its position requires. */
const wrap = (n: Node, min: number) => (level(n) < min ? paren(toLatex(n)) : toLatex(n));

function formatNumber(v: number): string {
  const s = String(Number(v.toPrecision(10)));
  const [mantissa, exponent] = s.split('e');
  return exponent ? `${mantissa} \\times 10^{${Number(exponent)}}` : s;
}

export function toLatex(n: Node): string {
  switch (n.kind) {
    case 'num':
      return formatNumber(n.value);
    case 'const':
      return n.name === 'pi' ? '\\pi' : 'e';
    case 'x':
      return 'x';
    case 'neg':
      return `-${wrap(n.arg, LEVEL.mul)}`;
    case 'add':
    case 'sub': {
      const op = n.kind === 'add' ? '+' : '-';
      const right = level(n.right) <= LEVEL.add || n.right.kind === 'neg';
      return `${toLatex(n.left)} ${op} ${right ? paren(toLatex(n.right)) : toLatex(n.right)}`;
    }
    case 'mul': {
      const left = wrap(n.left, LEVEL.mul);
      const right = wrap(n.right, LEVEL.mul);
      // 2x and 2 sin(x) need no dot; anything starting with a digit or a sign does.
      const joined = isNum(n.left) && !/^[\d-]/.test(right);
      return joined
        ? `${left}${/^[a-z]/.test(right) ? '' : ' '}${right}`
        : `${left} \\cdot ${right}`;
    }
    case 'div':
      return `\\frac{${toLatex(n.left)}}{${toLatex(n.right)}}`;
    case 'pow':
      return `{${wrap(n.left, LEVEL.atom)}}^{${toLatex(n.right)}}`;
    case 'call': {
      const u = toLatex(n.arg);
      if (n.fn === 'sqrt') return `\\sqrt{${u}}`;
      if (n.fn === 'abs') return `\\left|${u}\\right|`;
      if (n.fn === 'exp') return `e^{${u}}`;
      const name = n.fn === 'sign' ? '\\operatorname{sign}' : `\\${n.fn}`;
      return `${name}${paren(u)}`;
    }
  }
}
