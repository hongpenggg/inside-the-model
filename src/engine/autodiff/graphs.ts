/**
 * The two small loss graphs the backpropagation lab walks through, built from the autodiff operations.
 * - neuron: z = w x + b, a = phi(z), L = 1/2 (a - y)^2
 * - shared: h = w x, z = w h + b, then the same a and L. The weight w is used twice.
 */
import { add, backward, mul, pow, relu, scale, sigmoid, sub, tanh, value, Value } from './value';

export const graphKinds = ['neuron', 'shared'] as const;
export type GraphKind = (typeof graphKinds)[number];

export const graphActivations = ['tanh', 'sigmoid', 'relu'] as const;
export type GraphActivation = (typeof graphActivations)[number];

export interface GraphInputs {
  w: number;
  x: number;
  b: number;
  y: number;
  activation: GraphActivation;
}

const PHI = { tanh, sigmoid, relu };

/** Named values of the graph, in the order a forward pass computes them (leaves included). */
export type GraphNodes = Record<string, Value>;

export interface LossGraph {
  loss: Value;
  nodes: GraphNodes;
}

export function lossGraph(kind: GraphKind, p: GraphInputs): LossGraph {
  const w = value(p.w, 'w');
  const x = value(p.x, 'x');
  const b = value(p.b, 'b');
  const y = value(p.y, 'y');
  const first: GraphNodes =
    kind === 'neuron'
      ? { u: mul(w, x, 'wx') }
      : (() => {
          const h = mul(w, x, 'h');
          return { h, u: mul(w, h, 'wh') };
        })();
  const z = add(first.u as Value, b, 'z');
  const a = PHI[p.activation](z, 'a');
  const e = sub(a, y, 'a−y');
  const s = pow(e, 2, '(a−y)²');
  const L = scale(s, 0.5, 'L');
  return { loss: L, nodes: { w, x, b, y, ...first, z, a, e, s, L } };
}

export interface GradientStep {
  gradW: number;
  gradB: number;
  w: number;
  b: number;
  lossBefore: number;
  lossAfter: number;
}

/** One gradient-descent update of w and b. */
export function gradientStep(kind: GraphKind, p: GraphInputs, learningRate: number): GradientStep {
  const { loss, nodes } = lossGraph(kind, p);
  backward(loss);
  const gradW = (nodes.w as Value).grad;
  const gradB = (nodes.b as Value).grad;
  const w = p.w - learningRate * gradW;
  const b = p.b - learningRate * gradB;
  return {
    gradW,
    gradB,
    w,
    b,
    lossBefore: loss.data,
    lossAfter: lossGraph(kind, { ...p, w, b }).loss.data,
  };
}
