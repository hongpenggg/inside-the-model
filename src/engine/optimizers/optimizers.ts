/**
 * Gradient-based optimizers over a flat parameter vector (`number[]`).
 *
 * The same interface serves two-dimensional demonstrations and a whole network: flatten every weight
 * and bias into one vector, keep one state for it, and call `step` once per gradient. Everything is
 * pure and serialisable (state is plain JSON); no argument is ever modified.
 *
 *   const opt = createOptimizer({ kind: 'adam', lr: 0.01 });
 *   let state = opt.init(params);
 *   ({ params, state, detail } = opt.step(params, grad, state));       // lr from the config
 *   ({ params, state } = opt.step(params, grad, state, { lr }));       // or a scheduled rate
 *
 * Update rules (t counts from 1, all operations element-wise, g is the gradient of the loss):
 *   sgd       p = p - lr g
 *   momentum  v = beta v + g;  p = p - lr v            (PyTorch's convention: g is not scaled by 1-beta)
 *   rmsprop   s = rho s + (1-rho) g^2;  p = p - lr g / (sqrt(s) + eps)
 *             (no bias correction; rho defaults to 0.9, whereas PyTorch's `alpha` defaults to 0.99)
 *   adam      m = b1 m + (1-b1) g;  v = b2 v + (1-b2) g^2;  mHat = m/(1-b1^t);  vHat = v/(1-b2^t)
 *             p = p - lr mHat / (sqrt(vHat) + eps)     (Kingma and Ba, arXiv 1412.6980, Algorithm 1)
 *   adamw     p = p - lr weightDecay p - lr mHat / (sqrt(vHat) + eps), moments built from g alone
 *             (decoupled decay, Loshchilov and Hutter, arXiv 1711.05101. PyTorch scales the decay by
 *             the learning rate, as here; the paper's Algorithm 2 scales it by the schedule
 *             multiplier instead, not by the base rate alpha.)
 *
 * `weightDecay` on every kind except adamw is an L2 penalty: weightDecay * p is added to g before the
 * update, so it passes through momentum and the adaptive scaling. "Adam with an L2 penalty" is
 * therefore `{ kind: 'adam', weightDecay }`. `decayMask` turns the penalty off for chosen entries
 * (biases, say).
 */
import { assert } from '../core/validation';

export const OPTIMIZER_KINDS = ['sgd', 'momentum', 'rmsprop', 'adam', 'adamw'] as const;
export type OptimizerKind = (typeof OPTIMIZER_KINDS)[number];

export const OPTIMIZER_LABELS: Record<OptimizerKind, string> = {
  sgd: 'Gradient descent',
  momentum: 'Momentum',
  rmsprop: 'RMSProp',
  adam: 'Adam',
  adamw: 'AdamW',
};

export interface Hyper {
  /** Learning rate. */
  lr: number;
  /** Momentum coefficient. Default 0.9. */
  beta?: number;
  /** RMSProp's decay of the squared-gradient average. Default 0.9. */
  rho?: number;
  /** Adam's decay rates. Defaults 0.9 and 0.999. */
  beta1?: number;
  beta2?: number;
  /** Added outside the square root. Default 1e-8. */
  eps?: number;
  /** Default 0. Decoupled for adamw, an L2 penalty otherwise. */
  weightDecay?: number;
  /** false leaves that parameter undecayed. Default: all decay. */
  decayMask?: readonly boolean[];
}

export type OptimizerConfig = Hyper & { kind: OptimizerKind };

export interface OptimizerState {
  /** Number of updates applied so far. */
  t: number;
  /** momentum */
  velocity?: number[];
  /** adam, adamw: first moment */
  m?: number[];
  /** rmsprop (its squared-gradient average), adam, adamw: second moment */
  v?: number[];
}

export interface StepDetail {
  /** The gradient passed in. */
  grad: number[];
  /** The gradient the rule used: with an L2 penalty it includes weightDecay * p. */
  effectiveGrad: number[];
  velocity?: number[];
  m?: number[];
  v?: number[];
  mHat?: number[];
  vHat?: number[];
  /** What multiplies the numerator for each parameter: lr, or lr / (sqrt(second moment) + eps). */
  effectiveLr: number[];
  /** Change from the gradient rule. */
  update: number[];
  /** Change from decoupled weight decay (zero except for adamw). */
  decay: number[];
  /** update + decay: the new parameters minus the old ones. */
  delta: number[];
}

export interface StepResult {
  params: number[];
  state: OptimizerState;
  detail: StepDetail;
}

const zeros = (n: number) => new Array<number>(n).fill(0);

export function initState(kind: OptimizerKind, n: number): OptimizerState {
  if (kind === 'momentum') return { t: 0, velocity: zeros(n) };
  if (kind === 'rmsprop') return { t: 0, v: zeros(n) };
  if (kind === 'adam' || kind === 'adamw') return { t: 0, m: zeros(n), v: zeros(n) };
  return { t: 0 };
}

const unit = (x: number, name: string) =>
  assert(x >= 0 && x < 1, `${name} must be at least 0 and below 1 (got ${x}).`);

export function optimizerStep(
  kind: OptimizerKind,
  params: readonly number[],
  grad: readonly number[],
  state: OptimizerState,
  hyper: Hyper,
): StepResult {
  const {
    lr,
    beta = 0.9,
    rho = 0.9,
    beta1 = 0.9,
    beta2 = 0.999,
    eps = 1e-8,
    weightDecay = 0,
    decayMask,
  } = hyper;
  const n = params.length;
  assert(grad.length === n, `The gradient has ${grad.length} entries for ${n} parameters.`);
  assert(lr >= 0 && Number.isFinite(lr), `The learning rate must be 0 or more (got ${lr}).`);
  assert(weightDecay >= 0, `Weight decay must be 0 or more (got ${weightDecay}).`);
  unit(beta, 'beta');
  unit(rho, 'rho');
  unit(beta1, 'beta1');
  unit(beta2, 'beta2');
  assert(eps > 0, `eps must be greater than 0 (got ${eps}).`);

  const t = state.t + 1;
  const lambda = (i: number) => (decayMask && !decayMask[i] ? 0 : weightDecay);
  const g = grad.map((x, i) => (kind === 'adamw' ? x : x + lambda(i) * (params[i] ?? 0)));
  const prev = (xs: number[] | undefined, i: number) => xs?.[i] ?? 0;

  const next: OptimizerState = { t };
  const detail: Partial<StepDetail> = { grad: grad.slice(), effectiveGrad: g };
  let effectiveLr: number[];
  let update: number[];

  if (kind === 'sgd') {
    effectiveLr = g.map(() => lr);
    update = g.map((x) => -lr * x);
  } else if (kind === 'momentum') {
    const velocity = g.map((x, i) => beta * prev(state.velocity, i) + x);
    next.velocity = detail.velocity = velocity;
    effectiveLr = g.map(() => lr);
    update = velocity.map((u) => -lr * u);
  } else if (kind === 'rmsprop') {
    const v = g.map((x, i) => rho * prev(state.v, i) + (1 - rho) * x * x);
    next.v = detail.v = v;
    effectiveLr = v.map((s) => lr / (Math.sqrt(s) + eps));
    update = g.map((x, i) => -(effectiveLr[i] ?? 0) * x);
  } else {
    const m = g.map((x, i) => beta1 * prev(state.m, i) + (1 - beta1) * x);
    const v = g.map((x, i) => beta2 * prev(state.v, i) + (1 - beta2) * x * x);
    const mHat = m.map((x) => x / (1 - beta1 ** t));
    const vHat = v.map((x) => x / (1 - beta2 ** t));
    next.m = detail.m = m;
    next.v = detail.v = v;
    detail.mHat = mHat;
    detail.vHat = vHat;
    effectiveLr = vHat.map((s) => lr / (Math.sqrt(s) + eps));
    update = mHat.map((x, i) => -(effectiveLr[i] ?? 0) * x);
  }

  const decay = params.map((p, i) => (kind === 'adamw' ? 0 - lr * lambda(i) * p : 0));
  const delta = update.map((u, i) => u + (decay[i] ?? 0));
  return {
    params: params.map((p, i) => p + (delta[i] ?? 0)),
    state: next,
    detail: { ...(detail as StepDetail), effectiveLr, update, decay, delta },
  };
}

export interface Optimizer {
  config: OptimizerConfig;
  init(params: readonly number[]): OptimizerState;
  step(
    params: readonly number[],
    grad: readonly number[],
    state: OptimizerState,
    override?: Partial<Hyper>,
  ): StepResult;
}

export function createOptimizer(config: OptimizerConfig): Optimizer {
  return {
    config,
    init: (params) => initState(config.kind, params.length),
    step: (params, grad, state, override) =>
      optimizerStep(config.kind, params, grad, state, { ...config, ...override }),
  };
}
