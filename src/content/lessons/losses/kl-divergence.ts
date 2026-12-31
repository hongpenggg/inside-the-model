import type { LessonDefinition } from '../../types';
import { klEquations } from '../../equations/losses';

export const lesson: LessonDefinition = {
  slug: 'kl-divergence',
  objectives: [
    'Compute a KL divergence term by term',
    'Predict which direction punishes a missing outcome',
    'Relate KL divergence to entropy and cross entropy',
  ],
  sections: [
    {
      id: 'extra-cost',
      title: 'The extra cost of the wrong distribution',
      body: `
Let $P$ be how often outcomes really happen and $Q$ be what a model believes. Charging $-\\ln q_i$ for each outcome, the average charge under $P$ is the *cross entropy* $H(P,Q) = -\\sum_i p_i \\ln q_i$.

The best possible $Q$ is $P$ itself, and then the average charge is the *entropy* $H(P) = -\\sum_i p_i \\ln p_i$. The *KL divergence* is what you pay on top: $D_{\\mathrm{KL}}(P\\|Q) = H(P,Q) - H(P) = \\sum_i p_i \\ln(p_i/q_i)$.

A single term can be negative, where $q_i$ is larger than $p_i$. The sum never is.`,
      equations: klEquations,
      labId: 'loss-kl-divergence',
      tryThis:
        'With P = (0.6, 0.25, 0.1, 0.05) and a uniform Q, the entropy is 1.033, the cross entropy is ln 4 = 1.386, and the difference 0.353 is D(P‖Q). Two of its terms are negative.',
    },
    {
      id: 'asymmetry',
      title: 'The order matters',
      body: `
$D_{\\mathrm{KL}}(P\\|Q)$ averages over $P$, and $D_{\\mathrm{KL}}(Q\\|P)$ averages over $Q$. They answer different questions, so KL divergence is not a distance.

In $D_{\\mathrm{KL}}(P\\|Q)$, an outcome with $p_i > 0$ and $q_i$ near 0 is very expensive. Fitting $Q$ this way pushes it to cover everything that $P$ can produce. The reverse direction instead penalises $Q$ for putting probability where $P$ has little.

If $q_i = 0$ where $p_i > 0$, the divergence is infinite. If $p_i = 0$, the term counts as 0.`,
      labId: 'loss-kl-divergence',
      labConfig: { p: [0.4, 0.4, 0.1, 0.1], q: [0.85, 0.05, 0.05, 0.05] },
      tryThis:
        'Here D(P‖Q) is 0.669 and D(Q‖P) is 0.467. Now choose "Q says impossible": D(P‖Q) becomes infinite and D(Q‖P) stays finite.',
    },
    {
      id: 'in-training',
      title: 'KL divergence in training',
      body: `
When the targets $P$ are fixed, $H(P)$ is a constant. Minimising cross entropy and minimising $D_{\\mathrm{KL}}(P\\|Q)$ then give identical gradients. With one-hot targets the entropy is 0 and the two are equal.

With $Q = \\mathrm{softmax}(z)$, the gradient for the logits is $q - p$, the same shape as [cross entropy](/learn/cross-entropy).

KL divergence appears by name when the target is itself a distribution, as in training a small model to imitate a larger one, or as a penalty that keeps one distribution close to another.`,
      advanced: `
$D_{\\mathrm{KL}} \\ge 0$ follows from $\\ln x \\le x - 1$. Applying it with $x = q_i/p_i$ gives $-D_{\\mathrm{KL}} = \\sum_i p_i \\ln(q_i/p_i) \\le \\sum_i (q_i - p_i) \\le 0$, with equality only when $p = q$.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'two-outcomes',
      question: 'P = (0.5, 0.5) and Q = (0.9, 0.1). What is D(P‖Q) in nats?',
      answer: 0.511,
      tolerance: 0.005,
      explanation: '0.5 ln(0.5/0.9) + 0.5 ln(0.5/0.1) = −0.294 + 0.805 = 0.511.',
    },
    {
      kind: 'choice',
      id: 'infinite',
      question: 'Which pair makes D(P‖Q) infinite?',
      options: [
        'P = (1, 0) and Q = (0.5, 0.5)',
        'P = (0.5, 0.5) and Q = (1, 0)',
        'P = (1, 0) and Q = (1, 0)',
      ],
      answer: 1,
      explanation:
        'Only the second has an outcome that P can produce and Q calls impossible. The first is ln 2 and the third is 0.',
    },
    {
      kind: 'choice',
      id: 'same-gradient',
      question: 'Targets are fixed. How do the gradients of cross entropy and D(P‖Q) compare?',
      options: [
        'They are the same, because the two losses differ by a constant',
        'KL gradients are larger by the entropy of P',
        'They point in opposite directions',
      ],
      answer: 0,
      explanation: 'H(P) does not depend on the model, so its gradient is 0.',
    },
  ],
};
