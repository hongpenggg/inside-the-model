import type { LessonDefinition } from '../../types';
import { discretizationEquations } from '../../equations/ssm';

export const lesson: LessonDefinition = {
  slug: 'discretization',
  objectives: [
    'Say what each of three discretization rules assumes',
    'Compute the zero-order hold and Euler matrices for a single rate',
    'Recognise when a discretization is unstable although the system is not',
  ],
  sections: [
    {
      id: 'from-time-to-steps',
      title: 'From a rate of change to a single step',
      body: `
The continuous model $dh/dt = Ah + Bx$ says how fast the state moves. A sequence model needs something else: given $h_{t-1}$ and one input $x_t$, what is $h_t$ after a time $\\Delta$? Any rule that answers this is a **discretization**, and each one rests on an assumption about what happens inside the step.

On this page $x_t$ is the value used for the whole step that ends at $t$.`,
    },
    {
      id: 'three-rules',
      title: 'Three rules and their assumptions',
      body: `
The **zero-order hold** assumes the input does not change during the step, and then solves the differential equation exactly. For a single rate $a = -2$, $b = 3$ and $\\Delta = 0.5$ it gives $\\bar A = e^{-1} \\approx 0.368$ and $\\bar B = (e^{-1} - 1)/(-2) \\times 3 \\approx 0.948$.

**Forward Euler** takes the slope at the start of the step and follows it in a straight line. The same numbers give $\\bar A = 1 - 1 = 0$ and $\\bar B = 1.5$. The **bilinear** rule averages the slopes at both ends and gives $\\bar A = 1/3$ and $\\bar B = 1$.`,
      equations: discretizationEquations,
      labId: 'discretization',
      tryThis:
        'At Δ = 0.25 the largest errors are below 1e−9 for the zero-order hold, 0.397 for Euler and 0.0356 for bilinear. Now lower Δ and watch the Euler and bilinear errors fall at different rates.',
      advanced: `
On the log-log chart, a straight line of slope 1 means the error halves when $\\Delta$ halves (Euler, first order). Slope 2 means it quarters (bilinear, second order, when the input really is held).

The zero-order hold is often written $\\bar B = A^{-1}(e^{\\Delta A} - I)B$. That needs an inverse of $A$. The lab computes both matrices from one exponential of the block matrix $\\begin{pmatrix}\\Delta A & \\Delta B\\\\ 0 & 0\\end{pmatrix}$, so it also works for the singular system in the presets.

Some libraries define the bilinear rule with the input averaged over the two ends of the step, and with adjusted $C$ and $D$. The formula here keeps $C$ and $D$ and holds the input.`,
    },
    {
      id: 'when-euler-breaks',
      title: 'A stable system can become an unstable recurrence',
      body: `
Forward Euler turns the rate $a$ into the factor $1 + \\Delta a$. For $a = -4$ and $\\Delta = 0.6$ that is $-1.4$: every step flips the sign and grows by 40%, while the true system only fades. Euler stays stable for this rate only when $\\Delta < 0.5$.

The zero-order hold turns the same rate into $e^{\\Delta a}$, which is between 0 and 1 for every positive $\\Delta$. The bilinear rule also keeps a stable system stable.`,
      labId: 'discretization',
      labConfig: { dt: 0.6 },
      tryThis:
        'Look at the eigenvalue chart: one Euler eigenvalue sits outside the unit circle, at −1.4. Drag Δ below 0.5 and it moves inside.',
    },
    {
      id: 'assumption-matters',
      title: 'Exact only under its own assumption',
      body: `
The zero-order hold is exact for an input that is constant during each step. A sine wave is not: the model sees one sample per step while the true signal keeps moving. Then every rule has an error, and the ranking can change.

Mamba applies the zero-order hold to $A$. For $B$, its reference code multiplies by $\\Delta$ instead, which is the Euler form. The [selective scan](/learn/selective-scan) lesson covers that choice.`,
      labId: 'discretization',
      labConfig: { signal: 'sine' },
      tryThis:
        'With sin 2t and Δ = 0.25, compare the largest errors in the table. The zero-order hold is no longer the best of the three.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'euler-factor',
      question: 'Forward Euler with a = −5 and Δ = 0.5: what is Ā?',
      answer: -1.5,
      tolerance: 0.001,
      explanation:
        'Ā = 1 + Δa = 1 − 2.5 = −1.5. Its magnitude is above 1, so the recurrence grows.',
    },
    {
      kind: 'choice',
      id: 'zoh-assumption',
      question: 'When are the zero-order hold’s sampled states exact?',
      options: [
        'When the input is constant during every step',
        'When the step size is smaller than one half',
        'When the matrix A happens to be invertible',
      ],
      answer: 0,
      explanation:
        'The rule solves the differential equation with a held input. Step size and invertibility of A do not matter for that.',
    },
    {
      kind: 'choice',
      id: 'halving',
      question: 'You halve Δ. Roughly what happens to the Euler error over the same time span?',
      options: ['It stays the same', 'It halves', 'It falls to a quarter'],
      answer: 1,
      explanation: 'Forward Euler is first order: its error is proportional to Δ for small Δ.',
    },
  ],
  references: [
    {
      title: 'Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)',
      url: 'https://arxiv.org/abs/2312.00752',
      note: 'Section 2, equation 4: the zero-order hold as a discretization rule, and that other rules can be used.',
    },
    {
      title: 'state-spaces/mamba, mamba_ssm/ops/selective_scan_interface.py',
      url: 'https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py',
      note: 'selective_scan_ref: exp(ΔA) for the transition and ΔB for the input map.',
    },
  ],
  lastReviewed: '2026-12-30',
};
