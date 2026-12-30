import type { LessonDefinition } from '../../types';
import { selectiveParameterEquations } from '../../equations/mamba';

export const lesson: LessonDefinition = {
  slug: 'selective-state-space-models',
  lastReviewed: '2026-12-30',
  objectives: [
    'Say why a time-invariant state-space layer cannot decide by content what to keep',
    'Name the parameters that Mamba computes from the input, and the two it does not',
    'Explain why a negative A keeps the state from growing through the transition',
  ],
  sections: [
    {
      id: 'fixed-dynamics',
      title: 'Fixed dynamics treat every token alike',
      body: `
A state-space layer carries a small *hidden state* along a sequence. At each position it multiplies the old state by $\\bar A$, adds $\\bar B$ times the input, and reads the result with $C$.

In a **linear time-invariant** (LTI) layer those three are the same at every position. How much an input counts later depends on how long ago it arrived, not on what it was. A filler word and a password fade at the same rate.

The Mamba paper (section 3.1) uses *selective copying* as the test case: the tokens to remember appear at random places among tokens to ignore. A model with fixed dynamics cannot solve it, because its weighting depends on distance alone.`,
    },
    {
      id: 'input-dependent',
      title: 'Let Δ, B and C read the input',
      body: `
A **selective** state-space model computes three of the parameters from the input at each position (paper, section 3.2, Algorithm 2):

- the step size $\\Delta_t$, which sets how much of the state is replaced,
- the input map $B_t$, which sets what gets written,
- the readout $C_t$, which sets what is read out.

Mamba makes each of them a linear function of the input, and passes $\\Delta$ through softplus so that it stays positive. The result is no longer time-invariant, so it cannot be computed as one convolution; it has to be run as a recurrence.

In the lab, the word marked with a star has a large input value. With the default weight and bias, that gives it a step size near 3, while the filler around it gets less than 0.1.`,
      equations: selectiveParameterEquations,
      labId: 'selective-scan',
      tryThis:
        'Choose the preset "Not selective". Δ, B and C become the same for every token, and the comparison below shows the scan equal to a convolution. Go back to "Remember through filler": the two rows differ.',
    },
    {
      id: 'a-and-d',
      title: 'A stays fixed, and D goes around the state',
      body: `
$A$ does **not** depend on the input. It is diagonal, one number per state component, and it is stored as $A = -\\exp(A_{log})$, so it is negative whatever training does to $A_{log}$. The reference code starts it at $-1, -2, \\ldots, -N$ (called S4D-real).

The discrete transition is $\\bar A_t = e^{\\Delta_t A}$. A negative $A$ and a positive $\\Delta_t$ put it between 0 and 1, so the transition can only shrink the state. That is the stability condition.

Because $A$ only appears multiplied by $\\Delta_t$, an input-dependent $\\Delta$ already makes the transition input-dependent. The paper (section 3.5.2) gives this as the reason for leaving $A$ fixed.

$D$ multiplies the input and adds it straight to the output, without passing through the state. It starts at 1.`,
      advanced: `
In floating point, $e^{\\Delta A}$ rounds to exactly 1 for a tiny $\\Delta$ and to exactly 0 for a huge one. Mathematically it stays strictly between them.

The paper calls this kind of layer S6: the structured state-space model S4, plus selection.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'which-depend',
      question:
        'In Mamba v1, which set of parameters is computed from the input at every position?',
      options: ['A, B and C', 'Δ, B and C', 'A, Δ and D'],
      answer: 1,
      explanation:
        'Δ, B and C read the input. A and D are learned parameters that stay the same along the sequence.',
    },
    {
      kind: 'numeric',
      id: 'abar',
      question: 'With A = −2 and Δ = 0.5, what fraction of that state component is kept?',
      answer: 0.368,
      tolerance: 0.005,
      explanation: 'The fraction kept is exp(ΔA) = exp(0.5 × −2) = exp(−1), about 0.368.',
    },
    {
      kind: 'choice',
      id: 'why-not-convolution',
      question: 'Why can a selective layer not be computed as one convolution of the input?',
      options: [
        'Its weighting of an input depends on the other inputs, not only on the distance',
        'Its state is too large to fit into a convolution kernel of any length',
        'Its transition matrix A is negative, and kernels must be positive',
      ],
      answer: 0,
      explanation:
        'A convolution applies the same kernel everywhere. Here the step sizes in between, which depend on those tokens, decide how much of an input survives.',
    },
  ],
  references: [
    {
      title: 'Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)',
      url: 'https://arxiv.org/abs/2312.00752',
      note: 'Section 2: the LTI formulation. Section 3.1: selective copying. Section 3.2 and Algorithm 2: input-dependent Δ, B and C. Sections 3.5.2 and 3.6: why A stays fixed, and S4D-real initialisation.',
    },
    {
      title: 'state-spaces/mamba, mamba_ssm/modules/mamba_simple.py',
      url: 'https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py',
      note: 'The projections that produce Δ, B and C, the parameterisation A = −exp(A_log), and D starting at 1.',
    },
  ],
};
