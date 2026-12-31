import type { LessonDefinition } from '../../types';
import { selectiveScanEquations } from '../../equations/mamba';

export const lesson: LessonDefinition = {
  slug: 'selective-scan',
  lastReviewed: '2026-12-30',
  objectives: [
    'Run the selective recurrence by hand for one state component',
    'State which discretization is used for the transition and which for the input map',
    'Explain why the recurrence can be computed as a tree',
  ],
  sections: [
    {
      id: 'by-hand',
      title: 'Three steps by hand',
      body: `
Take one state component with $A = -1$, $B = 1$, and a state that starts at 0.

1. A token with $u = 2$ and $\\Delta = \\ln 2$. Nothing to keep yet. It writes $\\Delta B u = 0.693 \\times 2 = 1.386$.
2. A token with $u = 0$ and $\\Delta = 0.1$. It keeps $e^{-0.1} = 0.905$ of the state: $h = 1.254$.
3. A token with $u = 0$ and $\\Delta = 3$. It keeps $e^{-3} = 0.050$: $h = 0.062$.

The second and third token carry the same input, and the step size alone decides whether the first token survives them. In a real layer $\\Delta$ is computed from the input, so tokens that look different can be given different step sizes.

This loop over the sequence is the *selective scan*. Every channel has its own state of size $N$, and each component is updated on its own because $A$ is diagonal.`,
      equations: selectiveScanEquations,
      labId: 'selective-scan',
      tryThis:
        'Step to "PIN". Its Δ is 3.049, so h1 keeps only 0.047 of the old state. Then step on: the fillers keep more than 0.9 each.',
    },
    {
      id: 'discretization',
      title: 'Where the formulas come from',
      body: `
The continuous system is $h'(t) = A h(t) + B u(t)$. *Discretization* turns it into one step of length $\\Delta$. The **zero-order hold** assumes $u$ is constant during the step and solves the equation exactly, giving $\\bar A = e^{\\Delta A}$ and $\\bar B = A^{-1}(e^{\\Delta A} - 1) B$. The Mamba paper writes this rule in section 2, equation 4.

The official reference code uses it for $A$ only. For the input map it computes $\\Delta B$, the Euler approximation. The two agree when $\\Delta A$ is small and part ways when it is not: with $A = -1$, $B = 1$ and $\\Delta = 3.05$, the exact hold gives 0.953 and $\\Delta B$ gives 3.05.

This site follows the code, and the lab lets you switch to the exact hold.`,
      labId: 'selective-scan',
      tryThis:
        'Switch "Discretization of B" to "Exact hold". After the PIN token, h1 is 2.249 instead of 7.198. What is kept at each step does not change.',
      advanced: `
With $N = 1$, $A = -1$, $B = 1$, the exact hold and $\\Delta = \\operatorname{softplus}(\\text{Linear}(x))$, the recurrence becomes $h_t = (1 - g_t) h_{t-1} + g_t x_t$ with $g_t = \\sigma(\\text{Linear}(x_t))$: the gate of a gated recurrent network (paper, Theorem 1 and appendix C). The theorem relies on the exact hold for $B$; with $\\Delta B$ the weight on $x_t$ would not be $g_t$.`,
    },
    {
      id: 'memory',
      title: 'What survives is a product',
      body: `
What an input wrote at position $j$ is multiplied by every later $\\bar A$. After position $t$ the surviving fraction is

$$\\prod_{k=j+1}^{t} e^{\\Delta_k A} = e^{A \\sum_{k=j+1}^{t} \\Delta_k}$$

so what matters is the total step size since then. Components with a more negative $A$ forget faster, which gives the layer several time scales at once.`,
      labId: 'selective-scan',
      labConfig: {
        words: ['um', 'red', 'uh', 'well', 'blue', 'ok'],
        values: [0.1, 1.8, -0.2, 0.1, 1.6, -0.1],
        marked: [1, 4],
      },
      tryThis:
        'Step to the end. Of what "red" wrote, only 0.125 is left in h1, almost all of it lost when "blue" arrived with a large Δ. Lower the value of "blue" to 0 and look again.',
    },
    {
      id: 'parallel',
      title: 'A recurrence that can run as a tree',
      body: `
Each step is the map $h \\mapsto a h + b$. Doing $(a_1, b_1)$ and then $(a_2, b_2)$ is the single map $(a_2 a_1,\\; a_2 b_1 + b_2)$, and this way of combining is associative. So pairs can be combined first, then pairs of pairs: about $\\log_2 L$ rounds where the loop needs $L$ steps. This is a [parallel scan](/concepts/parallel-scan).

The paper (section 3.3) names parallel scan as one of three techniques in its GPU implementation, together with fusing operations into one kernel and recomputing states instead of storing them. The lab draws a simple tree and computes it in the browser. It does not reproduce that kernel, and its depth is not a timing.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'one-step',
      question: 'h = 4, Ā = 0.5, Δ = 0.2, B = 3, u = 5. Using B̄ = ΔB, what is the new h?',
      answer: 5,
      tolerance: 0.001,
      explanation: 'Kept: 0.5 × 4 = 2. Written: 0.2 × 3 × 5 = 3. New state: 5.',
    },
    {
      kind: 'choice',
      id: 'small-delta',
      question: 'What happens to the state at a position where Δ is close to 0?',
      options: [
        'It is reset to zero and the input replaces it',
        'It stays almost unchanged and the input barely enters',
        'It doubles, because nothing is subtracted from it',
      ],
      answer: 1,
      explanation: 'exp(ΔA) is close to 1, so the state is kept, and ΔB is close to 0.',
    },
    {
      kind: 'numeric',
      id: 'rounds',
      question: 'How many rounds does the tree in the lab need for 8 steps?',
      answer: 3,
      tolerance: 0.001,
      explanation:
        'Each round doubles the length of the ranges covered: 2, 4, then 8. That is log₂ 8 = 3.',
    },
  ],
  references: [
    {
      title: 'Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)',
      url: 'https://arxiv.org/abs/2312.00752',
      note: 'Section 2, equation 4: the zero-order hold. Algorithm 2: the selective recurrence. Section 3.3 and appendix D: parallel scan and the hardware-aware implementation. Theorem 1: the connection to gating.',
    },
    {
      title: 'state-spaces/mamba, mamba_ssm/ops/selective_scan_interface.py',
      url: 'https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py',
      note: 'selective_scan_ref: the sequential reference loop this site follows, including ΔB for the input map and the added D u.',
    },
  ],
};
