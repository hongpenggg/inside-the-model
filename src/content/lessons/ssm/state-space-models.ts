import type { LessonDefinition } from '../../types';
import { continuousSsmEquations, discreteSsmEquations } from '../../equations/ssm';

export const lesson: LessonDefinition = {
  slug: 'state-space-models',
  objectives: [
    'Say what A, B, C and D each do in a state-space model',
    'Run the discrete recurrence by hand for one step',
    'Explain why a fixed state-space model is also a causal convolution, and when it is stable',
  ],
  sections: [
    {
      id: 'a-state-that-summarizes',
      title: 'A fixed-size memory of the past',
      body: `
A **state-space model** reads a signal and keeps a short list of numbers, the **state** $h$, that stands for everything it has seen so far. The output is read from that state. The list has the same size after ten inputs as after ten million.

The model started in control theory, where time is continuous. Four objects define it. $A$ says how the state changes on its own, $B$ how the input is written into it, $C$ how the output is read, and $D$ adds a path from input to output that skips the state.`,
      equations: continuousSsmEquations,
    },
    {
      id: 'one-step-at-a-time',
      title: 'On a sequence it becomes a recurrence',
      body: `
A computer sees a list of samples, so the continuous system is turned into a one-step rule with new matrices $\\bar A$ and $\\bar B$. That conversion is [discretization](/learn/discretization). Here it uses the zero-order hold with step size $\\Delta$.

Each step does two things to the state. $\\bar A$ transforms what was there, and $\\bar B x_t$ adds the new input. With the diagonal $A$ in the lab, rates $-0.2$ and $-2$ and $\\Delta = 0.5$, the old components are multiplied by $0.905$ and $0.368$.`,
      equations: [discreteSsmEquations[0]!],
      labId: 'state-evolution',
      tryThis:
        'Use the Impulse preset and step to 4. The output falls from 0.792 to 0.368. Read the state chart: almost all of what is left at step 4 sits in h1, the slow component (0.352 against 0.016).',
      advanced: `
$A$ does not have to be diagonal. In the *Damped rotation* system it moves what is stored back and forth between the two components while it fades. In the *Chain* system the input reaches the third component only after passing through the first two.

In deep learning, $A$ is usually kept diagonal or otherwise structured so that long sequences are affordable. Mamba's $A$ is diagonal, and there $\\Delta$, $B$ and $C$ also depend on the input. That is the subject of [selective state-space models](/learn/selective-state-space-models).`,
    },
    {
      id: 'kernel',
      title: 'The same map as a convolution',
      body: `
If the matrices never change and the state starts at zero, you can unroll the recurrence. The output becomes a weighted sum of past inputs, and the weight depends only on the age of the input. The list of weights $K_0, K_1, K_2, \\dots$ is the **kernel**.

Send in a single 1 followed by zeros, an **impulse**, and the output is the kernel itself (with $D$ added to the first entry). This is why a fixed state-space model can be trained with a fast convolution and run one step at a time with the recurrence. Once the parameters depend on the input, the convolution form is lost and the recurrence or a scan remains.`,
      equations: [discreteSsmEquations[1]!],
      labId: 'state-evolution',
      labConfig: { x: [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0] },
      tryThis:
        'Step to 8 and look at the bar chart of contributions. The pulse from step 7 is 1 step old and adds more than the pulse from step 1, which is 7 steps old.',
    },
    {
      id: 'stability',
      title: 'Remembering, forgetting and blowing up',
      body: `
How long something stays in the state is decided by the **eigenvalues** of $\\bar A$. For a diagonal matrix they are the numbers on the diagonal. A magnitude below 1 fades, a magnitude near 1 fades slowly, and a magnitude above 1 grows at every step.

In continuous terms: the system is **stable** when every eigenvalue of $A$ has a negative real part. A positive one, such as the rate $0.5$ in the *Unstable system* preset, gives $e^{0.5} \\approx 1.65$ per unit step, so one impulse keeps growing forever. Mamba parameterizes its diagonal $A$ as the negative of an exponential so that this cannot happen.`,
      labId: 'state-evolution',
      labConfig: { system: 'unstable', dt: 1 },
      tryThis:
        'Press Play. The input is zero after step 1, yet the output reaches the hundreds by step 12.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'one-step',
      question:
        'A one-component model has Ā = 0.5, B̄ = 1, C = 2 and D = 0. The state is 3 and the input is 1. What is the output after this step?',
      answer: 5,
      tolerance: 0.001,
      explanation: 'The new state is 0.5 × 3 + 1 × 1 = 2.5, and the output is 2 × 2.5 = 5.',
    },
    {
      kind: 'numeric',
      id: 'kernel',
      question: 'For the same model, what is the kernel value K₂ = C Ā² B̄?',
      answer: 0.5,
      tolerance: 0.001,
      explanation: '2 × 0.5² × 1 = 0.5. It is what an input still adds two steps after it arrived.',
    },
    {
      kind: 'choice',
      id: 'fixed-state',
      question: 'A sequence grows from 100 to 10,000 steps. What happens to the size of the state?',
      options: [
        'It grows one hundred times larger',
        'It stays the same size',
        'It grows with the square of the length',
      ],
      answer: 1,
      explanation:
        'The state has N numbers however long the sequence is. The price is that the past has to be compressed into them.',
    },
  ],
  references: [
    {
      title: 'Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)',
      url: 'https://arxiv.org/abs/2312.00752',
      note: 'Section 2: equations 1 to 3 (continuous system, recurrence, convolution kernel), time invariance, and diagonal structure. Section 2 writes the model without the direct term D.',
    },
    {
      title: 'state-spaces/mamba, mamba_ssm/modules/mamba_simple.py',
      url: 'https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py',
      note: 'The diagonal A stored as a logarithm and used as A = −exp(A_log), which keeps every rate negative.',
    },
  ],
  lastReviewed: '2026-12-30',
};
