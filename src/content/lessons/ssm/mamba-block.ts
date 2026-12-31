import type { LessonDefinition } from '../../types';
import { mambaBlockEquations } from '../../equations/mamba';

export const lesson: LessonDefinition = {
  slug: 'mamba-block',
  lastReviewed: '2026-12-30',
  objectives: [
    'Follow the shape of a sequence through both branches of a Mamba block',
    'Say what the causal convolution and the gate each do',
    'Name what is stored between tokens during generation',
  ],
  sections: [
    {
      id: 'two-branches',
      title: 'Expand, then split into two branches',
      body: `
A Mamba block takes a sequence of shape $[L, d_{model}]$ and returns the same shape. It first widens each position with a linear map to $2 D_{inner}$ numbers, where $D_{inner} = E \\times d_{model}$. The paper (section 3.4) uses $E = 2$.

The result is split in half. One half is the **content branch**. The other, $z$, waits and later acts as a [gate](/concepts/gating).

In the lab, $d_{model} = 4$, so the inner width is 8 and each half of the projection has 8 channels.`,
      equations: mambaBlockEquations,
      labId: 'mamba-block',
      tryThis:
        'Press "Split", then "Gate". The gate branch z goes from one to the other without being convolved or scanned.',
    },
    {
      id: 'content-branch',
      title: 'Convolve, then scan',
      body: `
The content branch passes through a [causal](/concepts/causal-convolution) depthwise convolution: each channel is filtered on its own, and position $t$ sees only positions up to $t$. After it comes [SiLU](/concepts/activation-function).

The result $u$ is used twice. It is the input of the [selective scan](/learn/selective-scan), and it is what the step size, $B$ and $C$ are computed from. One projection gives $B$, $C$ and a low-rank feature of size \`dt_rank\`, which a second projection turns into one $\\Delta$ per channel.

$B$ and $C$ have $N$ entries and are shared by all channels. $\\Delta$, $A$, $D$ and the state differ from channel to channel. The state of one layer is $[D_{inner}, N]$.`,
      labId: 'mamba-block',
      tryThis:
        'Press "Causal convolution" and choose position 1. Three of the four terms in the sum are zero padding.',
    },
    {
      id: 'gate-and-out',
      title: 'Gate and project back',
      body: `
The scan output, plus $D \\odot u$, is multiplied element by element by $\\operatorname{SiLU}(z)$. A final linear map returns to width $d_{model}$.

With $d_{model} = 4$, $E = 2$, $N = 4$, a convolution of width 4 and \`dt_rank\` 1, the block has 264 parameters. The input and output projections hold $64 + 32 = 96$ of them.

The paper stacks this block with normalization and residual connections around it (section 3.4, Figure 3). It also mentions an optional normalization inside the block; the reference \`Mamba\` module has none. Neither the outer normalization nor the residual is computed here.`,
    },
    {
      id: 'generation',
      title: 'One token at a time',
      body: `
To generate text, the block does not need the earlier tokens again. It keeps two things per layer: the last $d_{conv}$ inputs of the convolution, and the scan state. Both have a fixed size, however long the sequence gets.

The reference code does this in a method called \`step\`. Here too, running token by token gives the same outputs as processing the whole sequence, up to rounding.

This says what is stored. It says nothing on its own about which model is more accurate or faster on your hardware.`,
      labId: 'mamba-block',
      tryThis:
        'Press "Output projection" and change the position. The stored state keeps the shapes [4, 8] and [8, 4] at every position.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'inner-width',
      question:
        'With d_model = 256 and expand = 2, how many numbers per position does the input projection produce?',
      answer: 1024,
      tolerance: 0.001,
      explanation: 'The inner width is 2 × 256 = 512, and the projection makes two halves of it.',
    },
    {
      kind: 'choice',
      id: 'causal',
      question: 'You change the input at position 4. Which outputs of the block can change?',
      options: ['Every position', 'Position 4 and later', 'Position 4 and earlier'],
      answer: 1,
      explanation:
        'The convolution and the scan both look only backwards, and the other operations work on one position at a time.',
    },
    {
      kind: 'choice',
      id: 'stored',
      question: 'What does a Mamba layer carry from one token to the next during generation?',
      options: [
        'A key and a value for every earlier token',
        'The recent convolution inputs and the scan state',
        'Only the output vector of the previous token',
      ],
      answer: 1,
      explanation:
        'A window of d_conv inputs for the convolution and a state of size [D_inner, N] for the scan.',
    },
  ],
  references: [
    {
      title: 'Gu and Dao, Mamba: Linear-Time Sequence Modeling with Selective State Spaces (2023)',
      url: 'https://arxiv.org/abs/2312.00752',
      note: 'Section 3.4 and Figure 3: the block, the expansion factor, SiLU, and normalization and residual connections around it. Section 3.6: the rank of the Δ projection and the range of the initial step sizes.',
    },
    {
      title: 'state-spaces/mamba, mamba_ssm/modules/mamba_simple.py',
      url: 'https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py',
      note: 'The Mamba module followed here: layer shapes, initialisation, forward without the fused kernels, and step.',
    },
  ],
};
