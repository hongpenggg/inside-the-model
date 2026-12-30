import type { LessonDefinition } from '../../types';
import { activationEquations } from '../../equations/interpretability';

export const lesson: LessonDefinition = {
  slug: 'inspecting-activations',
  objectives: [
    'Profile a unit: what it outputs across a dataset and which examples drive it most',
    'Compute and read a correlation between two units, including when it is undefined',
    'Say why two correlated values need not play the same part in a network',
  ],
  sections: [
    {
      id: 'watch-the-units',
      title: 'Start by writing down what each unit does',
      body: `
A trained network is a list of numbers. The most direct way to look inside is to run examples through it and record the value of every unit, its **activation**.

The networks in this module are tiny and are trained on synthetic data, so you also know the rule that made the labels. In the first one there are five inputs, and the label is 1 when **signal + 2 × left × right** is above 0. **shadow** is signal plus random jitter, and **noise** is noise. The rule never reads the last two.

A **profile** of a unit is its value across many examples: a histogram split by label, or the examples on which it is largest. It answers "what has this unit done on these inputs?". It does not answer what the unit is *for*.`,
      equations: [activationEquations[0]!],
      labId: 'activations',
      tryThis:
        'Look at the examples with the highest activation for unit 1, then for unit 2. Then change the weight seed to 2. The accuracy stays high, but "unit 1" is now a different thing: numbers on units carry no meaning between training runs.',
    },
    {
      id: 'moving-together',
      title: 'Correlation shows what moves together',
      body: `
Pearson correlation measures how close two lists of values come to a straight line. It runs from $-1$ to $1$. **Co-activation** asks a blunter question: how often are both above 0?

Correlation divides by the spread of each list. A unit that has the same value on every example has no spread, so its correlation with anything is **undefined**. This happens with ReLU units that never fire.

Correlation also ignores scale. A unit whose value changes only in the third decimal can have a correlation of 1.00 with a unit that swings from $-1$ to $1$.`,
      equations: [activationEquations[1]!],
      labId: 'activations',
      labConfig: { network: 'plane-relu', unit: '1:4', first: 0, second: 4 },
      tryThis:
        'Unit 5 of this ReLU network is 0 on every training example. Read the pair message, then look along its row of the matrix.',
    },
    {
      id: 'not-the-same-job',
      title: 'Correlated is not the same as doing the same job',
      body: `
In the five-input network, signal and shadow have a correlation of about 0.93. Both also correlate with the label, because signal is one of its causes.

Yet the network leans on only one of them. Replace signal by its mean on held-out examples and accuracy falls from 96.75% to 68.5%. Do the same to shadow and it falls to 96%.

So a correlation, between two units or between a unit and the answer, does not tell you that the network uses it. To learn that, you have to intervene, which is the subject of [ablation](/learn/ablation).`,
      labId: 'activations',
      labConfig: { group: 'inputs', first: 0, second: 3 },
      tryThis:
        'Compare the two accuracy figures under the scatter plot. Then select the signal and left cell: a correlation near 0, and both matter.',
      advanced: `
It is tempting to give each unit a name. Szegedy and others reported that, in the image networks they studied, random combinations of high-level units looked as interpretable as single units. Treat single units as one convenient set of directions among many, and a name for one as a hypothesis to test.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'constant-unit',
      question: 'A unit outputs 0 on every example. What is its correlation with another unit?',
      options: [
        '0, because they are unrelated',
        'Undefined, because its standard deviation is 0',
        '1, because a constant follows any line',
      ],
      answer: 1,
      explanation:
        'Pearson correlation divides by both standard deviations. One of them is zero, so there is no value to report.',
    },
    {
      kind: 'choice',
      id: 'use',
      question:
        'An input correlates strongly with the correct label. What does that show about a trained network?',
      options: [
        'The network must rely on this input',
        'The network cannot rely on this input',
        'Nothing yet: you need to change the input and watch the output',
      ],
      answer: 2,
      explanation:
        'shadow correlates with the label, and replacing it costs about one percentage point. A correlation in the data is not a fact about what the network computes.',
    },
  ],
  references: [
    {
      title: 'Visualizing and Understanding Convolutional Networks (Zeiler and Fergus, 2013)',
      url: 'https://arxiv.org/abs/1311.2901',
      note: 'Studies image networks by showing the patches that activate a feature map most strongly.',
    },
    {
      title: 'Intriguing properties of neural networks (Szegedy and others, 2013)',
      url: 'https://arxiv.org/abs/1312.6199',
      note: 'Reports no distinction between individual high-level units and random combinations of them in the networks studied.',
    },
  ],
  lastReviewed: '2026-12-30',
};
