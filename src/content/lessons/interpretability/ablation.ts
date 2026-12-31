import type { LessonDefinition } from '../../types';
import { ablationEquations } from '../../equations/interpretability';

export const lesson: LessonDefinition = {
  slug: 'ablation',
  objectives: [
    'Measure the effect of removing a unit or input with zero or mean replacement',
    'Recognise redundancy that one-at-a-time ablation misses',
    'State what an ablation result does and does not imply',
  ],
  sections: [
    {
      id: 'remove-and-measure',
      title: 'Take something out and see what breaks',
      body: `
Observing a unit does not tell you whether the network needs it. **Ablation** intervenes: overwrite the unit's value, recompute everything after it, and compare loss, accuracy and outputs. Nothing is retrained.

You must choose what to write instead. **Zero** is the obvious choice. The **mean** of the unit over the training data removes its variation but keeps its typical level, so later layers still see a familiar input.`,
      equations: ablationEquations,
      labId: 'ablation',
      tryThis:
        'Switch off unit 1 alone. Held-out accuracy falls from 98% to 57%, and you can see which part of the decision boundary it was responsible for.',
    },
    {
      id: 'zero-or-mean',
      title: 'The replacement value changes the answer',
      body: `
In the two-input network with the default seed, units 4 and 5 barely change from one example to the next. Zeroing both costs more than half of the accuracy. Replacing both with their means costs nothing.

Both numbers are correct. They answer different questions. A nearly constant unit acts like part of the bias: zeroing it shifts every output, while mean replacement removes only the small variation. Report which one you used.`,
      labId: 'ablation',
      labConfig: { removed: ['1:3', '1:4'] },
      tryThis: 'Switch between Zero and Mean and read the two accuracy figures.',
    },
    {
      id: 'redundancy',
      title: 'Two parts can cover for each other',
      body: `
Here one hidden unit has been split into two identical copies, each with half of the outgoing weight. The network computes exactly the same function.

Remove one copy and, with zero replacement, held-out accuracy does not fall. Remove both and it falls from 97% to 62%. A ranking that removes one unit at a time would call each copy unimportant.

This network was built by hand to make the point cleanly. Trained networks can also carry overlapping parts, and finding them means removing sets, whose number grows quickly with the size of the set.`,
      labId: 'ablation',
      labConfig: { network: 'redundant', removed: ['1:2', '1:6'] },
      tryThis:
        'Restore one of the two copies and watch the accuracy return. Then switch to Mean: one copy now costs about 3 points and both cost about 23.',
      advanced: `
Morcos and others used ablation to study how much networks depend on single directions. In their experiments, networks that generalised better depended on them less, and how selective a unit was for a class was a poor guide to how much the network needed it.`,
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'redundant',
      question:
        'Removing unit A alone changes nothing, and so does removing unit B alone. What follows?',
      options: [
        'Neither unit plays any part in the output',
        'Removing both will also change nothing',
        'You do not yet know what removing both will do',
      ],
      answer: 2,
      explanation:
        'Each may be able to stand in for the other. Only removing them together tells you.',
    },
    {
      kind: 'numeric',
      id: 'mean-value',
      question:
        'A unit takes the values 0.2, 0.6 and 1.0 on three training examples. What does mean ablation write in its place?',
      answer: 0.6,
      tolerance: 0.001,
      explanation: '(0.2 + 0.6 + 1.0) / 3 = 0.6. Zero ablation would write 0.',
    },
  ],
  references: [
    {
      title: 'On the importance of single directions for generalization (Morcos and others, 2018)',
      url: 'https://arxiv.org/abs/1803.06959',
      note: 'Uses ablation to measure reliance on single directions, and reports that class selectivity poorly predicts importance.',
    },
  ],
  lastReviewed: '2026-12-30',
};
