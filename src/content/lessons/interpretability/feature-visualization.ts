import type { LessonDefinition } from '../../types';
import { featureVisualizationEquations } from '../../equations/interpretability';

export const lesson: LessonDefinition = {
  slug: 'feature-visualization',
  objectives: [
    'Describe gradient ascent on an input and why it needs a limit',
    'Compare an optimised input with the real examples that activate a unit most',
    'Say what an optimised input does not show',
  ],
  sections: [
    {
      id: 'turn-training-around',
      title: 'Change the input instead of the weights',
      body: `
Training holds the data fixed and moves the weights downhill on the loss. Now hold the weights fixed and move the **input** uphill on one unit's value. The same gradient machinery gives the direction.

Where you end up is an input that the unit responds to strongly. This is called **feature visualization**, or activation maximisation. For an image network the result is a picture; here it is a point in the plane, so you can see the whole surface it is climbing.`,
      equations: featureVisualizationEquations,
      labId: 'feature-visualization',
      tryThis:
        'Press Play to watch the paths climb unit 3. All four reach the dotted circle at a norm of 2, although the training points lie within about 1.3 of the origin.',
    },
    {
      id: 'limits',
      title: 'Without a limit there may be nothing to find',
      body: `
A weighted sum has no maximum: make the input longer and it keeps growing. A tanh unit does have a ceiling, but it only approaches it as the input moves off. So the search needs a restriction. This lab keeps the input inside a circle of radius $R$, the **norm limit**.

The answer depends on that choice. The data lie near the origin, so a generous limit produces inputs unlike anything the network was trained on. Its behaviour there was never checked against a label.

With images, the same problem shows up as noisy patterns that excite a unit strongly. Researchers add penalties and constraints to get readable pictures, and those choices shape what you see.`,
      labId: 'feature-visualization',
      labConfig: { radius: 4 },
      tryThis:
        'Compare the distance from the best optimised input to the nearest training example with R at 4 and at 0.8. It is about 2 at the loose limit and under 0.1 at the tight one.',
    },
    {
      id: 'next-to-data',
      title: 'Put real examples beside it',
      body: `
An optimised input tells you what **could** raise a unit. The examples that activate it most tell you what **did**, among those you have. Neither replaces the other.

The output logit is a case where the search is informative: every start climbs to the middle of the inner circle, which is where label 1 lives. For a hidden tanh unit the answer is often "anywhere far enough on one side of a line", and a single optimised point hides that.`,
      labId: 'feature-visualization',
      labConfig: { unit: 6 },
      tryThis:
        'Maximise the output logit. The best input is at about (0, 0), and its value of about 7.1 is a little above the largest on any training example, about 6.7.',
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'why-limit',
      question: 'Why does the search limit the length of the input?',
      options: [
        'Without a limit the input can move off indefinitely',
        'A limit makes the gradient exact',
        'A limit guarantees the result looks like the data',
      ],
      answer: 0,
      explanation:
        'Many units keep rising as the input grows. A limit makes the question well posed, but it does not make the answer resemble real data.',
    },
    {
      kind: 'numeric',
      id: 'project',
      question:
        'The input is (3, 4) and the norm limit is 1. What is the first component after projection?',
      answer: 0.6,
      tolerance: 0.001,
      explanation: 'The length is 5, so divide by 5 and multiply by 1: (0.6, 0.8).',
    },
  ],
  references: [
    {
      title:
        'Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps (Simonyan, Vedaldi and Zisserman, 2013)',
      url: 'https://arxiv.org/abs/1312.6034',
      note: 'Gradient ascent on the input image with an L2 penalty to visualise class scores.',
    },
  ],
  lastReviewed: '2026-12-30',
};
