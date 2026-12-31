import type { LessonDefinition } from '../../types';
import { attributionEquations } from '../../equations/interpretability';

export const lesson: LessonDefinition = {
  slug: 'attribution',
  objectives: [
    'Compute gradient times input, occlusion and integrated gradients, and say what each measures',
    'Check completeness and explain the role of the baseline',
    'Recognise when a gradient hides an input that matters',
  ],
  sections: [
    {
      id: 'the-question',
      title: 'How much of this output came from each input?',
      body: `
An **attribution** gives every input a number for one output on one example. There are many ways to define it.

- **Gradient times input**: the slope at this input, times the input value.
- **Occlusion**: reset one input to a reference value and see how far the output moves.
- **Integrated gradients**: average the slope along the straight line from a **baseline** to the input, then multiply by the difference.

In this lab you also know the rule that made the labels, so you can check which inputs a method picks out. Remember that a method describes the **network**, which only approximates the rule.`,
      equations: attributionEquations,
      labId: 'attribution',
      tryThis:
        'On example 72, signal gets a positive share and left and right negative ones, because left × right is negative here. shadow and noise get much smaller shares, though not exactly 0.',
    },
    {
      id: 'saturation',
      title: 'A flat output hides what mattered',
      body: `
Near 0 or 1 the probability curve is almost level. The slope there is close to 0, so gradient times input is close to 0 for every input, even one that carried the output all the way up.

Integrated gradients adds up slopes along the whole path, including the steep part. It also satisfies **completeness**: the attributions add up to $F(\\mathbf{x}) - F(\\mathbf{x}')$. In the lab the integral is a sum of $m$ terms, so the two agree only approximately, and more closely as $m$ grows.`,
      labId: 'attribution',
      labConfig: { example: 15 },
      tryThis:
        'Example 16 has probability about 0.99998. Gradient times input gives signal less than 0.001, while integrated gradients gives it about 0.74 and occlusion about 0.63. Then set the integration steps to 2 and watch the gap.',
    },
    {
      id: 'choices',
      title: 'The baseline and the method are choices',
      body: `
The baseline stands for "no information". An input equal to its baseline value gets zero from integrated gradients, however important the network finds it. With a different baseline you ask a different question and get different shares.

Occlusion changes one input at a time. When two inputs act together, as left and right do, removing either one destroys the joint effect, so both are credited with all of it and the shares can add up to far more than the output changed.

None of these methods tells you what would happen if something changed in the world. They probe a function.`,
      labId: 'attribution',
      labConfig: { example: 47 },
      tryThis:
        'On example 48, occlusion gives left and right about 0.89 each, although the whole difference to explain is about 0.65. Then switch the baseline to Mean and to Example and compare.',
      advanced: `
A convincing picture is weak evidence. Adebayo and others tested saliency methods for images by randomising the model's weights, and separately its training labels. Some methods produced nearly the same maps afterwards, so those maps could not have been reporting what the model had learned. It is a test worth running on any new explanation method.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'ig-product',
      question:
        'F(x₁, x₂) = x₁x₂, the baseline is (0, 0) and the input is (3, 4). What does integrated gradients give x₁?',
      answer: 6,
      tolerance: 0.001,
      explanation:
        'Along the path the input is (3α, 4α), and ∂F/∂x₁ = 4α averages to 2. Times (3 − 0) gives 6. x₂ also gets 6, and together they make 12 = F(3, 4) − F(0, 0).',
    },
    {
      kind: 'choice',
      id: 'saturated',
      question:
        'Gradient times input is about 0 for every input of a confident prediction. What can you conclude?',
      options: [
        'The inputs did not influence the prediction',
        'The output is locally flat, which says little about how it got there',
        'The network ignores its inputs for this class',
      ],
      answer: 1,
      explanation:
        'The gradient is a local quantity. At a saturated output it is small whatever the path to it looked like.',
    },
  ],
  references: [
    {
      title: 'Axiomatic Attribution for Deep Networks (Sundararajan, Taly and Yan, 2017)',
      url: 'https://arxiv.org/abs/1703.01365',
      note: 'Defines integrated gradients, proves completeness, discusses baselines and the saturation example 1 − ReLU(1 − x).',
    },
    {
      title: 'Visualizing and Understanding Convolutional Networks (Zeiler and Fergus, 2013)',
      url: 'https://arxiv.org/abs/1311.2901',
      note: 'Occlusion: cover parts of an image and watch the classifier’s output.',
    },
    {
      title: 'Sanity Checks for Saliency Maps (Adebayo and others, 2018)',
      url: 'https://arxiv.org/abs/1810.03292',
      note: 'Randomisation tests showing that some saliency methods do not depend on the model or data as assumed.',
    },
  ],
  lastReviewed: '2026-12-30',
};
