import type { LessonDefinition } from '../../types';
import { attentionExplanationEquations } from '../../equations/interpretability';

export const lesson: LessonDefinition = {
  slug: 'attention-is-not-explanation',
  objectives: [
    'Show two ways a weight map can mislead about what drove an output',
    'Summarise what two well-known papers argued, without overstating either',
    'Name a test you would run before trusting an attention pattern',
  ],
  sections: [
    {
      id: 'same-output',
      title: 'Different weights can give the same output',
      body: `
An attention head hands on only one thing per query: the weighted sum of value vectors. The weights themselves are not passed along.

With four tokens and value vectors of two numbers, there is a direction in which you can move the weights so that the sum does not change at all, while their total stays 1. Which token has the most weight can change on the way.

So for this output, "it looked mostly at token A" and "it looked mostly at token B" can both be said of computations that are identical from that point on.`,
      equations: attentionExplanationEquations,
      labId: 'attention-patterns',
      tryThis:
        'At the default shift of 1 the second weights are 0.2, 0.5, 0, 0.3: token B leads instead of token A, token C gets nothing, and the output is still (0.2, 0.2).',
    },
    {
      id: 'silent',
      title: 'A large weight can carry almost nothing',
      body: `
What a token adds is its weight **times its value vector**. If the value is close to zero, a weight near 1 adds almost nothing to the sum. Attention heads can use such a token as a place to put weight they do not want to use elsewhere.

The weight still has an effect, because all weights share a total of 1. That is why "remove this token" needs a definition: dropping its term and rescaling the other weights are different experiments with different results.`,
      labId: 'attention-patterns',
      labConfig: { view: 'quiet' },
      tryThis:
        'With the filler score at 4 it holds about 0.91 of the weight and contributes nothing. Compare the two removal rows.',
    },
    {
      id: 'debate',
      title: 'What the research did and did not settle',
      body: `
Jain and Wallace (2019) studied recurrent networks with attention on several text tasks. They found that attention weights often agreed weakly with other importance measures, and that very different weights could be constructed that gave nearly the same predictions. Their title was "Attention is not Explanation".

Wiegreffe and Pinter replied with "Attention is not not Explanation". They argued that the conclusion depends on what you mean by explanation, that weights swapped in one example at a time do not show that any trained model would produce them, and they proposed tests of their own.

A careful summary: attention weights show how values are mixed. Whether they explain a prediction is something to test for a particular model and task, for instance by ablation or against a uniform-weight baseline. The toys above show what is **possible**, not how often it happens.`,
      labId: 'attention-patterns',
      labConfig: { view: 'untrained' },
      tryThis:
        'Change the seed a few times. These maps come from random numbers, yet some look as if they mean something.',
    },
  ],
  checks: [
    {
      kind: 'choice',
      id: 'weight-zero-value',
      question:
        'A token receives weight 0.9 and its value vector is zero. What does it add to the output sum?',
      options: ['90% of the output', 'Nothing', 'It depends on the other weights'],
      answer: 1,
      explanation:
        '0.9 times the zero vector is zero. The weight does limit the others to 0.1 in total.',
    },
    {
      kind: 'numeric',
      id: 'same-sum',
      question:
        'Value vectors are (1, 0), (0, 1), (−1, 0), (0, −1) and the weights are 0.3, 0.4, 0.1, 0.2. What is the first component of the output?',
      answer: 0.2,
      tolerance: 0.001,
      explanation:
        '0.3 × 1 + 0.4 × 0 + 0.1 × (−1) + 0.2 × 0 = 0.2, the same as with weights 0.4, 0.3, 0.2, 0.1.',
    },
  ],
  references: [
    {
      title: 'Attention is not Explanation (Jain and Wallace, 2019)',
      url: 'https://arxiv.org/abs/1902.10186',
      note: 'Weak agreement between attention and other importance measures, and alternative attention distributions with similar predictions.',
    },
    {
      title: 'Attention is not not Explanation (Wiegreffe and Pinter, 2019)',
      url: 'https://arxiv.org/abs/1908.04626',
      note: 'Challenges the assumptions of that study and proposes tests including a uniform-weight baseline and model-consistent adversarial training.',
    },
  ],
  lastReviewed: '2026-12-30',
};
