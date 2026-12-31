import type { LessonDefinition } from '../../types';
import { bceEquations, crossEntropyEquations, nllEquations } from '../../equations/losses';

export const lesson: LessonDefinition = {
  slug: 'cross-entropy',
  objectives: [
    'Compute binary and categorical cross entropy from a probability',
    'Use the gradient p − y to predict which way each logit moves',
    'Explain how negative log-likelihood, log-softmax and cross entropy fit together',
    'Say why libraries take logits instead of probabilities',
  ],
  sections: [
    {
      id: 'surprise',
      title: 'Charge for surprise',
      body: `
A classifier gives each possible answer a probability. A good loss charges little when the true answer got a high probability and a lot when it got a low one. *Cross entropy* charges $-\\ln p$, where $p$ is the probability of what actually happened.

The charge for $p = 0.9$ is about $0.105$, for $p = 0.5$ about $0.693$, and for $p = 0.01$ about $4.605$. It has no upper limit as $p$ approaches 0.

With two classes, the model outputs one number: a *logit* $z$. The sigmoid turns it into $p = 1/(1 + e^{-z})$, the probability of label 1. This is *binary cross entropy*.`,
      equations: bceEquations,
      labId: 'loss-bce',
      tryThis:
        'Choose "Confident and wrong". The logit is −6 and the label is 1, so p is about 0.0025 and the loss about 6.0. The gradient for the logit is −0.9975, close to its limit of −1.',
    },
    {
      id: 'many-classes',
      title: 'Many classes: softmax first',
      body: `
With more classes there is one logit per class, and [softmax](/learn/softmax) turns them into probabilities. *Categorical cross entropy* is $-\\ln$ of the probability of the target class.

For logits $[2, 1, 0]$ the probabilities are about $0.665$, $0.245$ and $0.090$. If the first class is correct the loss is $-\\ln 0.665 = 0.408$.

The gradient for each logit is $p_i - y_i$, where $y_i$ is 1 for the target and 0 otherwise. Here that is $-0.335$, $0.245$ and $0.090$. A gradient descent step raises the correct logit and lowers the others, most strongly the ones that were wrongly favoured.`,
      equations: crossEntropyEquations,
      labId: 'loss-cross-entropy',
      tryThis:
        'The loss is 0.4076 with target cat. Change the target to dog and it becomes 1.4076. It rose by exactly 1, the difference between the two logits.',
      advanced: `
Why $p - y$: write the loss as $L = \\ln\\sum_j e^{z_j} - z_t$. The derivative of the first term with respect to $z_i$ is $e^{z_i}/\\sum_j e^{z_j} = p_i$. The derivative of the second is 1 when $i = t$ and 0 otherwise.`,
    },
    {
      id: 'likelihood',
      title: 'Negative log-likelihood',
      body: `
The *likelihood* of a dataset is the probability the model gives to all the labels together. For independent examples it is a product, and its logarithm is a sum. Maximising it is the same as minimising the sum of $-\\ln p$ over the examples: the *negative log-likelihood* (NLL).

So cross entropy with a single correct class is NLL. Libraries often split it in two steps: *log-softmax* produces log-probabilities, then NLL picks the entry of the target and flips its sign. In PyTorch, \`nll_loss\` after \`log_softmax\` gives the same number as \`cross_entropy\`.`,
      equations: nllEquations,
      labId: 'loss-nll',
      tryThis:
        'With target dog the loss is 1.5460, the same as the cross entropy beside it. Change the target to cat and both become 0.5460.',
    },
    {
      id: 'stability',
      title: 'Work from logits',
      body: `
Computing a probability first and then its logarithm breaks at large logits. In 64-bit arithmetic the sigmoid of $40$ rounds to exactly 1, and $\\ln(1 - 1)$ is $-\\infty$.

The fix is algebra. With $\\mathrm{softplus}(x) = \\ln(1 + e^x)$, binary cross entropy is $y\\,\\mathrm{softplus}(-z) + (1 - y)\\,\\mathrm{softplus}(z)$. For many classes it is $\\ln\\sum_j e^{z_j} - z_t$, computed after subtracting the largest logit.

This is why loss functions such as \`binary_cross_entropy_with_logits\` and \`cross_entropy\` take raw logits. Applying softmax or sigmoid yourself before them is a common bug.`,
      labId: 'loss-bce',
      labConfig: { logit: 40, label: '0' },
      tryThis:
        'The naive loss here is Infinity and the stable one is 40. Lower the logit to 10 with the Logit slider and the two agree.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'quarter',
      question:
        'The model gives the correct class probability 0.25. What is the cross entropy, in nats?',
      answer: 1.386,
      tolerance: 0.01,
      explanation: '−ln 0.25 = ln 4, about 1.386.',
    },
    {
      kind: 'choice',
      id: 'gradient-sign',
      question: 'For the target class, which sign does the gradient of its logit have?',
      options: [
        'Positive, so a descent step lowers it',
        'It depends on which class is largest',
        'Negative or zero, so a descent step raises it',
      ],
      answer: 2,
      explanation: 'The gradient is p − 1, which is never above 0. Gradient descent subtracts it.',
    },
    {
      kind: 'choice',
      id: 'double-softmax',
      question: 'You pass softmax probabilities into a function that expects logits. What happens?',
      options: [
        'Softmax is applied twice, which flattens the distribution and weakens learning',
        'Nothing changes, because softmax of probabilities returns them unchanged',
        'The function raises an error because the inputs add to 1',
      ],
      answer: 0,
      explanation:
        'The function treats values between 0 and 1 as logits, so the probabilities it computes are much closer to uniform. No error is raised.',
    },
  ],
};
