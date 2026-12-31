import type { LessonDefinition } from '../../types';
import { hingeEquations, maeEquations, mseEquations } from '../../equations/losses';

export const lesson: LessonDefinition = {
  slug: 'regression-losses',
  objectives: [
    'Compute mean squared error and mean absolute error by hand',
    'Say how each loss reacts to one very wrong prediction, and why',
    'Explain why hinge loss stops caring about an example',
  ],
  sections: [
    {
      id: 'one-number',
      title: 'A loss turns mistakes into one number',
      body: `
A model makes predictions, and you have the values it should have produced. The *residual* of one example is prediction minus target, $\\hat{y} - y$. A *loss function* turns all the residuals into one number that training can lower.

Adding the residuals is no good, because a miss of $+3$ and a miss of $-3$ would cancel. You have to remove the sign first. Squaring and taking the absolute value are the two usual ways.

*Mean squared error* (MSE) averages the squares. For residuals $1, 1, -1.5, 0.5, 0.5$ the squares are $1, 1, 2.25, 0.25, 0.25$, and their mean is $0.95$.`,
      equations: mseEquations,
      labId: 'loss-mse',
      tryThis:
        'Drag prediction 3 from 1.5 down to 0. Its residual doubles from −1.5 to −3, its square grows four times as large, its gradient doubles from −0.6 to −1.2, and the loss rises from 0.95 to 2.3.',
    },
    {
      id: 'absolute-error',
      title: 'Absolute error and outliers',
      body: `
*Mean absolute error* (MAE) averages the distances $|\\hat{y} - y|$. For the same five residuals it is $0.9$.

The difference shows when one example is far off. An *outlier* with residual $-6$ adds $36$ to the sum of squares but only $6$ to the sum of distances. Under MSE that single point can be most of the loss, and the model is pushed to fix it even at the expense of the others.

The gradients say the same thing. Under MSE the push on a prediction grows with its error. Under MAE every miss pushes with the same size, $1/n$.`,
      equations: maeEquations,
      labId: 'loss-mae',
      labConfig: { predictions: [1.5, -1.5, 3.5, 0.5, -4] },
      tryThis:
        'The outlier is example 5. It is 97% of the MSE and 75% of the MAE. Drag its prediction down to −6 and MSE goes from 7.4 to 13, while MAE goes from 1.6 to 2.',
      advanced: `
If you must predict one constant for a whole set of targets, MSE is smallest at their **mean** and MAE is smallest at their **median**. That is another way to see the effect of outliers: one extreme value moves a mean much more than a median.

MAE has a corner at residual $0$, where the derivative does not exist. Any slope between $-1/n$ and $1/n$ is a valid *subgradient* there. This site uses $0$. The **Huber loss** is a common compromise: squared near zero and linear far from it.`,
    },
    {
      id: 'hinge',
      title: 'A classical comparison: hinge loss',
      body: `
Regression losses keep asking for the prediction to equal the target. A classifier only has to be on the right side. *Hinge loss*, used by support vector machines, takes a score $s$ and a label $y$ of $-1$ or $+1$.

The product $ys$ is the *margin*. It is positive when the sign of the score is right. The loss is $\\max(0, 1 - ys)$: once the margin reaches 1, the example costs nothing and its gradient is 0, so training ignores it.

[Cross entropy](/learn/cross-entropy), the usual choice for neural networks, never becomes exactly flat.`,
      equations: hingeEquations,
      labId: 'loss-hinge',
      tryThis:
        'With label +1 and score 0.4 the loss is 0.6. Raise the score to 1 and it reaches 0. Raise it to 3 and nothing changes.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'mse-by-hand',
      question: 'Predictions are [3, 5] and targets are [1, 8]. What is the mean squared error?',
      answer: 6.5,
      tolerance: 0.001,
      explanation: 'The residuals are 2 and −3. Their squares are 4 and 9, with mean 6.5.',
    },
    {
      kind: 'choice',
      id: 'outlier',
      question:
        'One target in a dataset is recorded 100 times too large. Which loss moves the fit less?',
      options: [
        'Mean squared error, because squaring smooths it',
        'Mean absolute error, because its push does not grow with the miss',
        'Both move it by the same amount',
      ],
      answer: 1,
      explanation:
        'Under MAE the gradient has the same size for every miss. Under MSE it grows with the residual, so the bad record pulls much harder.',
    },
    {
      kind: 'choice',
      id: 'hinge-flat',
      question: 'With hinge loss, which example has a gradient of 0?',
      options: ['Label +1 with score 2', 'Label +1 with score 0.5', 'Label −1 with score 2'],
      answer: 0,
      explanation:
        'Its margin is 2, past the required 1. The second is inside the margin and the third is on the wrong side.',
    },
  ],
};
