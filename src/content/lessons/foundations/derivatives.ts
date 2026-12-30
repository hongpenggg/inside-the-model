import type { LessonDefinition } from '../../types';
import { derivativeEquations } from '../../equations/calculus';

export const lesson: LessonDefinition = {
  slug: 'derivatives',
  objectives: [
    'Read a derivative as the slope of the tangent line',
    'Estimate a derivative with forward and central differences and judge the error',
    'Recognise points where a function has no derivative',
  ],
  sections: [
    {
      id: 'slope',
      title: 'How fast does the output move?',
      body: `
Take a function such as $f(x) = x^2$ and stand at $x = 1$. If you move a little to the right, the output goes up. The question is how much it goes up for each unit you move.

At $x = 1.01$ the output is $1.0201$. You moved $0.01$ and the output moved $0.0201$, about twice as far. Smaller moves give a ratio even closer to $2$. That limiting ratio is the *derivative*, written $f'(x)$ or $\\frac{df}{dx}$.

On a graph, the derivative is the slope of the *tangent line*, the straight line that matches the curve best at that point. A positive derivative means the curve is rising, a negative one means it is falling, and zero means it is momentarily flat.

Training a model asks this question about every weight: if this number goes up a little, does the error go up or down, and how fast?`,
    },
    {
      id: 'estimating',
      title: 'Rules and estimates',
      body: `
For many functions, rules give an exact formula for the derivative. The derivative of $x^n$ is $n x^{n-1}$, of $\\sin x$ is $\\cos x$, and of $e^x$ is $e^x$ itself. The derivative of a sum is the sum of the derivatives.

You can also estimate a derivative using only values of the function. Step a distance $h$ to the right and divide the change in $f$ by $h$. This is the *forward difference*. The line through the two points is called a *secant*.

The *central difference* steps to both sides and divides by $2h$. It costs one more evaluation and is usually far more accurate.`,
      equations: derivativeEquations,
      labId: 'derivative-explorer',
      labConfig: { fn: 'cube', x: 1, h: 0.5 },
      tryThis:
        'With h = 0.5, the central estimate is 3.25 and the exact slope is 3. Switch to Forward to get 4.75. Then make h about ten times smaller under each method and see which error falls faster.',
      advanced: `
Making $h$ smaller does not help forever. A computer stores about 16 significant digits, so when $h$ is tiny, $f(x+h)$ and $f(x)$ agree in most of them and subtracting leaves mostly rounding noise. Dividing by $h$ magnifies it. The preset **h too small** shows this.

For central differences in double precision, $h$ around $10^{-5}$ is a good compromise. Code that trains models does not estimate derivatives this way, since it would need two evaluations per weight. It uses the [chain rule](/learn/chain-rule), and finite differences serve as a check that the result is right.`,
    },
    {
      id: 'no-derivative',
      title: 'Where there is no derivative',
      body: `
A derivative exists only if the slope settles to one value. $|x|$ at $0$ has slope $-1$ from the left and $1$ from the right, so it has none. Software still needs a number there and picks one, often $0$. Any value from $-1$ to $1$ is called a *subgradient*.

ReLU, $\\max(0, x)$, is used in many networks and has the same kind of corner at $0$. In practice inputs land exactly there rarely, and using $0$ works.

$1/x$ at $0$ is a different case. The function has no value there, so there is nothing to differentiate. $\\sqrt{x}$ at $0$ has a value, but its tangent is vertical and its slope is not a finite number.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'exact-slope',
      question: "For f(x) = x³, what is f'(2)?",
      answer: 12,
      tolerance: 0.001,
      explanation: 'The derivative of x³ is 3x², and 3 × 2² = 12.',
    },
    {
      kind: 'numeric',
      id: 'forward',
      question: 'Estimate the slope of x² at x = 3 with a forward difference and h = 0.5.',
      answer: 6.5,
      tolerance: 0.001,
      explanation: '(3.5² − 3²) / 0.5 = (12.25 − 9) / 0.5 = 6.5. The exact slope is 6.',
    },
    {
      kind: 'choice',
      id: 'corner',
      question: 'The central difference of |x| at 0 is 0 for every h. What does that tell you?',
      options: [
        'The derivative of |x| at 0 is exactly 0',
        'The two sides cancel, though there is no derivative',
        'The function is flat in a small region around 0',
      ],
      answer: 1,
      explanation:
        'The slopes are −1 on the left and 1 on the right. The central difference averages them, which hides the corner.',
    },
  ],
};
