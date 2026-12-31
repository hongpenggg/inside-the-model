import type { LessonDefinition } from '../../types';
import { softmaxEquations } from '../../equations/probability';

export const lesson: LessonDefinition = {
  slug: 'softmax',
  objectives: [
    'Turn a list of scores into a probability distribution by hand',
    'Predict what temperature does to the result',
    'Explain why softmax subtracts the largest logit before exponentiating',
  ],
  sections: [
    {
      id: 'distributions',
      title: 'Scores are not probabilities',
      body: `
A classifier that has to choose between a cat, a dog and a fox produces one score for each, such as $[2, 1, 0]$. These raw scores are called *logits*. They can be negative, and they do not add to anything in particular.

A *probability distribution* over the same three classes is a list of numbers that are all zero or more and add to exactly 1. *Softmax* turns the first kind of list into the second.

You exponentiate each logit, which makes every value positive, then divide each by the sum. For $[2, 1, 0]$ the exponentials are about $7.39$, $2.72$ and $1$. Their sum is $11.11$, so the probabilities are $0.665$, $0.245$ and $0.090$.

Only differences between logits matter. Adding the same number to every logit multiplies every exponential by the same factor, and the division removes it.`,
      equations: [softmaxEquations[0]!],
      labId: 'softmax',
      tryThis:
        'Add a class. It starts with logit 0, and every other probability drops to make room, because the total has to stay 1.',
    },
    {
      id: 'temperature',
      title: 'Temperature sets how decisive the result is',
      body: `
Before exponentiating you can divide every logit by a number $T$, the *temperature*.

A small temperature stretches the gaps between logits, so the largest one takes almost all of the probability. A large temperature shrinks the gaps, so the classes come out nearly equal. Temperature never changes which class is largest.

Language models expose this setting when they choose the next token. Low temperature gives repetitive, predictable text. High temperature gives more varied text with more mistakes.`,
      labId: 'softmax',
      tryThis:
        'With the logits at 2, 1 and 0, move the temperature from 1 to 0.5. The probability of cat rises from 0.665 to 0.867.',
    },
    {
      id: 'log-and-entropy',
      title: 'Log probabilities and entropy',
      body: `
Models usually work with the logarithm of a probability. A probability of 1 has logarithm 0, and smaller probabilities have more negative logarithms. Multiplying probabilities becomes adding logarithms, which avoids products so small that they round to zero.

*Entropy* measures how spread out a distribution is. It is the average of $-\\log p_i$, weighted by $p_i$. It is 0 when one class has all the probability, and reaches its largest value, $\\log n$, when $n$ classes are equally likely.`,
      equations: [softmaxEquations[1]!, softmaxEquations[2]!],
      labId: 'softmax',
      labConfig: { logits: [1, 1, 1] },
      tryThis:
        'All three logits are equal, so the entropy is log 3, about 1.099 nats. Raise one logit to 6 and watch it fall close to 0.',
    },
    {
      id: 'stability',
      title: 'The formula as written can fail',
      body: `
Computers store numbers with limited range. In 64-bit arithmetic, $e^{709}$ can still be stored but $e^{710}$ becomes Infinity. If even one logit is that large, the sum is Infinity and that class's probability is Infinity over Infinity, which is \`NaN\`, "not a number".

The fix is to subtract the largest logit from all of them first. The probabilities are mathematically unchanged, the largest exponential is now exactly 1, and nothing can overflow. Libraries such as NumPy do not do this for you in a handwritten softmax.`,
      labId: 'softmax',
      labConfig: { shift: 1000 },
      tryThis:
        'The logits are 1002, 1001 and 1000. Read the two tables: the naive one is all NaN, the stable one gives the same probabilities as for 2, 1 and 0.',
      advanced: `
The 16-bit format float16 overflows above 65,504, which is about $e^{11.1}$, so a logit of 12 is already too large for the naive form there. The other common 16-bit format, bfloat16, reaches about $e^{88}$ but keeps fewer digits.

The same trick gives a stable logarithm of a sum of exponentials, usually called \`logsumexp\`: $\\log \\sum_j e^{z_j} = m + \\log \\sum_j e^{z_j - m}$.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'two-class',
      question:
        'Two classes have logits ln 3 and 0, and T = 1. What is the probability of the first?',
      answer: 0.75,
      tolerance: 0.001,
      explanation: 'The exponentials are 3 and 1. The sum is 4, so the first class gets 3 / 4.',
    },
    {
      kind: 'choice',
      id: 'shift',
      question: 'You add 5 to every logit. What happens to the probabilities?',
      options: [
        'They all move closer to 1 / n',
        'The largest one grows',
        'They do not change at all',
      ],
      answer: 2,
      explanation:
        'Every exponential is multiplied by the same factor, which cancels when you divide by the sum.',
    },
    {
      kind: 'choice',
      id: 'cold',
      question: 'What happens as the temperature approaches 0?',
      options: [
        'Nearly all probability goes to the largest logit',
        'Every class becomes equally likely',
        'The largest and smallest classes swap places',
      ],
      answer: 0,
      explanation:
        'Dividing by a tiny number makes the gaps between logits huge, so the largest exponential dominates the sum.',
    },
  ],
};
