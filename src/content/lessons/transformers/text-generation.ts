import { countModelEquation, temperatureEquation } from '../../equations/inference';
import type { LessonDefinition } from '../../types';

export const lesson: LessonDefinition = {
  slug: 'text-generation',
  objectives: [
    'Describe the generation loop: predict, choose, append, repeat',
    'Say what temperature and top-k change and what they leave alone',
    'Explain why a model cannot see tokens after the one it is predicting',
  ],
  sections: [
    {
      id: 'loop',
      title: 'One token at a time',
      body: `
A causal language model does one thing: given some tokens, it gives a score to every token in its vocabulary as a candidate for the next one. These scores are the *logits*.

To write text, you pick one token from those scores, append it to the input and run the model again. This is *autoregressive generation*. A choice made early is input to every later step.

The model is only given its **context window**, the most recent tokens up to a fixed number. What falls out of the window cannot affect the prediction.

The lab below uses a model small enough to read in full. It counts which word followed the last one or two words in eight short sentences. It is deterministic and it is not a trained neural language model, but the loop around it is the same.`,
      equations: [countModelEquation],
      labId: 'text-generation',
      tryThis:
        'With the prompt "the cat", three tokens share the top spot, each with 30.9%: the full stop, "sat" and "chased". Set the context window to 1 and watch the prediction change, because the model can now see only "cat".',
    },
    {
      id: 'choosing',
      title: 'Greedy choice, temperature and top-k',
      body: `
**Greedy** decoding always takes the highest logit. It is repeatable, but it can fall into loops.

**Sampling** draws a token at random according to its probability. **Temperature** divides the logits before softmax. Below 1 the likely tokens gain probability, above 1 the unlikely ones do. The ranking never changes.

**Top-k** sampling keeps the $k$ most likely tokens, renormalises them and draws from those. **Top-p**, or nucleus sampling, keeps the smallest set of most likely tokens whose probabilities add up to at least $p$, so the number kept varies from step to step.`,
      equations: [temperatureEquation],
      labId: 'text-generation',
      labConfig: { temperature: 0.5 },
      tryThis:
        'Move the temperature from 0.5 to 2 with the prompt "the cat". The top probability falls from 33.3% to 21.4%, and the rare tokens take up the difference.',
      advanced: `
A draw uses one uniform number $u$ between 0 and 1. Lay the probabilities end to end on a line of length 1 and take the token whose piece contains $u$. The lab takes $u$ from a seeded generator, so the same seed and settings give the same text.`,
    },
    {
      id: 'future',
      title: 'Why the future is invisible',
      body: `
During generation the next token does not exist yet, so there is nothing to look at.

During training the whole sentence is already there, and the model predicts every position in one pass. A [causal mask](/learn/causal-masking) stops position $i$ from attending to any position after $i$. Without it, the model could read the answer it is meant to predict, and what it learned would fail at generation time.

The mask adds $-\\infty$ to the forbidden scores before softmax, which gives them a weight of exactly 0.`,
      labId: 'text-generation',
      labConfig: { prompt: 'a dog sat on the' },
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'top-k',
      question:
        'Three tokens have probabilities 0.6, 0.3 and 0.1. With top-k = 2, what is the probability of the first? Give two decimals.',
      answer: 0.67,
      tolerance: 0.006,
      explanation: 'The third token is removed and the rest are renormalised: 0.6 / 0.9 = 0.667.',
    },
    {
      kind: 'choice',
      id: 'temperature',
      question: 'You lower the temperature from 1 to 0.2. What happens to the most likely token?',
      options: [
        'It gains probability and stays the most likely',
        'It loses probability to the other tokens',
        'A different token can become the most likely',
      ],
      answer: 0,
      explanation:
        'Dividing all logits by the same positive number keeps their order and widens the gaps between them.',
    },
    {
      kind: 'choice',
      id: 'mask',
      question: 'Why is a causal mask needed during training?',
      options: [
        'The later tokens have not been written yet',
        'The later tokens are present and would give the answer away',
        'The later tokens do not fit in the context window',
      ],
      answer: 1,
      explanation:
        'Training text is complete, so the mask is the only thing that stops a position from reading what it should predict.',
    },
  ],
  references: [
    {
      title: 'Vaswani et al., Attention Is All You Need (2017)',
      url: 'https://arxiv.org/abs/1706.03762',
      note: 'The decoder is auto-regressive, and masking with −∞ keeps a position from attending to later ones (sections 3 and 3.2.3).',
    },
    {
      title: 'Holtzman et al., The Curious Case of Neural Text Degeneration (2019)',
      url: 'https://arxiv.org/abs/1904.09751',
      note: 'Definitions of top-p, top-k and temperature sampling (section 3), and repetition under likelihood-maximising decoding.',
    },
    {
      title: 'Fan et al., Hierarchical Neural Story Generation (2018)',
      url: 'https://arxiv.org/abs/1805.04833',
      note: 'An early use of top-k sampling, with k = 10, together with a tuned temperature.',
    },
  ],
  lastReviewed: '2026-12-30',
};
