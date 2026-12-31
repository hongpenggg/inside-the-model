import type { LessonDefinition } from '../../types';
import { infoNceEquations } from '../../equations/losses';

export const lesson: LessonDefinition = {
  slug: 'contrastive-loss',
  objectives: [
    'Read InfoNCE as a cross entropy over candidates',
    'Say where the negatives in a batch come from',
    'Predict what temperature does to the loss',
  ],
  sections: [
    {
      id: 'matching',
      title: 'Learning by matching pairs',
      body: `
Sometimes there are no class labels, but you know which things belong together: two crops of one photo, or a picture and its caption. An encoder maps each to a vector, its *embedding*. You want matching embeddings to be similar.

Asking only for that fails, because mapping everything to the same vector satisfies it. You also have to ask that things which do not match be *less* similar. A matching pair is a *positive*, and the others are *negatives*.`,
    },
    {
      id: 'info-nce',
      title: 'InfoNCE: pick the partner out of a line-up',
      body: `
Take a batch of $N$ pairs. For anchor $i$, score all $N$ positives by [cosine similarity](/concepts/cosine-similarity) divided by a temperature $\\tau$. Softmax turns the scores into probabilities, and the loss is $-\\ln$ of the probability of positive $i$. The other $N - 1$ positives serve as negatives at no extra cost.

This is [cross entropy](/learn/cross-entropy) on an $N \\times N$ matrix with the diagonal as the target. If every candidate looks equally similar, each gets $1/N$ and the loss is $\\ln N$.

The loss and the name InfoNCE come from van den Oord and others, who scored pairs with a learned bilinear function. The cosine and temperature form shown here is the one popularised by SimCLR and CLIP.`,
      equations: infoNceEquations,
      labId: 'loss-info-nce',
      tryThis:
        'At temperature 0.5 the loss is 0.256. Step through the anchors: anchor 2 has the largest loss, 0.420, and anchor 3 the smallest, 0.053. Then choose "All collapsed" and the loss is ln 3 = 1.099.',
    },
    {
      id: 'temperature',
      title: 'Temperature decides how sharp the contest is',
      body: `
Cosines only run from $-1$ to $1$, so without scaling the softmax stays fairly flat. Dividing by a small $\\tau$ stretches the gaps.

With a low temperature, a correct but narrow win costs almost nothing, while a confident mistake costs a great deal. The gradient also concentrates on the negatives that are closest to the anchor, often called *hard negatives*. With a high temperature all negatives share the push more evenly.`,
      labId: 'loss-info-nce',
      labConfig: { positives: [-20, 100, -140] },
      tryThis:
        'Two positives are swapped. At temperature 0.5 the loss is 2.095. Lower the temperature to 0.1 and it rises to 10.',
      advanced: `
The direction above is anchor to positive. CLIP averages it with the reverse direction, positive to anchor, which uses the columns of the same matrix. SimCLR also counts the other anchors in the batch as negatives, giving $2N - 2$ negatives per row.

Van den Oord and others show that $\\ln N - L_N$ is a lower bound on the mutual information between the two views, where $L_N$ is this loss with $N$ candidates. The bound can never exceed $\\ln N$, one reason large batches help.

A negative that happens to match the anchor, such as a second photo of the same dog, is pushed away anyway. This is a *false negative*.`,
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'uniform',
      question:
        'A batch has 8 pairs and the encoder outputs the same vector for everything. What is the InfoNCE loss?',
      answer: 2.079,
      tolerance: 0.01,
      explanation: 'Every candidate gets probability 1/8, so the loss is ln 8, about 2.079.',
    },
    {
      kind: 'choice',
      id: 'negatives',
      question: 'In the one-direction loss with N pairs, what are the negatives of anchor i?',
      options: [
        'Vectors drawn at random for each step',
        'The anchors of all the other pairs',
        'The positives of the other N − 1 pairs',
      ],
      answer: 2,
      explanation:
        'Row i of the similarity matrix holds anchor i against every positive. All but the diagonal entry are negatives.',
    },
    {
      kind: 'choice',
      id: 'scale',
      question: 'You double the length of every embedding. What happens to the loss shown here?',
      options: [
        'It stays the same, because cosine similarity ignores length',
        'It falls, because the similarities double',
        'It rises, because the softmax becomes sharper',
      ],
      answer: 0,
      explanation:
        'Each vector is normalised to length 1 before comparing. Only the temperature sets the scale.',
    },
  ],
  references: [
    {
      title:
        'Representation Learning with Contrastive Predictive Coding (van den Oord, Li, Vinyals, 2018)',
      url: 'https://arxiv.org/abs/1807.03748',
      note: 'Introduces the InfoNCE loss with one positive among N candidates and its mutual information bound.',
    },
    {
      title:
        'A Simple Framework for Contrastive Learning of Visual Representations (Chen and others, 2020)',
      url: 'https://arxiv.org/abs/2002.05709',
      note: 'SimCLR: the cosine similarity and temperature form, with negatives from the rest of the batch.',
    },
    {
      title:
        'Learning Transferable Visual Models From Natural Language Supervision (Radford and others, 2021)',
      url: 'https://arxiv.org/abs/2103.00020',
      note: 'CLIP: the symmetric loss over both directions of an image and text batch.',
    },
  ],
  lastReviewed: '2026-12-30',
};
