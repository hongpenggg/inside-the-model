import type { LessonDefinition } from '../../types';
import { flatIndexEquations } from '../../equations/tensors';

export const lesson: LessonDefinition = {
  slug: 'tensors',
  objectives: [
    'Read a shape and say what each axis stands for',
    'Index and slice a tensor and predict the shape of the result',
    'Tell reshape apart from permute by where each value ends up',
  ],
  sections: [
    {
      id: 'rank-and-axes',
      title: 'Numbers arranged along axes',
      body: `
A *tensor* is a block of numbers arranged along zero or more axes. A single number has rank 0, a vector rank 1 and a matrix rank 2. Add an axis and you have a stack of matrices, which has rank 3.

The *shape* lists the size of each axis. In a language model, a batch of hidden states often has shape [batch, sequence, feature]: which example, which token in it, and which number in that token's vector.

To pick one value you give one index per axis, counting from 0. Under the surface the values sit in one flat list. In *row-major* order, used by NumPy and PyTorch by default, the last index changes fastest.`,
      equations: flatIndexEquations,
      labId: 'tensor-shapes',
      tryThis:
        'Select the value 6. It is at batch 0, sequence 1, feature 2, because 0 × 12 + 1 × 4 + 2 × 1 = 6.',
    },
    {
      id: 'slicing',
      title: 'Indexing and slicing',
      body: `
Giving one index on an axis picks that position and removes the axis. From shape [2, 3, 4], taking batch 1 leaves [3, 4].

Giving a range keeps the axis, even if the range holds a single position. The stop is not included, so the range 0:2 means positions 0 and 1. Taking sequence 0:2 from [2, 3, 4] leaves [2, 2, 4].`,
      labId: 'tensor-shapes',
      labConfig: { op: 'slice', sliceAxis: 1, sliceMode: 'range', sliceStart: 0, sliceStop: 1 },
      tryThis:
        'The range 0:1 keeps one position, so the result has shape [2, 1, 4]. Switch to "One index" and the middle axis disappears.',
    },
    {
      id: 'reshape-permute',
      title: 'Reshape and permute are different',
      body: `
*Reshape* keeps the flat list exactly as it is and cuts it into different sizes. The new sizes must multiply to the same total. One size may be written as -1, and it is worked out from the rest.

*Permute*, also called transpose, reorders the axes. A value keeps its indices but they are read in a different order, so the flat list is rearranged.

Both can turn a [3, 4] tensor into a [4, 3] tensor, with different contents. Using reshape where you meant transpose raises no error and gives wrong numbers.`,
      labId: 'tensor-shapes',
      labConfig: { op: 'permute', order: [0, 2, 1] },
      tryThis:
        'Note where the value 6 lands: flat position 7. Now choose Reshape and type 2, 4, 3. The shape is the same, but 6 stays at position 6.',
      advanced: `
Multi-head attention uses both operations in turn. It reshapes [batch, sequence, features] into [batch, sequence, heads, features per head], then permutes to [batch, heads, sequence, features per head] so that each head can be processed as its own matrix.`,
    },
    {
      id: 'concatenate',
      title: 'Concatenation joins along one axis',
      body: `
*Concatenation* places one tensor after another along a chosen axis. The result's size on that axis is the sum of the two sizes. Every other axis must match exactly.

Joining two [2, 3, 4] tensors along axis 0 gives [4, 3, 4]. Joining them along axis 2 gives [2, 3, 8].`,
      labId: 'tensor-shapes',
      labConfig: { op: 'concat', concatAxis: 2 },
      tryThis:
        'Values from the second tensor start at 100. Change the axis to 0 and watch them move from the end of every row into their own batches.',
    },
  ],
  checks: [
    {
      kind: 'numeric',
      id: 'flat',
      question:
        'In a tensor of shape [2, 3, 4], what is the flat position of index [1, 0, 2], counting from 0?',
      answer: 14,
      tolerance: 0.001,
      explanation: 'The strides are 12, 4 and 1, so the position is 1 × 12 + 0 × 4 + 2 × 1 = 14.',
    },
    {
      kind: 'choice',
      id: 'minus-one',
      question: 'A tensor has shape [2, 3, 4]. What shape does reshape(4, -1) give?',
      options: ['[4, 4]', '[4, 6]', '[4, 3]'],
      answer: 1,
      explanation: 'There are 24 values, so the missing size is 24 / 4 = 6.',
    },
    {
      kind: 'choice',
      id: 'order',
      question: 'Which operation can change the order of values in the flat list?',
      options: ['Reshape', 'Both of them', 'Permute'],
      answer: 2,
      explanation:
        'Reshape only changes how the list is grouped. Permute reorders the axes, so the values are read in a new order.',
    },
  ],
};
