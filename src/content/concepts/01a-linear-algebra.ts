import type { Concept } from '../types';

export const concepts: Concept[] = [
  {
    slug: 'vector',
    title: 'Vector',
    definition:
      'An ordered list of numbers. It can be read as a point in space or as an arrow with a length and a direction. Models represent words, images and hidden states as vectors.',
    group: 'Linear algebra',
    prerequisites: [],
    related: [],
    topics: ['vectors'],
  },
  {
    slug: 'dot-product',
    title: 'Dot product',
    definition:
      'The sum of the products of matching components, $\\mathbf{a}\\cdot\\mathbf{b}=\\sum_i a_i b_i$. It is positive when two vectors point in similar directions, zero when they are orthogonal and negative when they oppose.',
    group: 'Linear algebra',
    prerequisites: ['vector'],
    related: [],
    topics: ['vectors'],
  },
  {
    slug: 'norm',
    title: 'Norm',
    definition:
      'The length of a vector. The Euclidean norm is $\\|\\mathbf{a}\\|=\\sqrt{\\sum_i a_i^2}$. It is 0 only for the zero vector.',
    group: 'Linear algebra',
    prerequisites: ['vector'],
    related: ['cosine-similarity'],
    topics: ['vectors'],
  },
  {
    slug: 'cosine-similarity',
    title: 'Cosine similarity',
    definition:
      'The dot product of two vectors divided by both of their lengths. It compares direction alone, lies between $-1$ and $1$, and is undefined for a zero vector.',
    group: 'Linear algebra',
    prerequisites: ['dot-product', 'norm'],
    related: ['projection'],
    topics: ['vectors'],
  },
  {
    slug: 'projection',
    title: 'Projection',
    definition:
      'The part of one vector that lies along another. The remainder is orthogonal to that direction.',
    group: 'Linear algebra',
    prerequisites: ['dot-product', 'norm'],
    related: ['cosine-similarity'],
    topics: ['vectors'],
  },
  {
    slug: 'basis',
    title: 'Basis',
    definition:
      'A set of vectors from which every vector in the space can be built in exactly one way, by scaling and adding. In the plane the standard basis is $[1, 0]$ and $[0, 1]$.',
    group: 'Linear algebra',
    prerequisites: ['vector'],
    related: ['linear-transformation'],
    topics: ['matrices'],
  },
  {
    slug: 'matrix',
    title: 'Matrix',
    definition:
      'A rectangular table of numbers with a shape given as rows by columns. The weights of a neural network layer form a matrix.',
    group: 'Linear algebra',
    prerequisites: ['vector'],
    related: ['linear-transformation', 'transpose'],
    topics: ['matrices'],
  },
  {
    slug: 'linear-transformation',
    title: 'Linear transformation',
    definition:
      'A function that respects adding and scaling: it keeps the origin fixed and sends evenly spaced parallel lines to evenly spaced lines or points. Every linear transformation between finite-dimensional spaces can be written as a matrix.',
    group: 'Linear algebra',
    prerequisites: ['matrix', 'basis'],
    related: ['determinant'],
    topics: ['matrices'],
  },
  {
    slug: 'matrix-multiplication',
    title: 'Matrix multiplication',
    definition:
      'Entry $(i, j)$ of $AB$ is the dot product of row $i$ of $A$ with column $j$ of $B$. It composes transformations, and in general $AB \\neq BA$.',
    group: 'Linear algebra',
    prerequisites: ['matrix', 'dot-product'],
    related: ['linear-transformation', 'transpose'],
    topics: ['matrix-multiplication', 'matrices'],
  },
  {
    slug: 'transpose',
    title: 'Transpose',
    definition:
      'The matrix with rows and columns swapped, written $A^\\top$. Transposing a product reverses its order: $(AB)^\\top = B^\\top A^\\top$.',
    group: 'Linear algebra',
    prerequisites: ['matrix'],
    related: ['matrix-multiplication'],
    topics: ['matrices', 'matrix-multiplication'],
  },
  {
    slug: 'determinant',
    title: 'Determinant',
    definition:
      'A single number for a square matrix: the signed factor by which it scales area or volume. It is 0 exactly when the matrix flattens space.',
    group: 'Linear algebra',
    prerequisites: ['linear-transformation'],
    related: ['inverse-matrix'],
    topics: ['matrices'],
  },
  {
    slug: 'inverse-matrix',
    title: 'Inverse matrix',
    definition:
      'The matrix $A^{-1}$ that undoes $A$, so that $A^{-1}A = I$. It exists only for square matrices whose determinant is not 0.',
    group: 'Linear algebra',
    prerequisites: ['determinant', 'matrix-multiplication'],
    related: ['linear-transformation'],
    topics: ['matrices'],
  },
];
