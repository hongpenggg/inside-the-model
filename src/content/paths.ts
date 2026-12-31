import type { LearningPath } from './types';

/**
 * Every prerequisite of a lesson in a path is either earlier in that path or listed in
 * `assumesTopics`; paths.test.ts checks it.
 */
export const paths: LearningPath[] = [
  {
    slug: 'mathematics-for-machine-learning',
    title: 'Mathematics for machine learning',
    summary:
      'For anyone who wants the linear algebra, calculus and probability before the models that use them.',
    outcome: 'You can read a layer’s equation, check its shapes and say what each operation does.',
    assumes: 'high-school algebra.',
    topics: [
      'vectors',
      'matrices',
      'matrix-multiplication',
      'tensors',
      'broadcasting',
      'derivatives',
      'gradients',
      'chain-rule',
      'softmax',
    ],
  },
  {
    slug: 'neural-networks-from-first-principles',
    title: 'Neural networks from first principles',
    summary:
      'For people who can do the arithmetic and want to see a network built from one neuron.',
    outcome:
      'You can run a forward and backward pass by hand, train a small network and tell whether it generalises.',
    assumes: 'vectors, matrix multiplication, derivatives, gradients and the chain rule.',
    assumesTopics: ['vectors', 'matrix-multiplication', 'derivatives', 'gradients', 'chain-rule'],
    topics: [
      'perceptron',
      'activation-functions',
      'forward-propagation',
      'backpropagation',
      'gradient-descent',
      'training-a-network',
      'generalization',
    ],
  },
  {
    slug: 'optimization-and-training',
    title: 'Optimization and training',
    summary: 'For anyone who trains models and wants to know why a run stalls or blows up.',
    outcome:
      'You can choose a loss, an optimizer and a learning-rate schedule, and diagnose unstable training.',
    assumes: 'vectors, derivatives, gradients, the chain rule and softmax.',
    assumesTopics: ['vectors', 'derivatives', 'gradients', 'chain-rule', 'softmax'],
    topics: [
      'regression-losses',
      'cross-entropy',
      'kl-divergence',
      'contrastive-loss',
      'gradient-descent',
      'learning-rate',
      'loss-landscapes',
      'optimizers',
      'adam',
      'stochastic-gradients',
      'training-stability',
    ],
  },
  {
    slug: 'understanding-transformers',
    title: 'Understanding Transformers',
    summary: 'For readers who know basic networks and want to see inside a language model.',
    outcome:
      'You can trace a token through a Transformer, explain what a key-value cache saves and estimate what attention costs.',
    assumes: 'vectors, matrix multiplication, tensors, softmax and activation functions.',
    assumesTopics: [
      'vectors',
      'matrix-multiplication',
      'tensors',
      'softmax',
      'activation-functions',
    ],
    topics: [
      'attention',
      'self-attention',
      'causal-masking',
      'multi-head-attention',
      'positional-encoding',
      'layer-normalization',
      'feed-forward-networks',
      'transformer-block',
      'transformer-architecture',
      'text-generation',
      'kv-cache',
      'attention-complexity',
      'flash-attention',
    ],
  },
  {
    slug: 'understanding-state-space-models-and-mamba',
    title: 'Understanding state-space models and Mamba',
    summary: 'For readers who know Transformers and want the main alternative to attention.',
    outcome:
      'You can follow a hidden state through a selective scan and a Mamba block, and say what it trades against attention.',
    assumes:
      'matrix multiplication, derivatives, activation functions and the Understanding Transformers path.',
    assumesTopics: [
      'matrix-multiplication',
      'derivatives',
      'activation-functions',
      'self-attention',
      'transformer-block',
      'kv-cache',
    ],
    topics: [
      'state-space-models',
      'discretization',
      'selective-state-space-models',
      'selective-scan',
      'mamba-block',
      'state-space-duality',
      'transformer-vs-mamba',
    ],
  },
  {
    slug: 'modern-architectures-and-interpretability',
    title: 'Modern architectures and interpretability',
    summary: 'For readers ready to compare architectures and to question what a model is doing.',
    outcome:
      'You can compare a Transformer with Mamba, probe what a model computes and treat what you see as evidence to test.',
    assumes: 'training a network, gradients, the Transformer block and the Mamba block.',
    assumesTopics: [
      'activation-functions',
      'training-a-network',
      'gradients',
      'self-attention',
      'transformer-block',
      'mamba-block',
      'kv-cache',
    ],
    topics: [
      'transformer-vs-mamba',
      'inspecting-activations',
      'feature-visualization',
      'ablation',
      'attribution',
      'attention-is-not-explanation',
    ],
  },
];
