import { test as base, expect } from '@playwright/test';

/** Fails a test if the page logs an error or throws. */
export const test = base.extend<{ noConsoleErrors: void }>({
  noConsoleErrors: [
    async ({ page }, use) => {
      const errors: string[] = [];
      page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
      page.on('pageerror', (e) => errors.push(e.message));
      await use();
      expect(errors, 'console errors').toEqual([]);
    },
    { auto: true },
  ],
});
export { expect };

export const ROUTES = [
  '/',
  '/explore',
  '/learn',
  '/learn/vectors',
  '/learn/gradients',
  '/learn/softmax',
  '/learning-paths/mathematics-for-machine-learning',
  '/playground',
  '/playground/loss-functions',
  '/playground/matrix-lab',
  '/playground/calculus',
  '/playground/attention',
  '/playground/inference',
  '/playground/tensors',
  '/playground/gradient-descent',
  '/playground/neural-network',
  '/playground/network-builder',
  '/playground/transformer',
  '/playground/mamba',
  '/compare/transformer-vs-mamba',
  '/playground/state-space',
  '/interpretability',
  '/concepts',
  '/concepts/dot-product',
  '/concepts?view=list',
  '/concepts?focus=attention',
  '/concepts?scope=map',
  '/learning-paths/neural-networks-from-first-principles',
  '/learning-paths/optimization-and-training',
  '/learning-paths/understanding-transformers',
  '/learning-paths/understanding-state-space-models-and-mamba',
  '/learning-paths/modern-architectures-and-interpretability',
  '/progress',
  '/about',
];
