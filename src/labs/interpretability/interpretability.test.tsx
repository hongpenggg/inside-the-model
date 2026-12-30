import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const BASE = '/interpretability';
const click = (name: string | RegExp) => userEvent.click(screen.getByRole('button', { name }));
const readout = (label: string) => screen.getByText(label, { selector: 'dt' }).parentElement!;
const open = async (lab: string, ready: string) => {
  await renderApp(`${BASE}?lab=${lab}`);
  await screen.findByRole('heading', { name: ready }, { timeout: 4000 });
};

describe('interpretability labs', () => {
  it('activations: correlates a pair and explains an undefined correlation', async () => {
    await open('activations', 'Which values move together');
    expect(screen.getByText(/synthetic\s+examples/)).toBeInTheDocument();
    await click('Signal and its shadow');
    expect(readout('Correlation r')).toHaveTextContent('0.926');
    await click('A unit silent on the data');
    expect(readout('Correlation r')).toHaveTextContent('undefined');
    expect(screen.getByText(/divides by zero/)).toBeInTheDocument();
    await click('Reset');
    expect(readout('Correlation r')).not.toHaveTextContent('undefined');
  });

  it('feature visualization: steps through the ascent and reports a flat unit', async () => {
    await open('feature-visualization', 'Climbing unit 3');
    const end = screen.getByText(/the best path gives/).textContent;
    await click('Back to start');
    expect(screen.getByText(/After 0 steps/)).toBeInTheDocument();
    expect(screen.getByText(/the best path gives/).textContent).not.toBe(end);
    await click('Next step');
    expect(screen.getByText(/After 1 step:/)).toBeInTheDocument();
    await click('A unit with no slope');
    expect(screen.getByText(/gradient is exactly 0/)).toBeInTheDocument();
  });

  it('ablation: removing both copies matters, removing one does not', async () => {
    await open('ablation', 'Intact and ablated');
    expect(readout('Predictions changed')).toHaveTextContent('0 of 60');
    await click('One redundant copy');
    expect(readout('Accuracy, ablated')).toHaveTextContent('98.3%');
    await userEvent.click(screen.getByRole('switch', { name: 'Remove unit 7 (copy of unit 3)' }));
    expect(readout('Accuracy, ablated')).toHaveTextContent('61.7%');
    const table = screen.getByRole('table', { name: /Accuracy lost for each/ });
    expect(within(table).getByRole('row', { name: /all 2 together/ })).toHaveTextContent('35.0%');
    await click('Restore everything');
    expect(readout('Accuracy, ablated')).toHaveTextContent('96.7%');
  });

  it('attribution: shows saturation and completeness', async () => {
    await open('attribution', 'Integrated gradients');
    expect(screen.queryByText(/This output is saturated/)).not.toBeInTheDocument();
    await click('Saturated output');
    expect(screen.getByText(/This output is saturated/)).toBeInTheDocument();
    const signal = (label: string) =>
      within(screen.getByRole('list', { name: label })).getAllByRole('listitem')[0]!;
    expect(signal('Gradient times input')).toHaveTextContent('1.70e');
    expect(signal('Integrated gradients')).toHaveTextContent('0.741');
    expect(signal('Occlusion')).toHaveTextContent('0.635');
    await click('Too few steps');
    expect(screen.getByText(/with 2\s+steps/)).toBeInTheDocument();
    expect(signal('Integrated gradients')).toHaveTextContent('0.872');
  });

  it('attention: different weights give the same output', async () => {
    await open('attention-patterns', 'Two sets of weights');
    expect(screen.getByText(/The outputs differ by/)).toHaveTextContent(
      /token A before, token B after.*nothing/,
    );
    expect(screen.getByText('Nothing here is trained')).toBeInTheDocument();
    await click('Large weight, no effect');
    const table = screen.getByRole('table', { name: 'Output after removing the token' });
    expect(within(table).getByRole('row', { name: /Drop its term/ })).toHaveTextContent('0.000');
    await click('Untrained attention');
    expect(screen.getByRole('group', { name: /untrained layer/ })).toBeInTheDocument();
  });
});
