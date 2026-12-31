import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const readout = (label: string) => screen.getByText(label, { selector: 'dt' }).parentElement!;
const at = (lab: string) => renderApp(`/playground/neural-network?lab=${lab}`);

describe('dense layer lab', () => {
  it('computes a neuron, steps through it, explains a silent one and resets', async () => {
    const user = userEvent.setup();
    await at('dense-layer');
    await screen.findByRole('group', { name: 'Weights W' });
    expect(readout('Pre-activation z')).toHaveTextContent('2.20');
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText(/The running sum is 2\.50/)).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText('Neuron to inspect'), '1');
    expect(readout('Activation a')).toHaveTextContent('0.00');
    expect(screen.getByText(/Neuron 2 is silent/)).toBeInTheDocument();

    await user.selectOptions(screen.getByLabelText('Activation'), 'identity');
    expect(readout('Activation a')).toHaveTextContent('−2.30');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(readout('Pre-activation z')).toHaveTextContent('2.20');
  });
});

describe('activation functions lab', () => {
  it('shows value and slope, compares, and explains saturation and dying ReLU', async () => {
    const user = userEvent.setup();
    await at('activation-functions');
    await screen.findByLabelText('Compare with');
    expect(readout('Output a')).toHaveTextContent('0.7311');
    expect(readout('Slope da/dz')).toHaveTextContent('0.1966');
    await user.click(screen.getByRole('button', { name: 'Saturated tanh' }));
    expect(screen.getByText('Saturated')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Dying ReLU' }));
    expect(screen.getByText('No gradient here')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('Compare with'), 'leaky-relu');
    expect(readout('Leaky ReLU: slope')).toHaveTextContent('0.1000');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(readout('Output a')).toHaveTextContent('0.7311');
  });
});

describe('forward pass lab', () => {
  it('reveals the output only at the last step and changes with the architecture', async () => {
    const user = userEvent.setup();
    await at('forward-pass');
    await screen.findByLabelText('Hidden activation');
    expect(readout('Network output')).toHaveTextContent('?');
    expect(readout('Parameters')).toHaveTextContent('25');
    for (let i = 0; i < 6; i++) await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(readout('Network output')).not.toHaveTextContent('?');
    const depth = screen.getByRole('group', { name: 'Hidden layers' });
    await user.click(within(depth).getByRole('radio', { name: '1' }));
    expect(readout('Parameters')).toHaveTextContent('13');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(readout('Parameters')).toHaveTextContent('25');
    expect(screen.getByText('Step 1 of 7')).toBeInTheDocument();
  });
});

describe('backpropagation lab', () => {
  it('checks gradients, takes a step and resets', async () => {
    const user = userEvent.setup();
    await at('backpropagation');
    await screen.findByLabelText('Learning rate');
    expect(readout('Loss L')).toHaveTextContent('0.1447');
    expect(screen.getByRole('row', { name: /∂L\/∂w/ })).toHaveTextContent('−0.846033−0.846033');
    await user.click(screen.getByRole('button', { name: 'Jump to backward' }));
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText('upstream')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Apply one gradient step' }));
    expect(
      screen.getByText(/Last step applied: loss 0\.1447 before, 0\.0036 after/),
    ).toBeInTheDocument();
    expect(readout('Loss L')).toHaveTextContent('0.0036');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(readout('Loss L')).toHaveTextContent('0.1447');
  });

  it('adds the contributions of a reused weight and explains a dead ReLU', async () => {
    const user = userEvent.setup();
    await at('backpropagation');
    await user.click(await screen.findByRole('button', { name: 'Weight used twice' }));
    await user.click(screen.getByRole('button', { name: 'Show everything' }));
    expect(screen.getByText(/w is used twice/)).toHaveTextContent('(−1.00) + (−1.00) = −2.0000');
    await user.click(screen.getByRole('button', { name: 'Dead ReLU' }));
    expect(screen.getByText(/ReLU has slope 0/)).toBeInTheDocument();
  });
});
