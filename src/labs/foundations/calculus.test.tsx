import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const readout = (label: string) => screen.getByText(label, { selector: 'dt' }).parentElement!;

describe('derivative explorer', () => {
  const open = () => renderApp('/playground/calculus');

  it('compares the formula with a finite difference', async () => {
    const user = userEvent.setup();
    await open();
    await screen.findByLabelText('Your expression in x');
    expect(readout('Derivative, from the formula')).toHaveTextContent('2.000000');
    await user.click(screen.getByRole('radio', { name: 'Forward' }));
    // ((1.5)^2 - 1) / 0.5
    expect(readout('Forward difference estimate')).toHaveTextContent('2.500000');
  });

  it('keeps the last valid plot while an expression is incomplete', async () => {
    const user = userEvent.setup();
    await open();
    const input = await screen.findByLabelText('Your expression in x');
    await user.clear(input);
    await user.type(input, '5*x');
    expect(readout('Derivative, from the formula')).toHaveTextContent('5.000000');
    await user.type(input, ' +');
    expect(screen.getByRole('alert')).toHaveTextContent('found the end of the expression');
    expect(readout('Derivative, from the formula')).toHaveTextContent('5.000000');
  });

  it('explains corners and undefined points', async () => {
    const user = userEvent.setup();
    await open();
    await user.click(await screen.findByRole('button', { name: 'Corner of |x|' }));
    expect(screen.getByText(/has a corner at x = 0\.00/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Undefined at 0' }));
    expect(screen.getByText(/not defined at x = 0\.00/)).toBeInTheDocument();
    expect(readout('Derivative, from the formula')).toHaveTextContent('undefined');
  });

  it('moves the point with the arrow keys', async () => {
    const user = userEvent.setup();
    await open();
    (await screen.findByRole('slider', { name: 'Point on the curve, x' })).focus();
    await user.keyboard('{ArrowRight}');
    expect(readout('Derivative, from the formula')).toHaveTextContent('2.100000');
  });
});

describe('gradient field', () => {
  it('shows the gradient and follows the point and surface', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/calculus?lab=gradient-field');
    expect(await screen.findByTestId('contour-field')).toBeInTheDocument();
    expect(readout('Gradient length')).toHaveTextContent('5.000');
    screen.getByRole('slider', { name: 'Point on the surface' }).focus();
    await user.keyboard('{Shift>}{ArrowLeft}{/Shift}');
    expect(readout('Value f')).toHaveTextContent('4.500');
    await user.click(screen.getByRole('button', { name: 'Saddle' }));
    await user.selectOptions(screen.getByLabelText('Surface'), 'valley');
    // 0.1 * 16 + 2.5 * 4
    expect(readout('Value f')).toHaveTextContent('11.600');
  });
});

describe('chain rule', () => {
  it('multiplies local derivatives', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/calculus?lab=chain-rule');
    await screen.findByRole('group', { name: /Computation graph/ });
    // Presets and reset remount the lab, so look the graph up again each time.
    const graph = () => within(screen.getByRole('group', { name: /Computation graph/ }));
    expect(graph().getByText('dy/dx = 12.000')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('Inner function g'), 'reciprocal');
    await user.click(screen.getByRole('button', { name: '(2x + 1)²' }));
    expect(graph().getByText('y = 9.000')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Blocked by ReLU' }));
    expect(graph().getByText('dy/dx = 0.000')).toBeInTheDocument();
  });
});

describe('calculus lessons', () => {
  it.each(['derivatives', 'gradients', 'chain-rule'])('renders %s', async (slug) => {
    await renderApp(`/learn/${slug}`);
    expect(await screen.findByRole('heading', { level: 1 })).toBeInTheDocument();
  });
});
