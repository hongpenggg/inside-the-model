import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const BASE = '/playground/gradient-descent';
const readout = (label: string) => screen.getByText(label, { selector: 'dt' }).parentElement!;
const next = () => screen.getByRole('button', { name: 'Next step' });

describe('descent on a surface', () => {
  const open = async () => {
    await renderApp(BASE);
    await screen.findByTestId('contour-field');
  };

  it('steps through updates and resets', async () => {
    const user = userEvent.setup();
    await open();
    expect(readout('Loss')).toHaveTextContent('6.2500');
    await user.click(next());
    // (2, 1.5) minus 0.1 times (4, 3)
    expect(readout('x')).toHaveTextContent('1.6000');
    expect(readout('Loss')).toHaveTextContent('4.0000');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(readout('Loss')).toHaveTextContent('6.2500');
  });

  it('announces divergence and describes a chosen optimizer', async () => {
    const user = userEvent.setup();
    await open();
    await user.click(screen.getByRole('button', { name: 'Too large (diverges)' }));
    expect(screen.getByText('This run diverged at step 28')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('Optimizer', { exact: true }), 'adam');
    expect(screen.getByRole('rowheader', { name: 'Corrected m̂' })).toBeInTheDocument();
    expect(screen.getByLabelText('Learning rate')).toBeInTheDocument();
  });

  it('moves the start with the keyboard', async () => {
    const user = userEvent.setup();
    await open();
    screen.getByRole('slider', { name: 'Start point' }).focus();
    await user.keyboard('{Shift>}{ArrowLeft}{/Shift}');
    // 1.5^2 + 1.5^2
    expect(readout('Loss')).toHaveTextContent('4.5000');
  });

  it('draws the 3-D view only once it is opened', async () => {
    const user = userEvent.setup();
    await open();
    expect(screen.queryByRole('application')).not.toBeInTheDocument();
    await user.click(screen.getByRole('switch', { name: '3-D view' }));
    const view = await screen.findByRole('application');
    view.focus();
    await user.keyboard('{ArrowRight}');
    expect(view).toHaveAccessibleName(/Rotation -25 degrees/);
  });
});

describe('the other descent labs', () => {
  it('curve: shows each step and explains a local minimum', async () => {
    const user = userEvent.setup();
    await renderApp(`${BASE}?lab=descent-1d`);
    await screen.findByText(/next x = /);
    expect(screen.getByText(/next x = /)).toHaveTextContent('= 1.5000');
    await user.click(screen.getByRole('button', { name: 'Stuck in a local minimum' }));
    await user.click(screen.getByRole('button', { name: 'Go to step 14' }));
    expect(screen.getByText(/This is a local minimum/)).toBeInTheDocument();
  });

  it('comparison: counts steps to the target and follows the toggles', async () => {
    const user = userEvent.setup();
    await renderApp(`${BASE}?lab=optimizer-comparison`);
    const row = () => screen.getByRole('row', { name: /^Momentum/ });
    await screen.findByRole('row', { name: /^Momentum/ });
    expect(row()).toHaveTextContent('43');
    await user.click(screen.getByRole('switch', { name: 'Momentum' }));
    expect(screen.queryByRole('row', { name: /^Momentum/ })).not.toBeInTheDocument();
  });

  it('batch size: a full batch has no gradient spread', async () => {
    const user = userEvent.setup();
    await renderApp(`${BASE}?lab=batch-size`);
    await screen.findByLabelText('Random seed');
    expect(readout('Updates per epoch')).toHaveTextContent('8');
    await user.click(screen.getByRole('button', { name: 'Full batch' }));
    expect(readout('Batch gradient spread here')).toHaveTextContent('0.0000');
    expect(readout('Updates per epoch')).toHaveTextContent('1');
  });

  it('schedules: clipping bounds the damage of large gradients', async () => {
    const user = userEvent.setup();
    await renderApp(`${BASE}?lab=schedules`);
    await user.click(await screen.findByRole('button', { name: 'Large gradients' }));
    expect(readout('Highest loss')).toHaveTextContent('3410.16');
    await user.click(screen.getByRole('switch', { name: 'Clip gradients' }));
    expect(readout('Highest loss')).toHaveTextContent('11.60');
  });

  it('gradient flow: says when the gradient vanishes or explodes', async () => {
    const user = userEvent.setup();
    await renderApp(`${BASE}?lab=gradient-flow`);
    expect(await screen.findByText(/all but vanished/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Large weights explode' }));
    expect(screen.getByText(/has exploded/)).toBeInTheDocument();
  });
});

describe('optimization lessons', () => {
  it.each([
    'gradient-descent',
    'learning-rate',
    'loss-landscapes',
    'optimizers',
    'adam',
    'stochastic-gradients',
    'training-stability',
  ])('renders %s', async (slug) => {
    await renderApp(`/learn/${slug}`);
    expect(await screen.findByRole('heading', { level: 1 })).toBeInTheDocument();
  });
});
