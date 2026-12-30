import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { renderApp } from '@/test/render';

beforeAll(() => {
  // jsdom has no canvas. The component skips drawing when there is no context.
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
});

const readout = (label: string) =>
  screen.getByText(label, { selector: 'dt' }).parentElement!.querySelector('dd')!.textContent;
const button = (name: string | RegExp) => screen.getByRole('button', { name });
const status = () => screen.getAllByRole('status')[0]!.textContent;
const open = async () => {
  await renderApp('/playground/network-builder');
  await screen.findByRole('button', { name: 'Train' }, { timeout: 8000 });
};

describe('network trainer lab', { timeout: 20_000 }, () => {
  it('trains, steps, pauses and resets', async () => {
    const user = userEvent.setup();
    await open();
    expect(status()).toMatch(/Press Train/);
    expect(readout('Epoch')).toBe('0');
    const start = readout('Training loss');

    await user.click(button('One epoch'));
    expect(readout('Epoch')).toBe('1');
    expect(readout('Training loss')).not.toBe(start);

    await user.click(button('Train'));
    await waitFor(() => expect(Number(readout('Epoch'))).toBeGreaterThan(5), { timeout: 8000 });
    await user.click(button('Pause'));
    const paused = readout('Epoch');
    await new Promise((r) => setTimeout(r, 120));
    expect(readout('Epoch')).toBe(paused);

    await user.click(button('Reset weights'));
    expect(readout('Epoch')).toBe('0');
    expect(readout('Training loss')).toBe(start);
  });

  it('restarts when the network changes but not when the learning rate does', async () => {
    const user = userEvent.setup();
    await open();
    await user.click(button('One epoch'));
    fireEvent.change(screen.getByLabelText('Learning rate'), { target: { value: '-1' } });
    expect(readout('Epoch')).toBe('1');

    expect(screen.getByRole('heading', { name: 'The network, 17 parameters' })).toBeInTheDocument();
    await user.click(button('Add a unit to layer 1'));
    expect(screen.getByRole('heading', { name: 'The network, 21 parameters' })).toBeInTheDocument();
    expect(readout('Epoch')).toBe('0');
    expect(status()).toMatch(/Training restarted/);

    await user.click(button('Add hidden layer'));
    expect(button('Remove layer 2')).toBeInTheDocument();
    await user.click(button('Remove layer 2'));
    await user.click(button('Remove layer 1'));
    expect(screen.getByRole('heading', { name: 'The network, 3 parameters' })).toBeInTheDocument();
    expect(screen.getByText(/no straight line separates XOR/)).toBeInTheDocument();

    await user.click(button('Reset'));
    expect(screen.getByRole('heading', { name: 'The network, 17 parameters' })).toBeInTheDocument();
  });

  it('shows one unit when it is selected', async () => {
    const user = userEvent.setup();
    await open();
    await user.click(button(/h1\.2 in layer 1$/));
    expect(screen.getByRole('heading', { name: 'Unit h1.2 in layer 1' })).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Incoming weights' })).toBeInTheDocument();
  });

  it('explains a bad import and accepts a good one', async () => {
    const user = userEvent.setup();
    await open();
    const box = screen.getByLabelText('Configuration to import');
    fireEvent.change(box, { target: { value: '{nope' } });
    await user.click(button('Import'));
    expect(screen.getByRole('alert')).toHaveTextContent('not valid JSON');

    const good = {
      format: 'inside-the-model/network',
      version: 1,
      data: { dataset: 'linear', points: 100, noise: 0, seed: 1, validationFraction: 0.2 },
      model: { hidden: [], activation: 'tanh' },
      training: { optimizer: 'sgd', learningRate: 0.5, batchSize: 8, weightDecay: 0, seed: 1 },
      weights: [{ weights: [[8, 6]], bias: [0] }],
    };
    fireEvent.change(box, { target: { value: JSON.stringify(good) } });
    await user.click(button('Import'));
    expect(screen.getByText(/Loaded the settings and the trained weights/)).toBeInTheDocument();
    // These weights are the rule the linear data were labelled by.
    expect(readout('Training accuracy')).toBe('100%');

    fireEvent.change(box, {
      target: { value: JSON.stringify({ ...good, data: { ...good.data, points: 900 } }) },
    });
    await user.click(button('Import'));
    expect(screen.getByRole('alert')).toHaveTextContent('at most 400 points');
  });
});
