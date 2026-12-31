import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const open = (labId: string, config?: object) =>
  renderApp(
    `/playground/inference?lab=${labId}${config ? `&c=${encodeURIComponent(JSON.stringify(config))}` : ''}`,
  );

describe('inference labs', () => {
  it('generates one token at a time and resets', async () => {
    const user = userEvent.setup();
    await open('text-generation');
    expect(await screen.findByText(/counting model over a visible toy corpus/)).toBeVisible();
    const tokens = () =>
      within(screen.getByRole('list', { name: 'Tokens so far' })).getAllByRole('listitem').length;
    const before = tokens();
    await user.click(screen.getByRole('button', { name: /Generate one token/ }));
    expect(tokens()).toBe(before + 1);
    expect(screen.getByText('1 of 20 generated')).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Reset tokens' }));
    expect(tokens()).toBe(before);
  });
  it('explains an unknown word', async () => {
    const user = userEvent.setup();
    await open('text-generation');
    const prompt = await screen.findByLabelText('Prompt');
    await user.clear(prompt);
    await user.type(prompt, 'zebra');
    expect(screen.getByRole('alert')).toHaveTextContent('"zebra" is not in the vocabulary');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByLabelText('Prompt')).toHaveValue('the cat');
  });
  it('appends one row to the cache per step', async () => {
    const user = userEvent.setup();
    await open('kv-cache');
    const keys = await screen.findByRole('group', { name: 'Keys K' });
    expect(within(keys).getAllByRole('row')).toHaveLength(1);
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(within(keys).getAllByRole('row')).toHaveLength(2);
    expect(within(keys).getByText(/reused/)).toBeVisible();
    expect(screen.getByText(/1 cached row is reused/)).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Back to start' }));
    expect(within(keys).getAllByRole('row')).toHaveLength(1);
  });
  it('quadruples score memory when the length doubles and explains an uneven split', async () => {
    await open('attention-complexity', { length: 8192 });
    expect((await screen.findAllByText('2 GiB'))[0]).toBeVisible();
    expect(screen.getByText(/never store the score matrix/)).toBeVisible();
    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Uneven split' }));
    expect(screen.getByRole('alert')).toHaveTextContent('cannot be split evenly');
  });
  it('steps through tiles and ends equal to dense attention', async () => {
    const user = userEvent.setup();
    await open('flash-attention');
    expect(await screen.findByRole('img', { name: '1 of 8 tiles processed' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByRole('img', { name: '2 of 8 tiles processed' })).toBeVisible();
    expect(screen.getByTestId('equality')).toHaveTextContent('exact attention');
    await user.click(screen.getByRole('button', { name: 'Tiny tiles' }));
    expect(screen.getByText(/moves more bytes than the dense method/)).toBeVisible();
  });
});
