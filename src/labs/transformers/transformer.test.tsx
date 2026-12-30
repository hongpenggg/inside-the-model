import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const page = async (id: string) => {
  const user = userEvent.setup();
  await renderApp(`/playground/transformer?lab=${id}`);
  // The first lazy load of a lab can take longer than the default second on a busy machine.
  await screen.findByRole('button', { name: /reset/i }, { timeout: 8000 });
  return user;
};

describe('transformer block lab', () => {
  it('steps through stages and shows the output shape of each', async () => {
    const user = await page('transformer-block');
    const stage = screen.getByRole('region', { name: 'Selected stage' });
    expect(stage).toHaveTextContent('Output shape [4, 8]');
    await user.click(screen.getByRole('button', { name: 'Multi-head attention' }));
    expect(within(stage).getByRole('group', { name: 'Head 1 weights' })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Feed-forward' }));
    expect(stage).toHaveTextContent('Feed-forward output, [4, 8]');
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(stage).toHaveTextContent('Add: residual 2');
  });

  it('rewires the diagram for post-LayerNorm, and reset restores pre-norm', async () => {
    const user = await page('transformer-block');
    const diagram = () => screen.getByRole('group', { name: /block diagram/i });
    const order = () =>
      within(diagram())
        .getAllByRole('button')
        .map((b) => b.textContent);
    expect(order().slice(0, 3)).toEqual(['Input', 'LayerNorm 1', 'Multi-head attention']);
    await user.click(screen.getByRole('radio', { name: 'Post-LayerNorm' }));
    expect(order().slice(0, 3)).toEqual(['Input', 'Multi-head attention', 'Add: residual 1']);
    expect(order().at(-1)).toBe('LayerNorm 2');
    const lengths = screen.getByRole('group', { name: 'Vector lengths' });
    expect(within(lengths).getAllByText('2.83')).toHaveLength(2);
    await user.click(screen.getByRole('button', { name: /reset/i }));
    expect(order()[1]).toBe('LayerNorm 1');
  });
});

describe('architecture explorer', () => {
  it('starts decoder-only and adds cross-attention for an encoder-decoder', async () => {
    const user = await page('architecture-explorer');
    expect(screen.getByRole('radio', { name: 'Decoder-only' })).toBeChecked();
    expect(screen.queryByRole('button', { name: 'Cross-attention' })).not.toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Selected component' })).toHaveTextContent(
      'Causal mask',
    );
    await user.click(screen.getByRole('radio', { name: 'Encoder-decoder' }));
    await user.click(screen.getByRole('button', { name: 'Cross-attention' }));
    expect(screen.getByRole('region', { name: 'Selected component' })).toHaveTextContent(
      '[10, 512], with weights [8, 10, 12]',
    );
  });

  it('counts parameters and explains a head count that does not divide the width', async () => {
    const user = await page('architecture-explorer');
    expect(screen.getByText('35,811,328')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'GPT-2 small shape' }));
    expect(screen.getByText('124,402,944')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('Width d_model'), '64');
    expect(screen.getByRole('alert')).toHaveTextContent('cannot be split evenly');
    await user.click(screen.getByRole('button', { name: /reset/i }));
    expect(screen.getByText('35,811,328')).toBeInTheDocument();
  });
});

describe('feed-forward lab', () => {
  it('shows that positions are independent and counts parameters', async () => {
    const user = await page('feed-forward');
    expect(screen.getByText(/gives exactly row 1 of the output/)).toBeInTheDocument();
    expect(screen.getByText(/cannot tell where a row sits/)).toBeInTheDocument();
    const table = screen.getByRole('group', { name: 'Comparison of the three networks' });
    expect(within(table).getByText('48')).toBeInTheDocument();
    await user.click(screen.getByRole('switch', { name: /2\/3 of the width/ }));
    expect(within(table).getByText('72')).toBeInTheDocument();
  });

  it('steps through the gate', async () => {
    const user = await page('feed-forward');
    await user.click(screen.getByRole('button', { name: 'Gate times values' }));
    expect(
      screen.getByRole('group', { name: 'Gate, value and product for each hidden unit' }),
    ).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText(/returns to 4 numbers per position/)).toBeInTheDocument();
  });
});
