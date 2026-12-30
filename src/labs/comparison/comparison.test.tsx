import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const path = '/compare/transformer-vs-mamba';

describe('header', () => {
  it('has a Compare link that opens the comparison, also in the mobile menu', async () => {
    const user = userEvent.setup();
    const router = await renderApp('/');
    await user.click(screen.getByRole('button', { name: 'Open menu' }));
    const links = screen.getAllByRole('link', { name: 'Compare' });
    expect(links).toHaveLength(2);
    await user.click(links[1]!);
    await waitFor(() => expect(router.state.location.pathname).toBe(path));
  });
});

describe('side by side lab', () => {
  it('grows the cache with each step while the state keeps its size', async () => {
    const user = userEvent.setup();
    await renderApp(path);
    await screen.findByText('Step 1 of 10');
    const transformer = () => screen.getByRole('region', { name: 'Transformer layer' });
    const mamba = () => screen.getByRole('region', { name: 'Mamba block' });
    expect(transformer()).toHaveTextContent('the cache now holds 8 numbers');
    expect(mamba()).toHaveTextContent('rewritten: 64 numbers');
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText('Step 2 of 10')).toBeInTheDocument();
    expect(transformer()).toHaveTextContent('the cache now holds 16 numbers');
    expect(mamba()).toHaveTextContent('rewritten: 64 numbers');
    await user.click(screen.getByRole('radio', { name: '8' }));
    expect(mamba()).toHaveTextContent('rewritten: 96 numbers');
  });

  it('switches to the training view, explains too long a sentence, and resets', async () => {
    const user = userEvent.setup();
    await renderApp(path);
    await screen.findByText('Step 1 of 10');
    await user.click(screen.getByRole('radio', { name: 'Training, whole sequence at once' }));
    expect(screen.getByText(/10 × 10 = 100 scores per head/)).toBeInTheDocument();
    await user.click(screen.getByRole('radio', { name: 'Tree' }));
    expect(screen.getByText(/the scan as a tree, 4 rounds/)).toBeInTheDocument();
    const sentence = screen.getByRole('textbox', { name: 'Sentence' });
    await user.type(sentence, ' and then slept');
    expect(screen.getByText(/That is 13 words/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(await screen.findByText('Step 1 of 10')).toBeInTheDocument();
    expect(
      screen.getByRole('region', { name: 'Caveats for the side-by-side run' }),
    ).toHaveTextContent('Neither architecture is the universal winner');
  });
});

describe('scaling lab', () => {
  const counts = () => screen.getByRole('group', { name: 'Exact counts' });

  it('changes the counts with the controls and restores them on Reset', async () => {
    const user = userEvent.setup();
    await renderApp(`${path}?lab=architecture-scaling`);
    await screen.findByRole('group', { name: 'Exact counts' });
    expect(counts()).toHaveTextContent('1,074,003,968');
    expect(counts()).toHaveTextContent('962,592,768');
    expect(screen.getByText(/the larger one from L = 41;/)).toBeInTheDocument();
    await user.click(screen.getByRole('radio', { name: 'Training' }));
    expect(counts()).toHaveTextContent('1,342,177,280');
    expect(screen.getByText(/the larger one from L = 301;/)).toBeInTheDocument();
    expect(screen.getByText(/need not be stored/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(counts()).toHaveTextContent('1,074,003,968');
    await user.selectOptions(screen.getByRole('combobox', { name: 'Width d' }), '512');
    expect(counts()).not.toHaveTextContent('1,074,003,968');
    expect(within(counts()).getAllByRole('row')).toHaveLength(6);
  });

  it('explains a head count that does not divide the width', async () => {
    const user = userEvent.setup();
    await renderApp(`${path}?lab=architecture-scaling`);
    await screen.findByRole('group', { name: 'Exact counts' });
    await user.selectOptions(screen.getByRole('combobox', { name: 'Heads' }), '12');
    expect(screen.getByText(/cannot be split evenly between 12 heads/)).toBeInTheDocument();
  });
});
