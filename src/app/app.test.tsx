import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

describe('shared lab behaviour', () => {
  it('updates results from typed input, rejects bad input, and resets exactly', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab');
    const ax = await screen.findByLabelText('a, x');
    const readout = () => screen.getByText('Dot product', { selector: 'dt' }).parentElement!;
    expect(readout()).toHaveTextContent('9.00');
    await user.clear(ax);
    await user.type(ax, '1');
    expect(readout()).toHaveTextContent('5.00');
    await user.clear(ax);
    await user.type(ax, '99');
    expect(screen.getByRole('alert')).toHaveTextContent('from -5 to 5');
    expect(readout()).not.toHaveTextContent('99');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(readout()).toHaveTextContent('9.00');
  });

  it('explains a zero vector instead of dividing by zero', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab');
    await user.click(await screen.findByRole('button', { name: 'Zero vector' }));
    expect(screen.getByText(/no direction and the angle is undefined/)).toBeInTheDocument();
  });

  it('moves a vector with the arrow keys', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab');
    (await screen.findByRole('slider', { name: 'Tip of vector a' })).focus();
    await user.keyboard('{ArrowRight}');
    expect(screen.getByLabelText('a, x')).toHaveValue('3.1');
  });
});

describe('inspector', () => {
  it('explains a symbol, shows its live value and links to code', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab');
    const symbols = await screen.findByRole('group', { name: 'Symbols in Dot product' });
    await user.click(within(symbols).getByRole('button', { name: 'Dot product' }));
    expect(screen.getAllByText('How far the vectors agree', { exact: false })[0]).toBeVisible();
    expect(screen.getAllByText('9.000')[0]).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: 'Code' }));
    expect(screen.getByRole('button', { name: /dot = np.sum/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
  });

  it('reports the index and value of a selected tensor cell', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/attention?lab=attention-threads');
    await user.click(await screen.findByRole('tab', { name: 'Tensors' }));
    await user.click(screen.getByRole('button', { name: 'Weights' }));
    await user.click(screen.getByRole('button', { name: /^row it, column cat:/ }));
    expect(screen.getByText(/Weights\[4, 1\] = 0\.\d{6}/)).toBeInTheDocument();
  });

  it('has tabs that work from the keyboard', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab');
    (await screen.findByRole('tab', { name: 'Math' })).focus();
    await user.keyboard('{ArrowRight}');
    expect(screen.getByRole('tab', { name: 'Tensors' })).toHaveFocus();
    await user.keyboard('{End}');
    expect(screen.getByRole('tab', { name: 'Details' })).toHaveAttribute('aria-selected', 'true');
  });
});

describe('pages', () => {
  it('filters topics and recovers from an empty result', async () => {
    const user = userEvent.setup();
    await renderApp('/explore');
    await user.type(await screen.findByLabelText('Search topics'), 'zzzz');
    expect(await screen.findByText('No topics match these filters.')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Clear search and filters' }));
    expect(
      await screen.findByRole('heading', { name: 'Vectors and geometry' }),
    ).toBeInTheDocument();
  });

  it('checks an answer and remembers completion', async () => {
    const user = userEvent.setup();
    await renderApp('/learn/vectors');
    await user.type(await screen.findByLabelText('Your answer'), '8');
    await user.click(screen.getAllByRole('button', { name: 'Check answer' })[0]!);
    expect(screen.getByText('Correct')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Mark as complete' }));
    expect(localStorage.getItem('itm:progress')).toContain('"completed":["vectors"]');
  });

  it('saves an experiment and lists it under progress', async () => {
    const user = userEvent.setup();
    const router = await renderApp('/playground/matrix-lab');
    await user.click(await screen.findByRole('button', { name: 'Orthogonal' }));
    await user.click(screen.getByRole('button', { name: 'Save' }));
    await user.click(screen.getByRole('button', { name: 'Save on this device' }));
    await router.navigate('/progress');
    const link = await screen.findByRole('link', { name: 'Vector geometry' });
    expect(decodeURIComponent(link.getAttribute('href')!)).toContain('"b":[-1,3]');
  });

  it('shows a useful page for an unknown address', async () => {
    await renderApp('/learn/nope');
    await waitFor(() =>
      expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('There is no page'),
    );
  });
});
