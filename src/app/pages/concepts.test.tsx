import { act, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it } from 'vitest';
import { concepts, getPath } from '@/content';
import { clearProgress, setCompleted } from '@/lib/progress';
import { renderApp } from '@/test/render';

/** Renders and waits for the lazily loaded page. */
async function open(path: string) {
  const router = await renderApp(path);
  await screen.findByRole('heading', { level: 1 });
  return router;
}
const graph = () => screen.getByRole('group', { name: /Concept graph around/ });
const nodes = () => within(graph()).getAllByRole('link');
const panel = () => screen.getByRole('region', { name: 'Selected concept' });

describe('concept graph', () => {
  it('starts on the neighbourhood of attention', async () => {
    await open('/concepts');
    expect(within(graph()).getByRole('link', { name: /^Attention, .*selected/ })).toBeVisible();
    expect(within(graph()).getByRole('link', { name: /^Softmax, .*needed first/ })).toBeVisible();
    expect(nodes().length).toBeLessThan(20);
    expect(within(panel()).getByRole('link', { name: 'Open concept page' })).toHaveAttribute(
      'href',
      '/concepts/attention',
    );
  });

  it('selects on click and keeps the choice in the URL', async () => {
    const router = await open('/concepts');
    await userEvent.click(within(graph()).getByRole('link', { name: /^Softmax,/ }));
    expect(router.state.location.search).toBe('?focus=softmax');
    expect(within(panel()).getByRole('heading', { level: 2 })).toHaveTextContent('Softmax');
  });

  it('can show everything needed first, or the whole map filtered by category', async () => {
    await open('/concepts?focus=attention');
    const near = nodes().length;
    await userEvent.click(screen.getByRole('radio', { name: 'All needed first' }));
    expect(nodes().length).toBeGreaterThan(near);
    await userEvent.click(screen.getByRole('radio', { name: 'Whole map' }));
    expect(nodes()).toHaveLength(concepts.length);
    await userEvent.selectOptions(screen.getByLabelText('Category'), 'Calculus');
    expect(nodes()).toHaveLength(concepts.filter((c) => c.group === 'Calculus').length);
  });

  it('opens the concept page with Enter, and is one tab stop with arrow keys', async () => {
    const router = await open('/concepts');
    expect(nodes().filter((n) => n.getAttribute('tabindex') === '0')).toHaveLength(1);
    const selected = within(graph()).getByRole('link', { name: /^Attention,/ });
    act(() => selected.focus());
    await userEvent.keyboard('{ArrowLeft}');
    expect(document.activeElement).toHaveAccessibleName(/needed first/);
    await userEvent.keyboard('{Enter}');
    await screen.findByRole('heading', { name: /^(Softmax|Dot product)$/, level: 1 });
    expect(router.state.location.pathname).toMatch(/^\/concepts\/(softmax|dot-product)$/);
  });

  it('finds a concept by search', async () => {
    const router = await open('/concepts');
    await userEvent.type(screen.getByLabelText('Search concepts'), 'cross entr');
    await userEvent.click(screen.getByRole('button', { name: 'Cross entropy' }));
    expect(router.state.location.search).toContain('focus=cross-entropy');
  });

  it('offers the same content as a list with prerequisite links', async () => {
    await open('/concepts?view=list');
    expect(screen.queryByRole('group', { name: /Concept graph/ })).toBeNull();
    const algebra = screen.getByRole('region', { name: 'Linear algebra' });
    expect(within(algebra).getAllByRole('link', { name: 'Vector' }).length).toBeGreaterThan(0);
    await userEvent.type(screen.getByLabelText('Search concepts'), 'zzzz');
    expect(screen.getByText(`0 of ${concepts.length} concepts`)).toBeVisible();
  });
});

describe('learning paths', () => {
  beforeEach(clearProgress);

  it('offers the next lesson after the completed ones', async () => {
    setCompleted('vectors', true);
    await open('/learning-paths/mathematics-for-machine-learning');
    expect(screen.getByText(/1 of 9 lessons completed/)).toBeVisible();
    expect(screen.getByRole('link', { name: /^Continue with/ })).toHaveAttribute(
      'href',
      '/learn/matrices',
    );
  });

  it('shows every path on the progress page and clears only after confirming', async () => {
    setCompleted('vectors', true);
    await open('/progress');
    const title = getPath('understanding-transformers')!.title;
    expect(screen.getByRole('link', { name: title })).toBeVisible();
    await userEvent.click(screen.getByRole('button', { name: 'Clear progress' }));
    await userEvent.click(screen.getByRole('button', { name: 'Keep it' }));
    expect(screen.getByText(/1 of 9 completed/)).toBeVisible();
    await userEvent.click(screen.getByRole('button', { name: 'Clear progress' }));
    await userEvent.click(screen.getByRole('button', { name: 'Clear everything' }));
    expect(screen.getByText(/0 of 9 completed/)).toBeVisible();
    expect(screen.getByText('Progress and saved experiments were cleared.')).toBeVisible();
  });
});
