import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';
import { buildMask, selfAttention } from './attention/selfAttention';
import { embedWord, parseSentence, projections } from './attention/toy';

const at = (lab: string) => renderApp(`/playground/attention?lab=${lab}`);
// Labs load lazily, which can take longer than the default second when the whole suite runs.
const slow = { timeout: 8000 };
const weights = () =>
  within(screen.getByRole('list', { name: 'Attention weights' }))
    .getAllByRole('listitem')
    .map((li) => li.textContent);
const output = () => screen.getByRole('group', { name: 'Output' });
const token = (name: string) =>
  within(screen.getByRole('group', { name: 'Query token' })).getByRole('button', { name });

describe('self-attention helper', () => {
  const x = 'the dog saw the cat'.split(' ').map((w) => embedWord(w));
  const none = [false, false, false, false, false];

  it('matches an independent NumPy computation, with and without the causal mask', () => {
    const open = selfAttention(x, projections(2), buildMask('none', none));
    [0.032399, 0.364379, 0.069043, 0.032399, 0.50178].forEach((w, j) =>
      expect(open.weights[1]![j]).toBeCloseTo(w, 6),
    );
    expect(open.output[1]![0]).toBeCloseTo(0.85001, 5);
    const causal = selfAttention(x, projections(2), buildMask('causal', none));
    expect(causal.weights[1]!.slice(2)).toEqual([0, 0, 0]);
    expect(causal.weights[1]![0]).toBeCloseTo(0.081655, 6);
    expect(causal.output[1]![1]).toBeCloseTo(0.283669, 6);
  });
  it('leaves a fully masked row empty without producing NaN', () => {
    const pad = [true, false, false];
    const r = selfAttention(x.slice(0, 3), projections(3), buildMask('both', pad));
    expect(r.dead).toEqual([true, false, false]);
    expect(r.weights[0]).toEqual([0, 0, 0]);
    expect(r.output[0]).toEqual([0, 0, 0]);
    expect([...r.weights, ...r.output].flat().every(Number.isFinite)).toBe(true);
    expect(r.weights[1]!.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it('gives the same word the same row and validates sentence length', () => {
    expect(embedWord('zebra')).toEqual(embedWord('Zebra'));
    expect(parseSentence('one two').error).toMatch(/3 to 6/);
    expect(parseSentence('a b c d e f g').error).toMatch(/has 7/);
    expect(parseSentence('  a  b c ').tokens).toEqual(['a', 'b', 'c']);
  });
});

describe('self-attention lab', { timeout: 30000 }, () => {
  it('follows the selected token, masks, steps, edits and resets', async () => {
    const user = userEvent.setup();
    await at('self-attention');
    await screen.findByRole('group', { name: 'Query token' }, slow);
    expect(weights()[1]).toBe('cat: 84.4%');
    expect(output()).toHaveTextContent('Output for “cat”: [0.85, 0.23]');

    await user.click(token('sat'));
    expect(token('sat')).toHaveAttribute('aria-pressed', 'true');
    expect(weights()[1]).not.toBe('cat: 84.4%');
    expect(output()).toHaveTextContent('Output for “sat”');

    await user.click(screen.getByRole('radio', { name: 'Causal' }));
    expect(weights()[3]).toBe('down: masked');
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByRole('group', { name: 'W_Q' })).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /step 6:/ }));
    expect(
      within(screen.getByRole('group', { name: 'Masked scores' })).getAllByText(
        ', removed by the mask',
      ),
    ).toHaveLength(6);
    await user.click(screen.getByRole('button', { name: /step 4:/ }));
    const scores = screen.getByRole('group', { name: 'Scores Q Kᵀ' });
    await user.click(within(scores).getByRole('button', { name: /row cat, column the:/ }));
    expect(screen.getByText(/query “cat” · key “the”/)).toHaveTextContent('=');
    expect(token('cat')).toHaveAttribute('aria-pressed', 'true');

    const before = output().textContent;
    const cell = screen.getByRole('textbox', { name: 'Embedding table, row cat, column 1' });
    await user.clear(cell);
    await user.type(cell, '-2');
    expect(output().textContent).not.toBe(before);

    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(weights()[1]).toBe('cat: 84.4%');
  });

  it('rejects a bad sentence and explains a row with every key masked', async () => {
    const user = userEvent.setup();
    await at('self-attention');
    const input = await screen.findByLabelText('Sentence, 3 to 6 words', undefined, slow);
    await user.clear(input);
    await user.type(input, 'too short');
    expect(screen.getByRole('alert')).toHaveTextContent('This has 2');

    await user.click(screen.getByRole('button', { name: 'Nothing to attend to' }));
    await user.click(token('<pad>'));
    expect(screen.getByText('Every key is masked for this query')).toBeInTheDocument();
    expect(output()).toHaveTextContent('[0.00, 0.00]');
    expect(screen.queryByText(/NaN/, { selector: 'td, div, li, span' })).not.toBeInTheDocument();
  });
});

describe('multi-head lab', { timeout: 30000 }, () => {
  it('shows one heatmap per head, explains an invalid split and keeps the parameter count', async () => {
    const user = userEvent.setup();
    await at('multi-head');
    const heads = await screen.findByRole('group', { name: 'Number of heads h' }, slow);
    expect(screen.getAllByRole('group', { name: /^Head \d weights$/ })).toHaveLength(2);
    const params = () => screen.getByText('Parameters', { selector: 'dt' }).parentElement!;
    expect(params()).toHaveTextContent('256');

    await user.click(within(heads).getByRole('radio', { name: '4' }));
    expect(screen.getAllByRole('group', { name: /^Head \d weights$/ })).toHaveLength(4);
    expect(params()).toHaveTextContent('256');

    await user.click(within(heads).getByRole('radio', { name: '3' }));
    expect(screen.getByText(/8 \/ 3 is not a whole number/)).toBeInTheDocument();
    expect(screen.queryByRole('group', { name: /weights$/ })).not.toBeInTheDocument();
    expect(within(heads).getByRole('radio', { name: '3' })).toBeChecked();

    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getAllByRole('group', { name: /^Head \d weights$/ })).toHaveLength(2);
  });
});

describe('positional encoding lab', { timeout: 30000 }, () => {
  it('shows order blindness, a short learned table and RoPE relative offsets', async () => {
    const user = userEvent.setup();
    await at('positional-encoding');
    await screen.findByRole('group', { name: 'X + PE' }, slow);
    expect(screen.getByText('Largest difference: 0.')).toBeInTheDocument();
    await user.click(screen.getByRole('switch', { name: /Add sinusoidal positions/ }));
    expect(screen.queryByText('Largest difference: 0.')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Past the learned table' }));
    expect(screen.getByText(/needs position 7, which has no learned vector/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'RoPE pair' }));
    const dot = () => screen.getByText('Rotated q · k', { selector: 'dt' }).parentElement!;
    // q = (2, 0.5) at 2 rad, k = (1, 1.5) at 4 rad.
    expect(dot()).toHaveTextContent('−3.418');
    await user.click(screen.getByRole('button', { name: 'Shift both positions by 5' }));
    expect(dot()).toHaveTextContent('−3.418');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByRole('group', { name: 'X + PE' })).toBeInTheDocument();
  });
});
