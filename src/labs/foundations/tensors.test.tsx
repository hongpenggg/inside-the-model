import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { broadcastShapes, createRng, formatShape, randomShapePair } from '@/engine/core';
import { renderApp } from '@/test/render';

const PAGE = '/playground/tensors';
const open = async (lab: string) => {
  const user = userEvent.setup();
  await renderApp(`${PAGE}?lab=${lab}`);
  await screen.findByRole('group', { name: 'Presets' });
  return user;
};

describe('softmax lab', () => {
  it('keeps the probabilities when logits are huge, while the naive form fails', async () => {
    const user = await open('softmax');
    const probs = () => screen.getByText(/= 1\.0000$/).textContent;
    const before = probs();
    expect(before).toContain('0.6652 + 0.2447 + 0.0900');
    await user.click(screen.getByRole('button', { name: 'Huge logits' }));
    expect(probs()).toBe(before);
    expect(screen.getByText('The naive computation overflows here')).toBeInTheDocument();
    const naive = screen.getByRole('group', { name: 'Naive: exp(z / T)' });
    expect(within(naive).getAllByText('NaN')).toHaveLength(3);
  });

  it('adds classes up to six and removes them down to three', async () => {
    const user = await open('softmax');
    const add = screen.getByRole('button', { name: 'Add class' });
    expect(screen.getByRole('button', { name: 'Remove last' })).toBeDisabled();
    for (let i = 0; i < 3; i++) await user.click(add);
    expect(add).toBeDisabled();
    expect(screen.getByLabelText('Logit for newt')).toBeInTheDocument();
  });
});

describe('tensor shapes lab', () => {
  it('follows a value through a reshape and a permutation', async () => {
    const user = await open('tensor-shapes');
    const sentence = () => screen.getByText(/The selected value/);
    expect(sentence()).toHaveTextContent('index [1, 2], flat position 6');
    await user.click(screen.getByRole('button', { name: 'Swap two axes' }));
    expect(sentence()).toHaveTextContent('batch 0, feature 2, sequence 1, flat position 7');
  });

  it('explains an impossible reshape in place and recovers', async () => {
    const user = await open('tensor-shapes');
    await user.click(screen.getByRole('button', { name: 'Impossible reshape' }));
    expect(screen.getByRole('alert')).toHaveTextContent('24 values cannot be divided');
    const field = screen.getByLabelText('New shape');
    await user.clear(field);
    await user.type(field, '8, 3');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Result values' })).toBeInTheDocument();
  });
});

describe('broadcasting lab', () => {
  it('traces an output to its sources and reports a clash', async () => {
    const user = await open('broadcasting');
    await user.click(screen.getByRole('button', { name: 'Result, axis -2 1, axis -1 1: 22' }));
    expect(screen.getByText(/^result\[1, 1\]/)).toHaveTextContent('= 2 + 20 = 22');
    await user.click(screen.getByRole('button', { name: 'Incompatible' }));
    expect(screen.getByRole('alert')).toHaveTextContent('at axis -1');
  });

  it('marks a practice answer', async () => {
    const user = await open('broadcasting');
    await user.click(screen.getByRole('button', { name: 'Practise' }));
    // The default seed fixes the first question.
    const { a, b } = randomShapePair(createRng(7));
    const truth = broadcastShapes(a, b);
    if (truth.ok) {
      await user.type(screen.getByLabelText('Result shape'), formatShape(truth.shape).slice(1, -1));
      await user.click(screen.getByRole('button', { name: 'Check shape' }));
    } else await user.click(screen.getByRole('button', { name: 'Incompatible' }));
    expect(screen.getByText('Correct')).toBeInTheDocument();
    expect(screen.getByText('Score: 1 of 1')).toBeInTheDocument();
  });
});
