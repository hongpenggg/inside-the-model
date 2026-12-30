import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const hidden = () => screen.getByRole('region', { name: 'Hidden state' });

describe('selective scan lab', () => {
  it('steps through the sequence and changes the hidden state', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/mamba');
    await screen.findByText('Step 1 of 6');
    const first = hidden().textContent;
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText('Step 2 of 6')).toBeInTheDocument();
    expect(hidden().textContent).not.toBe(first);
    // Δ ≈ 3.049 at the marked token writes 7.198 into the first component.
    expect(hidden()).toHaveTextContent('7.198');
  });

  it('explains the edge case where nothing is selective, and Reset restores the default', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/mamba');
    await screen.findByText('Step 1 of 6');
    const comparison = screen.getByRole('region', { name: 'Time-invariant comparison' });
    expect(comparison).toHaveTextContent('no single kernel');
    await user.click(screen.getByRole('button', { name: 'Not selective' }));
    expect(screen.getByRole('region', { name: 'Time-invariant comparison' })).toHaveTextContent(
      'the layer is not selective',
    );
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByRole('region', { name: 'Time-invariant comparison' })).toHaveTextContent(
      'no single kernel',
    );
  });

  it('changes the result when a control changes, and shows every step on request', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/mamba');
    await screen.findByText('Step 1 of 6');
    await user.click(screen.getByRole('button', { name: 'Go to step 2, PIN' }));
    await user.click(screen.getByRole('radio', { name: 'Exact hold' }));
    expect(hidden()).toHaveTextContent('2.249');
    await user.click(screen.getByRole('switch', { name: 'Show all steps' }));
    const table = screen.getByRole('table', { name: 'All steps' });
    expect(within(table).getAllByRole('row')).toHaveLength(7);
    await user.click(screen.getByRole('switch', { name: /Override Δ by hand/ }));
    expect(screen.getByRole('slider', { name: 'Δ of token 2, PIN' })).toBeInTheDocument();
  });
});

describe('Mamba block lab', () => {
  it('plays through named stages and checks token-by-token generation', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/mamba?lab=mamba-block');
    await screen.findByText('Stage 1 of 10');
    const flow = screen.getByRole('group', { name: 'Data flow' });
    expect(within(flow).getAllByRole('button')).toHaveLength(10);
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByRole('region', { name: 'Stage: Split' })).toBeInTheDocument();
    await user.click(within(flow).getByRole('button', { name: /^Output projection/ }));
    expect(screen.getByRole('region', { name: 'One token at a time' })).toHaveTextContent(
      'less than 10⁻¹²',
    );
    expect(screen.getByRole('region', { name: 'Parameters' })).toHaveTextContent('264 in total');
    await user.click(screen.getByRole('button', { name: 'd_state 2, d_conv 2' }));
    expect(screen.getByRole('region', { name: 'Parameters' })).toHaveTextContent('200 in total');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByRole('region', { name: 'Parameters' })).toHaveTextContent('264 in total');
    expect(screen.getByText('Stage 1 of 10')).toBeInTheDocument();
  });
});
