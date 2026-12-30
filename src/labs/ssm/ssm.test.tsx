import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const at = (lab: string) => `/playground/state-space?lab=${lab}`;
const outputLine = () => screen.getByTestId('output-line').textContent;

describe('state evolution lab', () => {
  it('steps through the recurrence, edits the input by keyboard and resets', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/state-space');
    await screen.findByText(/the input is 1\.00 and the output is 0\.792/);
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText(/Step 2: the input is 0\.00/)).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Back to start' }));
    screen.getByRole('slider', { name: 'Input at step 1' }).focus();
    await user.keyboard(
      '{ArrowUp}{ArrowUp}{ArrowUp}{ArrowUp}{ArrowUp}{ArrowUp}{ArrowUp}{ArrowUp}{ArrowUp}{ArrowUp}',
    );
    expect(outputLine()).toContain('= 1.584');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(outputLine()).toContain('= 0.792');
  });

  it('explains what goes wrong in the unstable preset', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/state-space');
    await user.click(await screen.findByRole('button', { name: 'Unstable system' }));
    expect(screen.getByText('This system is unstable')).toBeVisible();
    expect(screen.getByText(/magnitude 1\.649/)).toBeVisible();
  });
});

describe('discretization lab', () => {
  it('shows Euler going unstable while the zero-order hold stays exact', async () => {
    const user = userEvent.setup();
    await renderApp(at('discretization'));
    const row = async (m: string) => (await screen.findByTestId(`row-${m}`)).textContent;
    expect(await row('euler')).toContain('0.397');
    expect(screen.queryByText('Forward Euler is unstable at this step size')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Euler unstable' }));
    expect(screen.getByText('Forward Euler is unstable at this step size')).toBeVisible();
    expect(await row('euler')).toContain('1.400, unstable');
    expect(await row('zoh')).toContain('below 1e−9');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(await row('euler')).toContain('0.397');
  });

  it('gives the zero-order hold an error when the input is not held', async () => {
    const user = userEvent.setup();
    await renderApp(at('discretization'));
    await user.click(await screen.findByRole('radio', { name: 'sin 2t' }));
    expect(screen.getByTestId('row-zoh').textContent).toContain('0.367');
  });
});

describe('duality lab', () => {
  it('steps, selects an entry, changes a preset and resets', async () => {
    const user = userEvent.setup();
    await renderApp(at('state-space-duality'));
    await screen.findByText(/Position 4: both forms give y = −0\.3000/);
    expect(screen.getByTestId('entry').textContent).toContain('= 0.2000');
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText(/Position 5: both forms give y = 1\.0000/)).toBeVisible();
    const matrix = screen.getByRole('group', { name: 'Matrix M' });
    await user.click(within(matrix).getByRole('button', { name: /row 5, column 2/ }));
    expect(screen.getByTestId('entry').textContent).toContain('= 0.3600');
    await user.click(screen.getByRole('button', { name: 'a = 0: no memory' }));
    expect(screen.getByTestId('entry').textContent).toContain('M = 0.0000');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByTestId('entry').textContent).toContain('= 0.2000');
  });
});
