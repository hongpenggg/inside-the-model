import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const readout = (label: string) => screen.getByText(label, { selector: 'dt' }).parentElement!;

describe('matrix transformation lab', () => {
  it('maps x, explains a singular matrix and compares composition orders', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab?lab=matrix-transform');
    await screen.findByLabelText('x, component 1');
    expect(readout('Output y = Wx')).toHaveTextContent('[4, 2]');
    expect(readout('Determinant of W')).toHaveTextContent('2.00');

    await user.click(screen.getByRole('button', { name: 'Collapse' }));
    expect(screen.getByText('W has no inverse')).toBeInTheDocument();
    expect(readout('Determinant of W')).toHaveTextContent('0.00');

    await user.click(screen.getByRole('button', { name: 'Shear and rotate' }));
    expect(readout('Output y = VWx')).toHaveTextContent('[−2, 3]');
    await user.click(screen.getByRole('radio', { name: 'V then W' }));
    expect(readout('Output y = WVx')).toHaveTextContent('[−1, 1]');
  });
});

describe('matrix multiplication lab', () => {
  const product = () => screen.getByRole('group', { name: 'Product AB' });

  it('steps through output cells and writes out each product', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab?lab=matrix-multiplication');
    await screen.findByRole('group', { name: 'Product AB' });
    expect(screen.getByText(/1×7 \+ 2×9 \+ 3×11/)).toHaveTextContent('= 7 + 18 + 33 = 58');
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText(/1×8 \+ 2×10 \+ 3×12/)).toHaveTextContent('= 64');
    await user.click(within(product()).getByRole('button', { name: /^row 2, column 1:/ }));
    expect(screen.getByText(/4×7 \+ 5×9 \+ 6×11/)).toHaveTextContent('= 139');
  });

  it('explains incompatible shapes in place and recovers when they are fixed', async () => {
    const user = userEvent.setup();
    await renderApp('/playground/matrix-lab?lab=matrix-multiplication');
    await user.click(await screen.findByRole('button', { name: 'Incompatible shapes' }));
    expect(screen.getByRole('alert')).toHaveTextContent('3 ≠ 2');
    expect(screen.queryByRole('group', { name: 'Product AB' })).not.toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('Rows of B'), '3');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(product()).toBeInTheDocument();
  });
});
