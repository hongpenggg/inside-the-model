import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { renderApp } from '@/test/render';

const readout = (label: string) => screen.getByText(label, { selector: 'dt' }).parentElement!;
const open = (lab: string) => renderApp(`/playground/loss-functions?lab=${lab}`);
const slider = (name: string) => screen.getByRole('slider', { name });

describe('regression losses', () => {
  it('moves a prediction by keyboard, recomputes and resets', async () => {
    const user = userEvent.setup();
    await open('loss-mse');
    (await screen.findByRole('slider', { name: 'Prediction 1' })).focus();
    expect(readout('Loss')).toHaveTextContent('0.9500');
    // Residual 1 becomes 2: (4 + 1 + 2.25 + 0.25 + 0.25) / 5
    await user.keyboard('{Shift>}{ArrowUp}{/Shift}');
    expect(readout('Loss')).toHaveTextContent('1.5500');
    await user.click(screen.getByRole('button', { name: 'Reset' }));
    expect(readout('Loss')).toHaveTextContent('0.9500');
  });

  it('shows how one outlier affects both losses', async () => {
    const user = userEvent.setup();
    await open('loss-mae');
    await user.click(await screen.findByRole('button', { name: 'One outlier' }));
    expect(readout('Loss')).toHaveTextContent('1.6000');
    expect(readout('MSE, same data')).toHaveTextContent('7.4000');
    const table = screen.getByRole('group', { name: /largest error, example 5/ });
    expect(within(table).getByRole('row', { name: /MSE/ })).toHaveTextContent('97%');
    expect(within(table).getByRole('row', { name: /MAE/ })).toHaveTextContent('75%');
  });
});

describe('binary cross entropy', () => {
  it('keeps probability and logit consistent and explains a confident mistake', async () => {
    const user = userEvent.setup();
    await open('loss-bce');
    (await screen.findByRole('slider', { name: 'Logit' })).focus();
    expect(screen.getByLabelText('Predicted probability')).toHaveAttribute(
      'aria-valuetext',
      '0.690',
    );
    await user.click(screen.getByRole('button', { name: 'Undecided' }));
    expect(readout('Loss')).toHaveTextContent('0.6931');
    expect(screen.getByLabelText('Predicted probability')).toHaveAttribute(
      'aria-valuetext',
      '0.500',
    );
    await user.click(screen.getByRole('button', { name: 'Confident and wrong' }));
    expect(screen.getByText(/Confident and wrong: only 0\.25%/)).toBeInTheDocument();
  });

  it('shows the naive computation failing at an extreme logit', async () => {
    const user = userEvent.setup();
    await open('loss-bce');
    await user.click(await screen.findByRole('button', { name: 'Logit of 1000, label 0' }));
    expect(readout('Loss')).toHaveTextContent('1000.0000');
    expect(screen.getByRole('row', { name: /Naive/ })).toHaveTextContent('Infinity');
    expect(screen.getByText(/The naive form has failed/)).toBeInTheDocument();
  });
});

describe('cross entropy and NLL', () => {
  it('changes with the target, the logits and the number of classes', async () => {
    const user = userEvent.setup();
    await open('loss-cross-entropy');
    (await screen.findByRole('slider', { name: 'Logit of cat' })).focus();
    expect(readout('Loss')).toHaveTextContent('0.4076');
    await user.click(screen.getByRole('radio', { name: 'dog' }));
    expect(readout('Loss')).toHaveTextContent('1.4076');
    await user.click(screen.getByRole('button', { name: /Add class/ }));
    expect(slider('Logit of owl')).toBeInTheDocument();
    slider('Logit of dog').focus();
    await user.keyboard('{End}');
    expect(slider('Logit of dog')).toHaveAttribute('aria-valuenow', '6');
  });

  it('matches NLL of log-softmax with cross entropy', async () => {
    await open('loss-nll');
    expect(await screen.findByText('Difference', { selector: 'dt' })).toBeInTheDocument();
    expect(readout('Loss')).toHaveTextContent('1.5460');
    expect(readout('Cross entropy of the logits')).toHaveTextContent('1.5460');
  });
});

describe('KL divergence', () => {
  it('keeps distributions normalised and explains an infinite value', async () => {
    const user = userEvent.setup();
    await open('loss-kl-divergence');
    (await screen.findByRole('slider', { name: 'P of cat' })).focus();
    expect(readout('Loss')).toHaveTextContent('0.3532');
    await user.keyboard('{End}');
    expect(slider('P of dog')).toHaveAttribute('aria-valuenow', '0');
    // One-hot P against uniform Q is ln 4.
    expect(readout('Loss')).toHaveTextContent('1.3863');
    await user.click(screen.getByRole('button', { name: 'Q says impossible' }));
    expect(readout('Loss')).toHaveTextContent('∞');
    expect(screen.getByText(/Here that is fox and owl/)).toBeInTheDocument();
  });
});

describe('InfoNCE', () => {
  it('steps through anchors and responds to temperature and dragging', async () => {
    const user = userEvent.setup();
    await open('loss-info-nce');
    await user.click(await screen.findByRole('button', { name: 'All collapsed' }));
    expect(readout('Loss')).toHaveTextContent('1.0986');
    expect(screen.getByText(/Anchor 1 gives its positive probability 0\.333/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Next step' }));
    expect(screen.getByText(/Anchor 2 gives its positive/)).toBeInTheDocument();
    slider('Positive 1, angle').focus();
    await user.keyboard('{Shift>}{ArrowLeft}{/Shift}');
    expect(readout('Loss')).not.toHaveTextContent('1.0986');
  });
});

describe('hinge', () => {
  it('has a flat region beyond the margin', async () => {
    const user = userEvent.setup();
    await open('loss-hinge');
    await screen.findByRole('slider', { name: 'Score' });
    expect(readout('Loss')).toHaveTextContent('0.6000');
    await user.click(screen.getByRole('button', { name: 'Beyond the margin' }));
    expect(readout('Loss')).toHaveTextContent('0.0000');
    expect(screen.getByText(/so is the gradient/)).toBeInTheDocument();
  });
});
