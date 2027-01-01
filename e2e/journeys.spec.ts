import { expect, test } from './helpers';

test('theme choice persists across pages and refresh', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Switch to light theme' }).click();
  await page.getByRole('link', { name: 'Explore', exact: true }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
});

test('a lesson opens directly by URL and survives a refresh', async ({ page }) => {
  await page.goto('/learn/vectors');
  await page.reload();
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Vectors and geometry');
});

test('a lab configuration is kept in the URL', async ({ page }) => {
  await page.goto('/playground/matrix-lab');
  await page.getByRole('button', { name: 'Orthogonal' }).click();
  await expect(page).toHaveURL(/c=/);
  await page.reload();
  await expect(page.getByLabel('b, x')).toHaveValue('-1');
  await page.getByRole('button', { name: 'Reset' }).click();
  await expect(page).not.toHaveURL(/c=/);
});

test('gradient descent: change the learning rate, run, reset', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('link', { name: 'Playgrounds', exact: true }).first().click();
  await page.getByRole('link', { name: /Gradient descent lab/ }).click();
  const rate = page.getByRole('slider', { name: 'Learning rate' });
  const initial = await rate.inputValue();
  await rate.focus();
  await page.keyboard.press('ArrowRight');
  await expect(rate).not.toHaveValue(initial);
  await expect(page.getByText(/^Point 1 of/)).toBeVisible();
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await expect(page.getByText(/^Point ([3-9]|\d\d+) of/)).toBeVisible();
  await page.getByRole('button', { name: 'Reset', exact: true }).click();
  await expect(rate).toHaveValue(initial);
  await expect(page.getByText(/^Point 1 of/)).toBeVisible();
});

test('loss functions: a new predicted probability changes the loss', async ({ page }) => {
  await page.goto('/playground/loss-functions');
  await page.getByRole('link', { name: 'Binary cross entropy' }).click();
  const loss = page.getByText('Loss', { exact: true }).first().locator('..');
  await expect(loss).toContainText('0.3711');
  await page.getByRole('slider', { name: 'Predicted probability' }).focus();
  await page.keyboard.press('Home');
  await expect(loss).not.toContainText('0.3711');
});

test('attention: select a token and inspect its weights and output', async ({ page }) => {
  await page.goto('/playground/attention');
  const tokens = page.getByRole('group', { name: 'Query token' });
  const output = page.getByText(/^Output for/).first();
  await expect(output).toContainText('cat');
  const before = await output.innerText();
  await tokens.getByRole('button', { name: /sat/ }).click();
  await expect(output).toContainText('sat');
  expect(await output.innerText()).not.toBe(before);
  // Step to the softmax and read the row of weights.
  for (let i = 0; i < 6; i++) await page.getByRole('button', { name: 'Next step' }).click();
  await expect(page.getByLabel('Attention weights').first()).toBeVisible();
});

test('transformer: walk through a block and read the tensor shapes', async ({ page }) => {
  await page.goto('/playground/transformer');
  for (const stage of ['Multi-head attention', 'Feed-forward']) {
    await page.getByRole('button', { name: stage, exact: true }).click();
    await expect(page.getByText('Output shape').first().locator('..')).toContainText('[4, 8]');
  }
  await page.getByText('Post-LayerNorm', { exact: true }).click();
  await expect(page.getByText(/This example uses/)).toContainText('post-LayerNorm');
});

test('mamba: stepping through the sequence changes the hidden state', async ({ page }) => {
  await page.goto('/playground/mamba');
  const state = page.getByRole('region', { name: 'Hidden state' });
  await expect(page.getByText('Step 1 of 6')).toBeVisible();
  const before = await state.innerText();
  await page.getByRole('button', { name: 'Next step' }).click();
  await expect(page.getByText('Step 2 of 6')).toBeVisible();
  expect(await state.innerText()).not.toBe(before);
});

test('every page credits its maker', async ({ page }) => {
  await page.goto('/');
  const credit = page.getByRole('link', { name: 'A personal project by hongpenggg' });
  await expect(credit).toHaveCount(2);
  await page.goto('/learn/attention');
  await expect(page.locator('footer').locator(credit)).toHaveAttribute(
    'href',
    'https://hongpenggg.github.io',
  );
});
