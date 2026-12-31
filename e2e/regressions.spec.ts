import { expect, test } from '@playwright/test';

for (const [path, label] of [
  ['/explore', 'Search topics'],
  ['/concepts', 'Search concepts'],
] as const)
  test(`fast typing in "${label}" keeps every letter`, async ({ page }) => {
    await page.goto(path);
    const box = page.getByLabel(label);
    await box.pressSequentially('attention', { delay: 25 });
    await expect(box).toHaveValue('attention');
    await box.press('Home');
    await box.pressSequentially('self ', { delay: 25 });
    await expect(box).toHaveValue('self attention');
    await expect(page).toHaveURL(/q=self/);
  });

test('Reset clears a configuration that cannot be computed', async ({ page }) => {
  await page.goto('/playground/neural-network?lab=dense-layer&c={"x":[1,2]}');
  const error = page.getByText('This configuration cannot be computed');
  await expect(error).toBeVisible();
  await page.getByRole('button', { name: 'Reset', exact: true }).click();
  await expect(error).toBeHidden();
});

test('choosing the open tab again keeps the settings in the link', async ({ page }) => {
  await page.goto('/playground/gradient-descent?lab=descent-2d&c={"lr":0.2}');
  await expect(page.getByRole('heading', { level: 2 }).first()).toBeVisible();
  await page.locator('main nav a[aria-current="page"]').click();
  await page.waitForTimeout(500);
  await expect(page).toHaveURL(/c=/);
});

test('a link to a lesson section scrolls to it', async ({ page }) => {
  await page.goto('/learn/learning-rate#check');
  await expect(page.locator('#check')).toBeInViewport();
});

test('a link with unreadable settings says so', async ({ page }) => {
  await page.goto('/playground/gradient-descent?lab=descent-2d&c={"lr":0.');
  await expect(page.getByText(/settings in this link could not be read/)).toBeVisible();
});

test('Reset in a lesson returns to the setup the text describes', async ({ page }) => {
  await page.goto('/learn/adam');
  const rate = page.getByRole('slider', { name: /learning rate/i }).first();
  await expect(rate).toBeVisible();
  const before = await rate.inputValue();
  await rate.press('End');
  expect(await rate.inputValue()).not.toBe(before);
  await page.getByRole('button', { name: 'Reset', exact: true }).first().click();
  await expect(rate).toHaveValue(before);
});

test('the phone menu closes when the open section is chosen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto('/explore?q=a');
  const toggle = page.locator('header button[aria-expanded]');
  await toggle.click();
  await page.locator('header').getByRole('link', { name: 'Explore' }).last().click();
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
});

test('playback that has finished stays stopped when the trace gets longer', async ({ page }) => {
  await page.goto('/playground/inference?lab=kv-cache');
  await page.getByRole('slider', { name: /tokens to decode/i }).press('Home');
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Next step' })).toBeDisabled({ timeout: 15_000 });
  await page.getByRole('slider', { name: /tokens to decode/i }).press('End');
  await expect(page.getByRole('button', { name: 'Play', exact: true })).toBeVisible();
});

test('choosing an equation symbol twice clears its highlight', async ({ page }) => {
  await page.goto('/playground/attention');
  const symbol = page.locator('aside button[aria-pressed]').first();
  await symbol.click();
  await expect(page.locator('[data-on]')).not.toHaveCount(0);
  await symbol.click();
  await expect(page.locator('[data-on]')).toHaveCount(0);
});

test('a double click opens a concept, but not on empty graph space', async ({ page }) => {
  await page.goto('/concepts?view=graph');
  const node = page.locator('[data-node="softmax"]').first();
  await node.click();
  await page.waitForTimeout(1000);
  const canvas = await page.locator('svg:has([data-node])').first().boundingBox();
  if (!canvas) throw new Error('The graph is not drawn.');
  await page.mouse.dblclick(canvas.x + canvas.width - 6, canvas.y + canvas.height - 6);
  await page.waitForTimeout(300);
  await expect(page).toHaveURL(/\/concepts\?/);
  await page.locator('[data-node="softmax"]').first().dblclick();
  await expect(page).toHaveURL(/\/concepts\/softmax$/);
});
