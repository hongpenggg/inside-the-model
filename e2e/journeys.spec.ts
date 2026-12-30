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
