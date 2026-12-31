import { expect, test } from '@playwright/test';

test('completed lessons and saved experiments survive a refresh and can be cleared', async ({
  page,
}) => {
  await page.goto('/learn/attention');
  await page.getByRole('button', { name: 'Mark as complete' }).click();
  await page.goto('/playground/transformer');
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  const name = page.getByRole('textbox', { name: 'Name' });
  await name.fill('My block');
  await page.getByRole('button', { name: 'Save on this device' }).click();

  await page.goto('/progress');
  await page.reload();
  await expect(page.getByText('1 of 13 completed').first()).toBeVisible();
  await page.getByRole('link', { name: 'My block' }).click();
  await expect(page).toHaveURL(/\/playground\/transformer\?.*c=/);

  await page.goto('/progress');
  await page.getByRole('button', { name: 'Clear progress' }).click();
  await page.getByRole('button', { name: 'Clear everything' }).click();
  await page.reload();
  await expect(page.getByText('Nothing here yet.')).toBeVisible();
});

test('damaged saved data falls back to defaults with a message', async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem('itm:progress', '{not json');
    localStorage.setItem('itm:experiments', '{"v":1,"data":42}');
  });
  await page.goto('/progress');
  await expect(page.getByRole('heading', { level: 1, name: 'Your progress' })).toBeVisible();
  await expect(page.getByText(/could not be read/)).toBeVisible();
});

test('a damaged lab link opens the lab with its defaults', async ({ page }) => {
  await page.goto('/playground/attention?c=%7Bbroken');
  await expect(page.getByRole('group', { name: 'Query token' })).toBeVisible();
});

test('the site can be used from the keyboard with reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto('/playground/mamba');
  await expect(page.getByText('Step 1 of 6')).toBeVisible();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('link', { name: /skip to/i })).toBeFocused();
  await page.keyboard.press('Enter');
  await page.getByRole('button', { name: 'Next step' }).focus();
  await page.keyboard.press('Enter');
  await expect(page.getByText('Step 2 of 6')).toBeVisible();
  const longest = await page.evaluate(() =>
    Math.max(
      ...[...document.querySelectorAll('*')].map(
        (e) => parseFloat(getComputedStyle(e).transitionDuration) || 0,
      ),
    ),
  );
  expect(longest).toBeLessThan(0.01);
});

test('every playground tab, lesson and path linked from the index pages opens cleanly', async ({
  page,
}) => {
  test.setTimeout(120_000);
  const problems: string[] = [];
  page.on('pageerror', (e) => problems.push(`${page.url()} ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') problems.push(`${page.url()} ${m.text()}`);
  });
  const links = new Set<string>();
  for (const index of ['/playground', '/explore', '/learn']) {
    await page.goto(index);
    await expect(page.locator('main h1')).toBeVisible();
    const hrefs = page.locator('main a[href^="/"]');
    for (const href of await hrefs.evaluateAll((all) => all.map((a) => a.getAttribute('href'))))
      if (href) links.add(href);
  }
  expect(links.size).toBeGreaterThan(80);
  for (const href of links) {
    await page.goto(href);
    await expect(page.locator('main h1'), href).toBeVisible();
    await expect(page.locator('main h1'), href).not.toContainText(/not found/i);
  }
  expect(problems).toEqual([]);
});
