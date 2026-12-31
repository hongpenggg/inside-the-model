// Usage: node scripts/screenshot.cjs <baseUrl> <outPrefix> <dark|light> <width> <height> <fullPage 0|1> <path>...
// Prints page errors and console errors. Needs Playwright's Chromium.
const { chromium } = require('@playwright/test');
(async () => {
  const [base, prefix, theme, w, h, full, ...paths] = process.argv.slice(2);
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: +w, height: +h } });
  await p.addInitScript(
    (t) => localStorage.setItem('itm:theme', JSON.stringify({ v: 1, data: t })),
    theme,
  );
  p.on('pageerror', (e) => console.log('ERR', e.message));
  p.on('console', (m) => m.type() === 'error' && console.log('CON', m.text()));
  for (const path of paths) {
    await p.goto(base + path);
    await p.waitForLoadState('networkidle');
    await p.screenshot({
      path: `${prefix}${path.replace(/\W+/g, '_')}.png`,
      fullPage: full === '1',
    });
  }
  await b.close();
})();
