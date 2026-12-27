'use strict';

/** Smoke tests against an actual ATMS feed, with simulated partial and total outages. */
const assert = require('node:assert/strict');
const { chromium } = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');
const base = (process.env.WX_ATMS_URL || 'http://127.0.0.1:18627/wx').replace(/\/$/, '');
const target = base + '/static/atms.html';

async function nextImage(page, action) {
  const current = await page.locator('img.beam-raster').getAttribute('src');
  await action();
  await page.waitForFunction((prev) => {
    const next = document.querySelector('img.beam-raster');
    return next?.complete && next.src !== prev && document.getElementById('notice').hidden;
  }, current);
}

async function checkMap(browser, width) {
  const mobile = width < 800;
  const page = await browser.newPage({
    viewport: { width, height: mobile ? 814 : 854 }, hasTouch: mobile, isMobile: mobile,
    serviceWorkers: 'block',
  });
  try {
    const errors = [];
    page.setDefaultTimeout(25000);
    page.on('pageerror', (err) => errors.push(err.message));
    await page.goto(target, { waitUntil: 'domcontentloaded' });
    const image = page.locator('img.beam-raster');
    await image.waitFor();
    await page.waitForFunction(() => !document.getElementById('refresh').disabled);
    assert.equal(await image.count(), 1);
    assert.equal(await page.locator('#notice').isHidden(), true);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    const initial = await page.locator('#sampleCount').textContent();
    assert.match(initial, /[0-9]+ samples/);
    await page.locator('#map').focus();
    await page.keyboard.press('Enter');
    assert.equal(await page.locator('#readTitle').textContent(), 'Pinned location');
    const before = await page.locator('#coordinates').textContent();
    for (let n = 19; n <= 22; n++) {
      await nextImage(page, () => page.locator('[data-band="' + n + '"]').click());
      assert.match(await page.locator('#frequency').textContent(), /183.31/);
      assert.equal(await page.locator('#coordinates').textContent(), before);
      if (await page.locator('#reading').isVisible()) {
        const selected = await page.locator('.sample-row.active span:last-child').textContent();
        assert.equal(selected, (await page.locator('#temperature').textContent()) + ' K');
      }
    }
    await nextImage(page, () => page.locator('.switch').click());
    assert.equal(await page.locator('#legendUnit').textContent(), 'Hours ago');
    await page.locator('#unpin').click();
    await nextImage(page, () => page.locator('[data-band="18"]').click());
    assert.equal(await page.locator('#age').isChecked(), false);
    await nextImage(page, () => page.locator('#single').click());
    const first = await page.locator('#pass').inputValue();
    assert.match(first, /^n2[01]-\d{10}$/);
    assert.equal(await page.locator('#newer').isDisabled(), true);
    if (await page.locator('#pass option').count() > 1) {
      await nextImage(page, () => page.locator('#older').click());
      assert.notEqual(await page.locator('#pass').inputValue(), first);
      await nextImage(page, () => page.locator('#newer').click());
      assert.equal(await page.locator('#pass').inputValue(), first);
    }
    await nextImage(page, () => page.locator('#mosaic').click());
    await nextImage(page, () => page.locator('#window').selectOption('24'));
    await nextImage(page, () => page.locator('#sensor').selectOption('n21'));
    await page.locator('#guideOpen').click();
    assert.equal(await page.locator('#guide').isVisible(), true);
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#guide').isVisible(), false);
    await page.locator('#zoomIn').click();
    await page.locator('#home').click();
    const x = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert.equal(x, 0);
    assert.deepEqual(errors, []);
    console.log('Passed', width, initial, 'center', before || 'transparent gap', 'newest', first);
  } finally { await page.close(); }
}

async function offline(browser) {
  const page = await browser.newPage({ serviceWorkers: 'block' });
  try {
    page.setDefaultTimeout(25000);
    await page.route('**/passes.json*', (route) => route.abort());
    await page.goto(target, { waitUntil: 'domcontentloaded' });
    await page.locator('#retry').waitFor();
    assert.equal(await page.locator('img.beam-raster').count(), 0);
    await page.unroute('**/passes.json*');
    await page.route('**/atms/*.bin', (route) => route.abort(), { times: 1 });
    await page.locator('#retry').click();
    await page.waitForFunction(() => /incomplete/i.test(document.getElementById('noteText').textContent));
    await page.locator('#retry').click();
    await page.waitForFunction(() => document.getElementById('notice').hidden);
    assert.equal(await page.locator('img.beam-raster').count(), 1);
    console.log('Passed offline, partial swath, retry and recovery');
  } finally { await page.close(); }
}

(async () => {
  const browser = await chromium.launch({ headless: true, args: ['--disable-dev-shm-usage', '--disable-gpu'] });
  try {
    for (const width of [1390, 390, 320]) await checkMap(browser, width);
    await offline(browser);
  } finally { await browser.close(); }
})().catch((err) => { console.error(err); process.exitCode = 1; });
