'use strict';

/** Exercise the day layer on a completed, explicitly selected WX Viewer run. */
const assert = require('node:assert/strict');
const {chromium, devices} = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');
const base = (process.env.WX_TEST_URL || 'http://127.0.0.1:18274').replace(/\/$/, '');
const run = process.env.WX_TEST_RUN;
const key = 'pop_24h';
const frames = Array.from({length: 37}, (_, i) => i + 24);
const placeholder = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jfN0AAAAASUVORK5CYII=', 'base64');
assert.match(run || '', /^\d{10}$/, 'Set WX_TEST_RUN to a completed forecast with pop_24h');

async function checkPoint(request) {
  const api = base + '/api';
  const inventory = await request.get(api + '/available/plains/' + run);
  const layers = await inventory.json();
  assert.deepEqual(layers[key], frames);
  const scale = await request.get(api + '/legend/' + key + '?model=plains');
  assert.ok(scale.ok());
  assert.equal((await scale.json()).unit, '%');
  for (const h of [23, 24, 25, 42, 60, 61]) {
    const path = api + '/value/plains/' + run + '/' + h + '/';
    const suffix = '?lat=39.0997&lon=-94.5786';
    const res = await request.get(path + key + suffix);
    if (h < 24 || h > 60) {
      assert.equal(res.status(), 404);
      continue;
    }
    assert.equal(res.status(), 200);
    const value = await res.json();
    assert.equal(value.period_hours, 24);
    assert.equal(value.unit, '%');
    assert.ok(value.value >= 0 && value.value <= 100);
    assert.equal(value.fxx, h);
    assert.match(value.label, /0\.01/);
  }
  const data = await request.get(api + '/grid/plains/' + run + '/24/' + key);
  assert.equal(data.status(), 200);
  assert.ok((await data.body()).length > 32);
  console.log('Passed hourly availability, legend, points, missing hours and binary overlay.');
}

async function checkViewer(browser, mobile) {
  const context = await browser.newContext({
    ...(mobile ? devices['iPhone 13'] : {viewport: {width: 1440, height: 920}}),
    serviceWorkers: 'block',
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.route('**/*', route => {
    const u = new URL(route.request().url());
    if (u.origin === new URL(base).origin || u.protocol === 'data:' || u.protocol === 'blob:') return route.continue();
    return route.request().resourceType() === 'image'
      ? route.fulfill({contentType:'image/png', body:placeholder}) : route.abort();
  });
  const address = base + (mobile ? '/mobile.html' : '/') +
    '?view=models&model=plains&param=' + key + '&fxx=24&run=' + run + '&lat=39.1&lon=-94.6&z=5';
  const stateOfView = m => {
    const model = m ? S : state;
    const image = model.overlayLayer?.getElement();
    const range = m ? S.modelAvailability?.pop_24h : state.availableByParam?.pop_24h;
    return {
      model: model.model, run: model.runId, image: image?.src, loaded: image?.complete,
      width: image?.naturalWidth, height: image?.naturalHeight, range,
      frame: m ? S.fxx : state.currentFxx, legend: document.querySelector('#legendLabel')?.textContent,
      url: location.href,
    };
  };
  const loaded = ({mobile, h}) => {
    const image = (mobile ? S : state).overlayLayer?.getElement();
    return Boolean(image?.complete && image.naturalWidth && image.src.includes('/pop_24h/f' + h + '.'));
  };
  try {
    await page.goto(address, {waitUntil:'domcontentloaded'});
    await page.waitForFunction(loaded, {mobile, h:24}, {timeout:20000});
    const seen = await page.evaluate(stateOfView, mobile);
    assert.equal(seen.model, 'plains');
    assert.equal(seen.run, run);
    assert.equal(seen.frame, 24);
    assert.deepEqual(seen.range, frames);
    await page.waitForFunction(() => /0\.01/.test(document.querySelector('#legendLabel')?.textContent || ''), undefined, {timeout:10000});
    // A drag can reach only the frames this tab has finished downloading.
    await page.waitForFunction(m => {
      const slider = m ? scrubSlider : scrubber;
      const end = Number(slider.max);
      return end === 36 && window.ViewerUI.frames.clamp(end) === end;
    }, mobile, {timeout:60000});
    await page.evaluate(m => {
      const slider = m ? scrubSlider : scrubber;
      slider.value = slider.max;
      slider.dispatchEvent(new Event('input', {bubbles:true}));
    }, mobile);
    await page.waitForFunction(loaded, {mobile, h:60}, {timeout:15000});
    const last = await page.evaluate(stateOfView, mobile);
    assert.equal(last.frame, 60);
    const label = await page.evaluate(m => {
      if (m) openSheet();
      const btn = document.querySelector((m ? '.sheet-item' : '.param-btn') + '[data-param="pop_24h"]');
      return btn && btn.textContent.trim();
    }, mobile);
    assert.match(label || '', /0\.01/);
    assert.deepEqual(errors, []);
    console.log(mobile ? 'Mobile' : 'Desktop', label, last.legend, seen.width + '×' + seen.height, 'F24–60');
  } catch (err) {
    console.error(mobile ? 'Mobile' : 'Desktop', errors, await page.evaluate(stateOfView, mobile).catch(() => 'no model state'));
    throw err;
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({headless:true, executablePath:process.env.WX_CHROMIUM || undefined, args:['--no-sandbox', '--disable-dev-shm-usage']});
  try {
    const context = await browser.newContext();
    await checkPoint(context.request);
    await context.close();
    await checkViewer(browser, false);
    await checkViewer(browser, true);
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
