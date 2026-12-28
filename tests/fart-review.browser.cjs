'use strict';

// Exercise an offline, already scored radar report. It must need no network.
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');

async function inspect() {
    if (!process.argv[2]) throw new Error('Pass the path of a completed private review');
    const file = path.resolve(process.argv[2]);
    const errors = [];
    const browser = await chromium.launch({ headless: true, args: ['--disable-dev-shm-usage'] });
    try {
        const page = await browser.newPage({ viewport: { width: 1240, height: 1080 }, offline: true });
        page.on('request', function blockRemote(req) {
            if (!/^(file|data):/.test(req.url())) errors.push(req.url());
        });
        page.on('pageerror', function captureError(err) { errors.push(String(err)); });
        await page.goto(pathToFileURL(file).href);
        const cases = page.locator('#cases button');
        assert.ok((await cases.count()) >= 3);
        assert.equal(await page.locator('#hours button').count(), 3);
        assert.equal(await page.locator('#display button').count(), 3);
        assert.ok((await page.locator('#daily tr').count()) > 0);
        const mainTitle = await page.locator('h1').textContent();
        assert.match(mainTitle, /r29a/);
        await page.locator('#influence summary').click();
        for (const width of [1240, 900, 761, 650, 430, 390, 320]) {
            await page.setViewportSize({ width, height: 1040 });
            const overflow = await page.evaluate(function clipped() {
                return [document.documentElement, ...document.querySelectorAll('figure, table, .scroller, .totals > div, #location, button')]
                    .filter(e => e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 2)
                    .map(e => [e.tagName, e.scrollWidth, e.clientWidth]);
            });
            assert.deepEqual(overflow, [], 'Overflow at ' + width + 'px ' + JSON.stringify(overflow));
        }
        await page.setViewportSize({ width: 1240, height: 1080 });
        await page.locator('#influence summary').click();
        let frames = 0;
        for (let i = 0; i < await cases.count(); i++) {
            await cases.nth(i).click();
            for (let mode = 0; mode < 3; mode++) {
                await page.locator('#display button').nth(mode).click();
                for (let h = 0; h < 3; h++) {
                    await page.locator('#hours button').nth(h).click();
                    const visible = await page.evaluate(async function checkFrame() {
                        const maps = [...document.images];
                        await Promise.all(maps.map(img => img.decode()));
                        const chosen = ['cases', 'display', 'hours'].map(id =>
                            [...document.getElementById(id).children].findIndex(b => b.getAttribute('aria-pressed') === 'true'));
                        return [chosen, maps.map(img => [img.naturalWidth, img.naturalHeight]),
                            document.getElementById('stamp').textContent];
                    });
                    assert.deepEqual(visible[0], [i, mode, h]);
                    assert.deepEqual(visible[1], [[128, 128], [128, 128], [128, 128]]);
                    assert.match(visible[2], /Valid \d{4}-/);
                    frames++;
                }
            }
        }
        await page.keyboard.press('ArrowRight');
        assert.equal(await page.locator('#hours button').first().getAttribute('aria-pressed'), 'true');
        const stamp = await page.locator('#stamp').textContent();
        await page.locator('#play').click();
        await page.waitForFunction(s => document.getElementById('stamp').textContent !== s, stamp, { timeout: 5000 });
        await page.locator('#play').click();
        assert.equal(await page.locator('#play').getAttribute('aria-pressed'), 'false');
        assert.deepEqual(errors, []);
        console.log(mainTitle, frames + ' views, 7 widths, keyboard and playback passed');
    } finally {
        await browser.close();
    }
}

inspect().catch(function reportError(error) {
    console.error(error);
    process.exitCode = 1;
});
