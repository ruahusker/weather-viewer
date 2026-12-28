'use strict';

// Verify an existing national comparison offline. Never request remote weather.
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');

async function inspect(file, target) {
    if (!file || !target) throw new Error('Pass the saved HTML and a screenshot prefix');
    const browser = await chromium.launch({ headless: true, args: ['--disable-dev-shm-usage'] });
    const errors = [];
    try {
        const page = await browser.newPage({ viewport: {width: 1210, height: 1100}, offline: true });
        page.on('pageerror', function fail(error) { errors.push(error.message); });
        page.on('request', function checkURL(request) {
            if (!/^(file|data):/.test(request.url())) errors.push(request.url());
        });
        await page.goto(pathToFileURL(path.resolve(file)).href);
        const map = page.locator('#map');
        const left = page.locator('#left');
        const right = page.locator('#right');
        async function ready() {
            await page.locator('#message').waitFor({state:'hidden', timeout:10000});
            assert.ok(Number(await map.getAttribute('data-ready'))>0);
        }
        await ready();
        const scored = await page.locator('#scores').isVisible();
        const initial = scored ? 'radar' : 'physics';
        assert.equal(await left.inputValue(), initial);
        assert.equal(await right.inputValue(), 'agent');
        assert.equal(await page.locator('#product option').count(),11);
        assert.equal(await page.locator('[data-hour="4"]').getAttribute('aria-pressed'),'true');
        assert.match(await page.locator('#hour').textContent(), /22 UTC/);
        if (scored) assert.equal(await page.locator('#rows tr').count(),3);
        for (const width of [1210, 920, 788, 700, 540, 450, 385, 320]) {
            await page.setViewportSize({width,height:1100});
            const errors = await page.evaluate(function overflow() {
                return [document.documentElement,...document.querySelectorAll('main,table,button,th,td,.toolbar,.legend,.compare,.steps')]
                    .filter(el => el.clientWidth>0 && el.scrollWidth>el.clientWidth+2)
                    .map(el => [el.id || el.className || el.tagName, el.clientWidth, el.scrollWidth]);
            });
            assert.deepEqual(errors,[], 'Overflow at ' + width + 'px ' + JSON.stringify(errors));
            if (width===1210 || width===385) await page.screenshot({path: target+'-'+width+'.png', fullPage:true});
        }
        await page.setViewportSize({width:1040,height:1100});
        await page.locator('#region').selectOption('Northeast');
        await ready();
        await page.locator('#wipe').press('Home');
        const first = await map.evaluate(node => node.toDataURL());
        await page.locator('#wipe').press('End');
        const last = await map.evaluate(node => node.toDataURL());
        assert.ok(first!==last, 'Swipe must reveal different data on the Northeast radar map');
        await page.locator('#flip').click();
        await ready();
        assert.equal(await left.inputValue(),'agent');
        assert.equal(await right.inputValue(), initial);
        assert.ok(await map.evaluate(node => node.toDataURL())===first, 'Swap should reproduce the selected field');
        await right.selectOption('agent');
        await ready();
        assert.equal(await left.inputValue(),initial);
        for (let h=1;h<=4;h++) {
            await page.locator('[data-hour="'+h+'"]').click();
            await ready();
            assert.match(await map.getAttribute('aria-label'), new RegExp(String(h+18)+' UTC'));
            assert.equal(await page.locator('#region').inputValue(),'Northeast');
        }
        for (const key of await page.locator('#product option').evaluateAll(options => options.map(v => v.value))) {
            await page.locator('#product').selectOption(key);
            await ready();
            assert.equal(await page.locator('#scores').isVisible(),scored && ['reflectivity','refl_1km'].includes(key));
            assert.equal(await page.locator('#title').textContent(),await page.locator('#product option:checked').textContent());
            assert.notEqual(await left.inputValue(),await right.inputValue());
            assert.equal(await page.locator('#region').inputValue(),'Northeast');
        }
        await page.locator('#play').click();
        await page.locator('[data-hour="1"][aria-pressed="true"]').waitFor();
        await page.locator('[data-hour="2"][aria-pressed="true"]').waitFor();
        await page.locator('#play').click();
        assert.equal(await page.locator('#play').textContent(),'Play');
        await ready();
        assert.deepEqual(errors,[]);
        console.log('Verified offline swipe, playback, product and region selection, 320–1210px, scores=' + scored);
    } finally {
        await browser.close();
    }
}
inspect(process.argv[2], process.argv[3]).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
