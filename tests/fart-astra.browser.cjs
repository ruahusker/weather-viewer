'use strict';

// The delivered comparison must carry its own measured fields.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const { pathToFileURL } = require('node:url');
const { chromium } = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');

async function inspect() {
    const target = path.resolve(process.argv[2]);
    const output = process.argv[3] && path.resolve(process.argv[3]);
    if (output) fs.mkdirSync(output, {recursive:true});
    const browser = await chromium.launch({ headless: true, args: ['--disable-dev-shm-usage'] });
    const errors = [];
    try {
        const page = await browser.newPage({ viewport: { width: 1240, height: 925 }, offline: true });
        page.on('pageerror', error => errors.push(error.message));
        page.on('request', req => {if (/^https?:/.test(req.url())) errors.push(req.url());});
        await page.goto(pathToFileURL(target).href);
        await page.waitForFunction(() => !!document.body.dataset.ready,null,{timeout:4000});
        assert.equal(await page.locator('canvas').count(),4);
        assert.equal(await page.locator('#issue option').count(),30);
        assert.equal(await page.locator('#hours button').count(),3);
        assert.match(await page.locator('#overall').innerText(),/9,783 scenes/);
        let views=0;
        const loaded=async () => {
            await page.waitForFunction(() => !!document.body.dataset.ready,null,{timeout:4000});
            assert.deepEqual(errors,[]);
        };
        // Every 20 dBZ coverage count must match the original numerical extraction.
        for(let i=0; i<30; i++) {
            await page.locator('#issue').selectOption({index:i});
            await loaded();
            const choices=await page.locator('#pick option').evaluateAll(opts => opts.map(o=>!o.disabled));
            assert.equal(choices[0],true);
            for(let k=0; k<3; k++) {
                if(!choices[k])continue;
                await page.locator('#pick').selectOption({index:k});
                await loaded();
                const results=await page.evaluate(()=>{
                    const out=[];
                    for(const b of document.querySelectorAll('#hours button')) {
                        b.click();
                        out.push([b.textContent,document.querySelector('#clock').textContent]);
                    }
                    return out;
                });
                for (const [label,clock] of results) assert.ok(clock.includes(label));
                views++;
            }
        }
        await page.locator('#issue').selectOption({index:15});
        await page.locator('#pick').selectOption({index:0});
        await loaded();
        await page.locator('#hours button').nth(1).click();
        for(const width of [1240,736,390,320]) {
            await page.setViewportSize({width,height:972});
            for(const mode of [0,1,2]) {
                await page.locator('#style').selectOption({index:mode});
                const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
                assert.ok(overflow<=0,String(overflow));
                assert.match(await page.locator('.values').first().innerText(),mode===2?/35 dBZ/:/20 dBZ/);
                if(output&&((mode===0&&width===1240)||(mode===1&&width===390))) {
                    await page.screenshot({path:path.join(output,'inspect-'+width+'.png'),fullPage:true});
                }
            }
        }
        await page.locator('summary').click();
        assert.ok(await page.locator('details p').first().isVisible());
        assert.deepEqual(errors,[]);
        console.log(JSON.stringify({issues:30,examples:views,hours:views*3,panels:views*3*4,errors}));
    } finally {
        await browser.close();
    }
}
inspect().catch(err=>{console.error(err);process.exitCode=1;});
