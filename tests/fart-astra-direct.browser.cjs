'use strict';

// Exercise the delivered offline report, including every image/metric pair.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const crypto = require('node:crypto');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');

async function run() {
    const root = path.resolve(process.argv[2]);
    const dir = process.argv[3] && path.resolve(process.argv[3]);
    const file = path.join(root,'review.html');
    const proof = JSON.parse(fs.readFileSync(path.join(root,'review.json')));
    assert.equal(crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'),proof.output);
    if (dir) fs.mkdirSync(dir,{recursive:true});
    const browser = await chromium.launch({headless:true,args:['--disable-dev-shm-usage']});
    const errors = [];
    let checks = 0;
    try {
        const page = await browser.newPage({viewport:{width:1230,height:1060},offline:true});
        page.on('pageerror',err=>errors.push(err.message));
        page.on('request',req=>{if(/^https?:/.test(req.url()))errors.push(req.url());});
        const ready = async h => {
            await page.waitForFunction(t=>document.body.dataset.ready===String(t) || !document.getElementById('error').hidden,h,{timeout:12000});
            assert.equal(await page.locator('#error').innerText(),'');
            assert.deepEqual(errors,[]);
        };
        await page.goto(pathToFileURL(file).href);
        await ready(1);
        assert.equal(await page.locator('canvas.map').count(),4);
        const stamp=proof.issue;
        const clockText=async hour=>{
            const now=new Date(Date.UTC(+stamp.slice(0,4),+stamp.slice(4,6)-1,+stamp.slice(6,8),+stamp.slice(8)+hour));
            const lab=await page.locator('#clock').innerText();
            assert.ok(lab.startsWith('F'+String(hour).padStart(2,'0')));
            assert.ok(lab.endsWith(now.toISOString().slice(11,16)+' UTC'),lab);
            assert.ok(lab.includes('Dec '+now.getUTCDate()),lab);
        };
        const subtitle=await page.locator('#issue').innerText();
        assert.ok(subtitle.includes('2026'));
        assert.ok(subtitle.includes(stamp.endsWith('20')?'Prospective':'Retrospective'));
        assert.ok(subtitle.includes(stamp.slice(8)+':00 UTC'));
        if(dir) await page.screenshot({path:path.join(dir,'national.png'),fullPage:true});
        await page.selectOption('#region','ne');
        const through=proof.hours;
        for (const d of [5,20,35]) {
            await page.selectOption('#threshold',String(d));
            for(let i=0;i<through;i++){
                const h=i+1;
                await page.evaluate(function selectLead(t){
                    const input=document.getElementById('lead');
                    input.value=t;
                    input.dispatchEvent(new Event('input',{bubbles:true}));
                },h);
                await ready(h);
                await clockText(h);
                const scores=proof.scores[i][String(d)];
                const actual=await page.locator('canvas.map').evaluateAll(list=>list.map(c=>[Number(c.dataset.events),Number(c.dataset.confirmed)]));
                assert.deepEqual(actual[2],[scores[0].observed,scores[0].observed]);
                assert.equal(await page.locator('#region').inputValue(),'ne');
                for (const [j,k] of [0,1,3].entries()){
                    const v=scores[j];
                    assert.deepEqual(actual[k],[v.forecast,v.hits]);
                    assert.equal(await page.locator('#trace'+j).innerText(),v.fss33==null?'—':v.fss33.toFixed(3));
                }
                checks+=4;
            }
        }
        await page.selectOption('#threshold','20');
        await page.click('#hits');
        await ready(through);
        assert.equal(await page.locator('#hits').getAttribute('aria-pressed'),'true');
        if(dir) await page.screenshot({path:path.join(dir,'matches.png'),fullPage:true});
        await page.click('#next');
        await ready(1);
        await page.click('#prev');
        await ready(through);
        await page.locator('#map2').click({position:{x:180,y:132}});
        assert.equal(await page.locator('#region').inputValue(),'point');
        await page.click('#next');
        await ready(1);
        assert.equal(await page.locator('#region').inputValue(),'point');
        await page.click('#prev');
        await ready(through);
        await page.click('#less');
        await page.click('#more');
        await page.click('#play');
        await ready(1);
        await page.click('#play');
        assert.equal(await page.locator('#play').innerText(),'Play');
        await page.click('#echo');
        await page.selectOption('#region','all');
        await page.locator('#lead').focus();
        await page.keyboard.press('ArrowRight');
        await ready(Math.min(2,through));
        for (const width of [320,390,650,682,736,1024,1420]) {
            await page.setViewportSize({width,height:850});
            await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
            const oversize=await page.evaluate(()=>{
                const nodes=[document.documentElement,...document.querySelectorAll('nav,header,.cap,article,main,.trace,.scrub,.readout')];
                return nodes.filter(x=>x.scrollWidth>x.clientWidth+1).map(x=>[x.tagName,x.className,x.scrollWidth,x.clientWidth]);
            });
            assert.deepEqual(oversize,[],String(width)+' '+JSON.stringify(oversize));
            if(dir && width===390) await page.screenshot({path:path.join(dir,'phone.png'),fullPage:true});
        }
        assert.deepEqual(errors,[]);
        console.log(JSON.stringify({issue:proof.issue,hours:through,checks,networks:0,widths:7,errors,sha256:proof.output}));
    } finally {
        await browser.close();
    }
}
run().catch(err=>{console.error(err);process.exitCode=1;});
