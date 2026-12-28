'use strict';

// Offline browser checks for the 31 frozen forecasts and the 30-date paired sample.
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const crypto = require('node:crypto');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');

function count(payload,proof) {
    const dates = proof.dates.length;
    assert.equal(dates,31);
    assert.deepEqual(payload.dates,proof.dates);
    assert.equal(payload.sites.length,655);
    const [a,b] = ['3','6'].map(w=>Buffer.from(payload[w].prob,'base64'));
    assert.equal(a.length,dates*20*655);
    assert.equal(b.length,dates*10*655);
    for(let i=0;i<b.length;i++){
        const x=a[i*2], y=a[i*2+1], s=b[i];
        assert.ok(x<=s && y<=s && s<=100 && s<=x+y);
    }
    for(const w of [3,6]){
        const g=Buffer.from(payload[w].obs,'base64');
        const q=Buffer.from(payload[w].qpf,'base64');
        const perDate=655*60/w;
        assert.equal(g.length,2*perDate*dates);
        assert.equal(q.length,g.length);
        let early=0, late=0, earlyWet=0, lateWet=0;
        for(let i=0;i<g.length;i+=2){
            const reading=g.readUInt16LE(i);
            assert.ok(q.readUInt16LE(i)<65535);
            if(i>=2*perDate*(dates-1))assert.equal(reading,65535);
            if(reading===65535)continue;
            if((i/2)%(60/w) < 12/w){early++; if(reading)earlyWet++;}
            else {late++; if(reading)lateWet++;}
        }
        assert.deepEqual({windows:early,wet:earlyWet},proof.complete[w]['1-12']);
        assert.deepEqual({windows:late,wet:lateWet},proof.complete[w]['13-60']);
    }
}

async function run() {
    const root=path.resolve(process.argv[2]);
    const out=process.argv[3] && path.resolve(process.argv[3]);
    if(out)fs.mkdirSync(out,{recursive:true});
    const file=path.join(root,'review.html');
    const html=fs.readFileSync(file,'utf8');
    const proof=JSON.parse(fs.readFileSync(path.join(root,'review.json')));
    assert.equal(crypto.createHash('sha256').update(html).digest('hex'),proof.output);
    const data=JSON.parse(html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);
    count(data,proof);
    const browser=await chromium.launch({headless:true,args:['--disable-dev-shm-usage']});
    const errors=[];
    try{
        const page=await browser.newPage({viewport:{width:1160,height:1040},offline:true,timezoneId:'Asia/Tokyo'});
        page.on('pageerror',e=>errors.push(e.message));
        page.on('request',req=>{if(/^https?:/.test(req.url()))errors.push(req.url());});
        const text=selector=>page.locator(selector).innerText();
        const select=(id,value)=>page.selectOption('#'+id,value);
        const view=async w=>page.locator('[data-view="'+w+'"]').click();
        const periods=async (stamp,site,display)=>{
            assert.equal(await page.locator('body').getAttribute('data-ready'),[stamp,site,display].join('-'));
            assert.equal(await page.locator('[aria-pressed="true"]').count(),1);
            const spans=await page.locator('tr.slot').evaluateAll(rows=>rows.map(r=>[+r.dataset.hour,+r.dataset.width]));
            let h=0;
            for(const [t,w] of spans){
                assert.equal(h,t);
                assert.equal(w,display==='auto'?(h<36?3:6):Number(display));
                h+=w;
            }
            assert.equal(h,60);
            assert.deepEqual(errors,[]);
        };
        const dayCheck=async(stamp,site,clockOffset)=>{
            const m=data.sites.length, rec=data.dates.indexOf(stamp)*m+data.sites.findIndex(s=>s.site===site);
            const values=Buffer.from(data['3'].prob,'base64');
            const groups=new Map();
            // Examples below do not include a clock change. Independent local offsets.
            for(let h=0;h<60;h+=3){
                const local=Number(stamp.slice(-2))+h+clockOffset+24;
                if(local%24<7 || local%24>16) continue;
                const key=Math.floor(local/24);
                if(!groups.has(key)) groups.set(key,[]);
                groups.get(key).push({h,p:values[rec*20+h/3]});
            }
            const expected=[];
            for(const list of groups.values()){
                if(list.length<2)continue;
                const min=Math.min(...list.map(s=>s.p));
                const count=list.filter(s=>s.p===min).length;
                for(const {h,p} of list)expected.push([h,p===min,(p===0?'<1%':p===100?'>99%':p+'%')+(p===min?(count>1?' · Tied low':' · Lowest'):'')]);
            }
            assert.ok(expected.length>=2);
            assert.deepEqual(await page.locator('.choices button').evaluateAll(b=>b.map(x=>[+x.dataset.start,x.classList.contains('low'),x.querySelector('b').textContent])),expected);
            return expected;
        };
        await page.goto(pathToFileURL(file).href);
        await periods('2026051406','BOS','auto');
        await dayCheck('2026051406','BOS',-4);
        await select('issue','2026122820');
        await periods('2026122820','BOS','auto');
        assert.match(await text('#info'),/3 PM EST/);
        assert.equal(await page.locator('#station option').count(),655);
        assert.equal(await page.locator('#issue option').count(),31);
        assert.equal(await page.locator('.gauge').filter({hasText:'—'}).count(),16);
        await page.fill('#find','KMCI');
        await periods('2026122820','MCI','auto');
        assert.match(await text('#info'),/2 PM CST/);
        await dayCheck('2026122820','MCI',-6);
        assert.equal(await text('tr[data-hour="0"] .num'),'15%');
        await view('6');
        assert.equal(await text('tr[data-hour="0"] .num'),'15%');
        await page.fill('#find','zyxzzzz');
        assert.ok(!await page.locator('#board').isVisible());
        assert.ok(!await page.locator('#daytime').isVisible());
        await page.fill('#find','');
        await select('station','AST');
        await select('issue','2026060418');
        assert.match(await text('#gaugeNote'),/no qualifying/);
        assert.equal(await page.locator('.gauge').filter({hasText:'—'}).count(),10);
        await select('station','PDX');
        assert.match(await text('#info'),/11 AM PDT/);
        await select('station','OMA');
        assert.match(await text('#info'),/1 PM CDT/);
        await select('station','BOS');
        await view('3');
        for (const date of proof.dates){
            await select('issue',date);
            await periods(date,'BOS','3');
        }
        await select('issue','2026060418');
        assert.match(await text('#info'),/2 PM EDT/);
        assert.equal(await text('tr[data-hour="57"] .num'),'4%');
        assert.equal(await text('tr[data-hour="57"] .gauge'),'0.05');
        await select('issue','2026051406');
        assert.match(await text('#info'),/2 AM EDT/);
        // Independent raw archive check for May 14 at Logan.
        assert.equal(await text('tr[data-hour="3"] .num'),'57%');
        assert.equal(await text('tr[data-hour="3"] .amount'),'0.062');
        assert.equal(await text('tr[data-hour="3"] .gauge'),'0.00');
        assert.equal(await text('tr[data-hour="12"] .gauge'),'0.08');
        assert.equal(await text('tr[data-hour="15"] .gauge'),'0.11');
        await view('6');
        assert.equal(await text('tr[data-hour="12"] .gauge'),'0.19');
        await view('auto');
        for(const width of [1160,781,760,566,520,390,365,320]){
            await page.setViewportSize({width,height:940});
            await periods('2026051406','BOS','auto');
            const clipped=await page.evaluate(()=>{
                const problems = Array.from(document.querySelectorAll('h1,h2,th,td,button,label,p,.num,.band')).filter(el=>el.scrollWidth>el.clientWidth+1).map(el=>el.outerHTML.slice(0,120));
                if(document.documentElement.scrollWidth>window.innerWidth)problems.push('document');
                return problems;
            });
            assert.deepEqual(clipped,[],'Overflow at '+width+': '+clipped.join(' '));
            if(out && [1160,390,320].includes(width))await page.screenshot({path:path.join(out,(width===1160?'desktop':'phone'+width)+'.png'),fullPage:true});
        }
        await view('6');
        const options=await dayCheck('2026051406','BOS',-4);
        const last=options.at(-1);
        await page.locator('.choices button').last().press('Enter');
        await periods('2026051406','BOS','3');
        assert.equal(await page.locator('tr.target').getAttribute('data-hour'),String(last[0]));
        assert.equal(await text('tr.target .num'),last[2].split(' · ')[0]);
        assert.ok(await page.locator('tr.target').evaluate(t=>t===document.activeElement));
        await page.locator('.choices button.low').first().click();
        assert.equal(await page.locator('tr.target').count(),1);
        assert.equal(await page.locator('tr.target').getAttribute('data-hour'),String(options.find(x=>x[1])[0]));
        await page.locator('summary').click();
        assert.equal(await page.locator('details[open]').count(),1);
        assert.ok(!await page.isVisible('#error'));
        assert.deepEqual(errors,[]);
        console.log('655 stations, all dates, coherent pairs, six-hour gauge sums, eight viewports, offline passed');
    }finally{await browser.close();}
}
run().catch(error=>{console.error(error);process.exitCode=1;});
