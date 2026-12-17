'use strict';

/** Opt-in browser tests. Run with Playwright installed and WX_URL set to a live viewer. */
const assert = require('node:assert/strict');
const { chromium, devices } = require('playwright');
const url = process.env.WX_URL;
assert(url, 'Set WX_URL to the running viewer');

async function checkViewer(browser, mobile) {
  const page = await browser.newPage(mobile ? {
    ...devices['iPhone 13'], viewport:{width:375,height:667}
  } : {viewport:{width:1024,height:768}});
  const errors = [];
  const responses = [];
  page.on('response', response => {
    if (response.ok() && /forecast\.json|\/api\/meteogram\/hrrr\?/.test(response.url())) responses.push(response);
  });
  async function checkHours(city,lat,lon) {
    await page.waitForSelector(`#fcHourly[data-city="${city}"][aria-busy="false"] .wx-hours`,{timeout:18000});
    const cards = await page.locator('.wx-hours > div').evaluateAll(els=>els.map(e=>({
      time:Number(e.dataset.valid),run:e.dataset.run,temp:e.querySelector('b')?.textContent,
      rain:e.lastElementChild.textContent,
    })));
    const published = (await responses.find(r=>r.url().includes('forecast.json')).json()).hours[city];
    const point = await responses.find(r=>r.url().includes(`/api/meteogram/hrrr?lat=${lat}&lon=${lon}&run_id=`)).json();
    const byTime = new Map(published.rows.map(row=>[Date.parse(row.valid),row]));
    const temperatures = new Map(point.series.temp_2m);
    const rain = new Map(point.series.precip);
    assert.equal(point.precip_hourly,true);
    assert.equal(cards.length,24);
    for (const [i,card] of cards.entries()) {
      assert.equal(card.time,cards[0].time+i*3600000);
      const source = byTime.get(card.time);
      const hour = (card.time-Date.parse(point.init_time))/3600000;
      const t = source ? source.t : Math.round(temperatures.get(hour)*10)/10;
      const p = source ? source.p : rain.get(hour);
      assert.equal(card.run,source ? published.run : point.run_id);
      assert.equal(card.temp,Math.round(t)+'°');
      assert.equal(card.rain,!Number.isFinite(p)?'—':p<=0?'0″':p<.01?'<.01″':p.toFixed(2)+'″');
    }
    console.log(city,cards.length,'consecutive hours verified',published.run,point.run_id);
  }
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(12000);
  const tab = name => page.click(mobile ? '[data-tab="'+name+'"]' : '[data-source="'+name+'"]');
  const shot = async name => {
    if (process.env.WX_SCREENSHOTS) await page.screenshot({
      path:process.env.WX_SCREENSHOTS+'/'+(mobile?'phone':'desktop')+'-'+name+'.png',scale:'css'
    });
  };
  try {
    await page.goto(url, {waitUntil:'domcontentloaded'});
    await checkHours('LNK',40.8136,-96.7026);
    await page.click('button[data-city="OMA"]');
    await checkHours('OMA',41.2565,-95.9345);
    await page.locator('[data-date]').nth(1).click();
    await shot('forecast');
    await page.getByRole('button',{name:'Later hours'}).click();
    await page.waitForFunction(()=>document.querySelector('.wx-hours').scrollLeft>0);
    await shot('hours');
    assert(await page.locator('#wxTools').isHidden());
    await tab('models');
    await page.waitForFunction(()=>document.querySelector('#legendLabel')?.textContent.includes('°F'));
    // Check the actual temperature image around the perimeter, including
    // curved grid boundaries that aren't apparent in bounds.json.
    const checkCoverage = async selector => {
      const edges = await page.locator(selector).evaluateAll(async maps => Promise.all(maps.map(async map => {
        const img = map.querySelector('img.leaflet-image-layer');
        await img.decode();
        const frame = img.getBoundingClientRect();
        const box = map.getBoundingClientRect();
        const canvas = document.createElement('canvas');
        canvas.width = map.clientWidth;
        canvas.height = map.clientHeight;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img,frame.x-box.x,frame.y-box.y,frame.width,frame.height);
        const {width,height} = canvas;
        const pixels = ctx.getImageData(0,0,width,height).data;
        const opaque = (x,y) => pixels[4*(x+y*width)+3] > 0;
        for (let x=0;x<width;x++) if (!opaque(x,0) || !opaque(x,height-1)) return false;
        for (let y=0;y<height;y++) if (!opaque(0,y) || !opaque(width-1,y)) return false;
        return true;
      })));
      assert(edges.length && edges.every(Boolean),selector+' has forecast data on all edges');
    };
    await page.waitForSelector('#map img.leaflet-image-layer');
    await page.waitForFunction(()=>leafletMap.getZoom()<4.9);
    await checkCoverage('#map');
    await page.click('#wxTools');
    await page.getByRole('button',{name:'Simple',exact:true}).click();
    assert(await page.locator('html.wx-simple').count());
    await page.getByRole('button',{name:'Advanced',exact:true}).click();
    assert.equal(await page.getByRole('button',{name:/compare models/i}).count(),0);
    await page.click('.wx-dialog .wx-close');
    if (mobile) await page.click('#selectorPill');
    await page.evaluate(()=>{
      window.panelMaps = [];
      L.Map.addInitHook(function trackPanel() {
        if (this.getContainer().classList.contains('wx-panel-map')) window.panelMaps.push(this);
      });
    });
    const field = page.getByLabel('Comparison parameter');
    const timeline = page.getByLabel('Comparison valid time');
    const loaded = () => page.waitForSelector('.wx-grid[aria-busy="false"]');
    const add = async model => {
      const slot = page.locator('.wx-slots select').first();
      if (mobile) await slot.selectOption(model);
      else await page.locator('.v4-chip[data-model="'+model+'"]').dragTo(slot);
      await loaded();
    };
    const done = async () => {
      if (!mobile) return;
      await page.click('.wx-picker-head button:last-child');
      await page.waitForSelector('#bottomSheet.hidden',{state:'attached'});
    };
    const edit = async () => {
      if (mobile) await page.getByRole('button',{name:'Edit models'}).click();
    };
    const verify = async (n,param) => {
      await loaded();
      const valid = Date.parse(await page.locator('.wx-when time').getAttribute('datetime'));
      const urls = await page.locator('.wx-grid img.leaflet-image-layer').evaluateAll(images=>images.map(i=>i.src));
      assert.equal(urls.length,n);
      for (const url of urls) {
        const [,year,month,day,hour,key,f] = url.match(/(\d{4})(\d\d)(\d\d)(\d\d)\/(\w+)\/f(\d+)\.(?:png|webp|wind\.svg|lossless\.svg)/);
        assert.equal(key,param);
        assert.equal(Date.UTC(+year,month-1,+day,+hour + +f),valid);
        if (key==='kuchera_12hr') assert(+f>=12);
      }
    };
    const checkUS = async () => assert(await page.evaluate(()=>{
      const coverage = L.latLngBounds([25,-123.5],[49.8,-71.2]);
      return window.panelMaps.every(map=>{
        const box = map.getBounds();
        return coverage.contains(box) && box.getEast()-box.getWest()>42 &&
          map.getZoom()===window.panelMaps[0].getZoom();
      });
    }), 'The comparison opens at U.S. scale within common coverage');
    const sidebarWidth = () => page.locator('#modelSidebar').evaluate(el=>el.offsetWidth);
    const fullWidth = mobile ? null : await sidebarWidth();
    await add('hrrr');
    if (!mobile) assert.equal(await sidebarWidth(),fullWidth);
    const onePaneWidth = (await page.locator('.wx-workspace').boundingBox()).width;
    await checkUS();
    assert.equal(await page.locator('.wx-slots select').first().locator('[value=hrrr]').count(),0);
    await add('rrfs');
    if (!mobile) {
      const reclaimed = fullWidth - await sidebarWidth();
      assert(reclaimed>0);
      assert.equal((await page.locator('.wx-workspace').boundingBox()).width,onePaneWidth+reclaimed);
    }
    await field.selectOption('kuchera_12hr');
    await verify(2,'kuchera_12hr');
    await done();
    await checkUS();
    await shot('compare');
    await edit();
    await add('gfs');
    await verify(3,'kuchera_12hr');
    await done();
    const boxes = await page.locator('.wx-grid .wx-panel').evaluateAll(panels=>panels.map(panel=>{
      const {width,height,x,y}=panel.getBoundingClientRect();
      return {width,height,x,y};
    }));
    assert.equal(boxes.length,4);
    assert(boxes.every(box=>Math.abs(box.width-boxes[0].width)<=1 && Math.abs(box.height-boxes[0].height)<=1));
    assert(boxes[3].x===boxes[1].x && boxes[3].y===boxes[2].y);
    await checkUS();
    await shot('three');
    const fourth = page.getByLabel('Add fourth model');
    if (mobile) await fourth.selectOption('ecmwf');
    else await page.locator('.v4-chip[data-model=ecmwf]').dragTo(fourth);
    await loaded();
    assert.equal(await fourth.count(),0);
    assert.equal(await page.locator('.wx-slots select').count(),0);
    assert.equal(await field.locator('[value=reflectivity]').count(),0);
    await verify(4,'kuchera_12hr');
    const total = 1 + Number(await timeline.getAttribute('max'));
    await page.waitForFunction(n=>document.querySelector('.wx-downloads').textContent.includes('✓ '+n+'/'+n),total);
    const overlays = await page.locator('.wx-grid img.leaflet-image-layer').evaluateAll(images=>images.map(img=>{
      img.parentElement.dataset.originalSurface = 'true';
      return img.parentElement.className;
    }));
    assert.equal(overlays.length,4);
    const checkMidwest = async () => assert(await page.evaluate(mobile=>{
      const region = L.latLngBounds([35.9,-104.2],[43.6,-88.9]);
      const padding = mobile ? [10,32] : [18,48];
      const baseline = Math.min(...window.panelMaps.map(map=>map.getBoundsZoom(region,false,padding)));
      return window.panelMaps.every(map=>map.getCenter().equals(region.getCenter(),.01) &&
        map.getZoom()===baseline+1);
    },mobile));
    await checkUS();
    await shot('snow');
    await page.getByLabel('Next valid time').click();
    await verify(4,'kuchera_12hr');
    await page.getByLabel('Previous valid time').click();
    await verify(4,'kuchera_12hr');
    await timeline.evaluate(el=>{
      for (const i of [el.max,0,el.max,1]) {
        el.value=i;
        el.dispatchEvent(new Event('input'));
      }
    });
    await verify(4,'kuchera_12hr');
    assert.equal(await page.locator('.wx-grid [data-original-surface=true] img').count(),4);
    assert.equal(await page.locator('.wx-position').textContent(),'2 / '+total);
    await page.getByLabel('Play comparison').click();
    await page.waitForFunction(()=>document.querySelector('.wx-steps input').value!=='1');
    await page.getByLabel('Pause comparison').click();
    await verify(4,'kuchera_12hr');
    await page.getByLabel('Zoom in all maps').click();
    await page.evaluate(()=>window.panelMaps[2].panBy([24,12],{animate:false}));
    assert(await page.evaluate(()=>{
      const maps=window.panelMaps;
      return maps.length===4 && maps.every(map=>map.getZoom()===maps[2].getZoom() &&
        map.getCenter().equals(maps[2].getCenter(),.001));
    }));
    await page.getByRole('button',{name:'Fit U.S.'}).click();
    const usZoom = await page.evaluate(()=>window.panelMaps[0].getZoom());
    await page.getByRole('button',{name:'Midwest',exact:true}).click();
    await checkMidwest();
    assert(await page.evaluate(()=>window.panelMaps[0].getZoom()) > usZoom);
    await field.selectOption('mslp');
    await loaded();
    await field.selectOption('wind_speed');
    await verify(4,'wind_speed');
    await field.selectOption('temp_2m');
    await verify(4,'temp_2m');
    await page.getByRole('button',{name:'Fit U.S.'}).click();
    await checkUS();
    await checkCoverage('.wx-panel-map');
    await edit();
    await page.getByLabel('Remove ECMWF').click();
    await verify(3,'temp_2m');
    await page.getByLabel('Remove GFS').click();
    await verify(2,'temp_2m');
    assert.equal(await field.locator('[value=reflectivity]').count(),1);
    await page.getByLabel('Remove RRFS').click();
    await verify(1,'temp_2m');
    if (!mobile) assert.equal(await sidebarWidth(),fullWidth);
    await page.getByLabel('Remove HRRR').click();
    await done();
    assert.equal(await page.locator('.wx-panel').count(),0);
    assert(await page.locator('#map').isVisible());
    if (mobile) await page.click('#selectorPill');
    await page.locator('.wx-slots select').first().selectOption('gfs');
    await page.locator('.wx-slots select').first().selectOption('hrrr');
    if (!mobile) assert(await sidebarWidth()<fullWidth);
    await page.click('.wx-picker-head .wx-clear');
    await done();
    assert.equal(await page.locator('.wx-panel').count(),0);
    if (!mobile) {
      assert.equal(await sidebarWidth(),fullWidth);
      assert(await page.locator('#map').isVisible());
      assert.equal((await page.locator('#map').boundingBox()).width,onePaneWidth);
      await tab('home');
      await page.waitForSelector('#homeLayerPanel.collapsed');
      await page.click('#homeLayerPanelToggle');
      await page.waitForSelector('#homeSidePanel.collapsed');
    }
    await tab('satellite');
    await page.waitForFunction(()=>document.querySelector('#legendLabel')?.textContent.includes('°C'));
    if (mobile) {
      await page.click('#selectorPill');
      await page.click('[data-sat="natural_color"]');
      await page.waitForSelector('#legendBar.hidden',{state:'attached'});
    }
    await tab('surface');
    await page.waitForSelector('.wx-station-key');
    await tab('radar');
    await page.waitForFunction(()=>document.querySelector('#legendLabel')?.textContent.includes('dBZ'));
    await page.click('#wxTools');
    await page.fill('.wx-dialog input','My site');
    await page.getByText('Save place',{exact:true}).click();
    assert.match(await page.getByRole('link',{name:'My site'}).getAttribute('href'),/site=/);
    await page.click('[aria-label="Remove My site"]');
    await page.click('.wx-dialog .wx-close');
    await tab('models');
    await page.waitForFunction(()=>document.querySelector('#legendLabel')?.textContent.includes('°F'));
    if(mobile) {
      await page.locator('#scrubSlider').fill('5');
      await page.waitForSelector('#scrubLabel small');
      await page.click('.v4-dock .wx-action');
    } else {
      await page.click('#wxFocus');
    }
    await page.click('#wxTools');
    await page.getByRole('button',{name:'Lincoln',exact:true}).click();
    await page.waitForFunction(()=>leafletMap.getZoom()===8);
    await page.waitForTimeout(450);
    await shot('models');
    await page.click('#wxTools');
    await page.fill('.wx-dialog input','My forecast');
    await page.getByText('Save map view',{exact:true}).click();
    const link = page.getByRole('link',{name:'My forecast'});
    assert.doesNotMatch(await link.getAttribute('href'),/run=|frame=/);
    await link.click();
    await page.waitForFunction(()=>document.querySelector('#legendLabel')?.textContent.includes('°F'));
    await page.waitForTimeout(1100);
    const {lat,lng,zoom} = await page.evaluate(()=>({...leafletMap.getCenter(),zoom:leafletMap.getZoom()}));
    assert(Math.abs(lat-40.85)<.05 && Math.abs(lng+96.76)<.05 && zoom===8,JSON.stringify({lat,lng,zoom}));
    await page.click('#wxTools');
    await page.click('[aria-label="Remove My forecast"]');
    assert.equal(await link.count(),0);
    assert.deepEqual(errors,[]);
    console.log(mobile?'Phone passed':'Desktop passed');
  } catch (error) {
    await shot('failure');
    console.error(mobile?'Phone':'Desktop',errors,error.message.slice(0,550),error.stack.split('\n').filter(s=>s.includes('smoke.cjs')));
    process.exitCode=1;
  } finally { await page.close(); }
}

(async function checkLayouts() {
  const browser = await chromium.launch();
  try { await Promise.all([true,false].map(mobile=>checkViewer(browser,mobile))); }
  finally { await browser.close(); }
})();
