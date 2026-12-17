'use strict';
// Run against an isolated API: WX_TEST_URL=http://127.0.0.1:8011 node tests/viewer.browser.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium, devices } = require(process.env.WX_PLAYWRIGHT_PATH || 'playwright');
const base = process.env.WX_TEST_URL || 'http://127.0.0.1:8011';
const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jfN0AAAAASUVORK5CYII=', 'base64');
const run = '2026093000';
const oldRun = '2026092900';
const bounds = {south:25,north:50,west:-120,east:-70,center_lat:38,center_lon:-97};
let passed = 0;
function check(condition, message) { assert.ok(condition, message); passed++; console.log(`PASS ${message}`); }
(async () => {
 const browser=await chromium.launch({headless:true,executablePath:process.env.WX_CHROMIUM || undefined,args:['--no-sandbox','--disable-dev-shm-usage']});
 try {
 for(const mobile of [false,true]) {
  const context=await browser.newContext({userAgent:mobile?devices['iPhone 13'].userAgent:undefined,viewport:mobile?{width:390,height:844}:{width:1440,height:1000},isMobile:mobile,hasTouch:mobile,serviceWorkers:'block'});
  const page=await context.newPage();page.setDefaultTimeout(15000);const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route('https://*.basemaps.cartocdn.com/**',route=>route.fulfill({contentType:'image/png',body:image}));
  let failedCopies=0, releaseMiddle;
  const middle = new Promise(resolve=>{releaseMiddle=resolve;});
  const downloads=[];

  await page.route('**/rendered/**',async route=>{
    if(route.request().url().includes('/temp_850mb/')) downloads.push(route.request().url());
    if(route.request().url().includes('/temp_850mb/f01.png?')) await middle;
    if (route.request().url().includes('/temp_850mb/f01.webp?')) {
      failedCopies++;
      return route.fulfill({status:404});
    }
    return route.fulfill({contentType:'image/png',body:image});
  });
  await page.route('**/api/**',async route=>{
    const url=new URL(route.request().url());const path=url.pathname;
    let data;let delay=0;
    if(path==='/api/runs') {const model=url.searchParams.get('model');delay=model==='gfs'?400:20;data=model==='rtma'?[]:[{model,run_id:run,is_complete:model!=='gdps',completed_fxx:[0,1,2],forecast_hours:[0,1,2],palette_version:1},{model,run_id:model==='gdps'?'2026052100':oldRun,is_complete:true,completed_fxx:[0,1,2],forecast_hours:[0,1,2]}];}
    else if(path.startsWith('/api/runs/')) {const parts=path.split('/');data={model:parts[3],run_id:parts[4],forecast_hours:[0,1,2],completed_fxx:[0,1,2],parameters:['temp_2m','reflectivity']};delay=parts[4]===oldRun?350:15;}
    else if(path.endsWith('/vectors')) data=path.includes('/gfs/') && url.searchParams.has('lossless')?{'temp_850mb.loop':[0,1],_lossless:{temp_850mb:{f01:'webp'}}}:{};
    else if(path.startsWith('/api/available/')) {data={temp_2m:[0,1,2],reflectivity:[0,1,2],temp_850mb:[0,1,2]};delay=path.endsWith(oldRun)?350:15;}
    else if(path.startsWith('/api/bounds/')) data=bounds;
    else if(path.startsWith('/api/value/hrrr/') && path.endsWith('/temp_2m'))
      data={value:32,unit:'°F',source:'grib',label:'2m Temperature (°F)'};
    else if(path.startsWith('/api/satellite/frames/')) {delay=300;data=[46,51,56].map(min=>({timestamp:`2026-273T17:${min}:00Z`,png_path:`satellite/test${min}.png`,bounds}));}
    else if(path.startsWith('/api/satellite/latest/')) {delay=300;data={timestamp:'2026-273T17:56:00Z',png_path:'satellite/test.png',bounds};}
    else if(path==='/api/radar/sites') data={sites:{
      KOAX:{name:'Omaha',lat:41.32,lon:-96.37}, KUEX:{name:'Hastings',lat:40.32,lon:-98.44}
    }};
    else if(path.startsWith('/api/radar/tilts/')) data={tilts:[.5,1.5]};
    else if(path.startsWith('/api/radar/frames/')) {const tilt=Number(url.searchParams.get('tilt')||.5);data=[{timestamp:'20260930_120000',png_path:`radar/tilt${tilt}.png`,tilt,bounds,palette_version:2},{timestamp:'20260930_120500',png_path:`radar/tilt${tilt}-2.png`,tilt,bounds,palette_version:2}];}
    else if(path.startsWith('/api/radar/render/')) data={timestamp:'20260930_120500',png_path:'radar/upper.png',tilt:1.3,bounds,palette_version:2};
    if(data===undefined) return route.continue();
    if(delay)await new Promise(resolve=>setTimeout(resolve,delay));
    await route.fulfill({json:data});
  });
  const models=`${base}/${mobile?'mobile.html':''}?view=models`;
  const layout = mobile ? 'mobile' : 'desktop';
  await page.goto(models.replace('view=models','view=satellite'));
  await page.waitForFunction(m=>{
    const el=(m?S.overlayLayer:state.satOverlayLayer)?.getElement();
    return el?.complete && el.naturalWidth && (m?S.satFrames:state.satFrames).length===3;
  },mobile);
  check(await page.evaluate(m=>(m?scrubSlider:scrubber).value==='0' &&
    (m?S.satIdx:state.satFrameIdx)===0 &&
    (m?S.overlayLayer:state.satOverlayLayer).getElement().src.includes('test46.png'),mobile),
    `${layout} satellite opens at the oldest frame`);
  await page.evaluate(()=>leafletMap.setView([41.3,-95.89],8,{animate:false}));
  const satelliteUrl = await page.evaluate(m=>(m ? buildMobileShareUrl() : buildShareableDesktopUrl()).href,mobile);
  await page.goto(satelliteUrl);
  await page.waitForFunction(m=>(m?S.satFrames:state.satFrames).length===3,mobile);
  check(await page.evaluate(()=>leafletMap.getZoom()===8 && Math.abs(leafletMap.getCenter().lat-41.3)<.01),
    layout+' satellite link restores viewport after loading frames');
  if (!mobile) {
    await page.setViewportSize({width:768,height:1024});
    await page.click('#mobileMenuBtn');
    await page.click('#satScopeRegional');
    check(await page.locator('#satScopeRegional').getAttribute('aria-pressed')==='true',
      'tablet satellite drawer exposes the regional toggle');
    await page.keyboard.press('Escape');
    check(await page.locator('#mobileMenuBtn').getAttribute('aria-expanded')==='false',
      'tablet parameters close on Escape');
    await page.setViewportSize({width:1440,height:1000});
  }
  const initialLegend = page.waitForRequest(r=>r.url().includes('/api/legend/temp_2m?palette_version=1'));
  await page.goto(`${models}&model=hrrr&param=temp_2m&fxx=2`);
  await initialLegend;
  check(true, `${mobile?'mobile':'desktop'} shared link requests the selected run palette`);
  await page.waitForFunction(mobile?()=>S.runId==='2026093000'&&S.fxxList.length===3:()=>state.runId==='2026093000'&&state.availableFxx.length===3);
  check(true,`${mobile?'mobile':'desktop'} model load`);
  check(await page.evaluate(m=>(m?S.fxx:state.currentFxx)===2, mobile),`${layout} honors explicit shared forecast hour`);
  if (mobile) {
    await page.setViewportSize({width:844,height:390});
    await page.waitForSelector('.v4-dock.wx-folded');
    check(await page.evaluate(()=>document.querySelector('.v4-dock').getBoundingClientRect().top -
      document.querySelector('#tabBar').getBoundingClientRect().bottom >= 150),
      'landscape phone leaves room for panning');
    await page.setViewportSize({width:390,height:844});
    await page.waitForSelector('#selectorPill');
  } else {
    await page.evaluate(()=>document.fonts.ready);
    for (const width of [1440, 1024]) {
      await page.setViewportSize({width,height:1000});
      const copy = page.locator('#copyBtn');
      const before = await copy.boundingBox();
      await page.mouse.move(width/2,400);
      await page.waitForSelector('#hoverValue .value');
      const during = await copy.boundingBox();
      const x = before.x + before.width/2, y = before.y + before.height/2;
      await page.mouse.move(x,y);
      await page.waitForFunction(()=>!document.getElementById('hoverValue').textContent);
      const after = await copy.boundingBox();
      check(before.x===during.x && before.x===after.x &&
        await page.evaluate(([x,y])=>!!document.elementFromPoint(x,y)?.closest('#copyBtn'),[x,y]),
        `Copy stays under the pointer when the readout clears at ${width}px`);
    }
    await page.setViewportSize({width:768,height:1024});
    await page.click('[aria-label="Toggle legend"]');
    await page.click('[aria-label="Toggle legend"]');
    check(await page.evaluate(()=>document.querySelector('#mapLegend').getBoundingClientRect().bottom <
      document.querySelector('#scrubberBar').getBoundingClientRect().top), 'tablet legend clears playback controls');
    await page.setViewportSize({width:1440,height:1000});
  }
  const locationParams = await page.evaluate(m=>{
    leafletMap.setView([41.3,-95.89],8,{animate:false});
    return [...(m ? buildMobileShareUrl() : buildShareableDesktopUrl()).searchParams];
  }, mobile);
  const shared = new URLSearchParams(locationParams);
  check(shared.get('z')==='8' && Math.abs(+shared.get('lat')-41.3)<.01 &&
    Math.abs(+shared.get('lon')+95.89)<.01, layout+' shares model center and zoom');
  await page.click('#tabForecast');
  await page.keyboard.press('End');
  await page.evaluate(()=>document.body.dispatchEvent(new KeyboardEvent('keydown',{key:' ',bubbles:true})));
  await page.click(mobile ? '[data-tab="models"]' : '#tabModels');
  check(await page.evaluate(m=>(m?S.fxx:state.currentFxx)===2 && !(m?S:state).isPlaying, mobile),
    layout+' Forecast preserves paused time and ignores hidden playback shortcuts');
  await page.evaluate(()=>{ play(); document.getElementById('tabForecast').click(); });
  check(await page.evaluate(m=>!(m?S:state).isPlaying,mobile),layout+' entering Forecast pauses playback');
  await page.click(mobile ? '[data-tab="models"]' : '#tabModels');
  await page.evaluate(m=>{
    const slider = m ? scrubSlider : scrubber;
    slider.value = '2';
    slider.dispatchEvent(new Event('input',{bubbles:true}));
  },mobile);
  if (mobile) {
    check(await page.evaluate(()=>SPEEDS.every(speed=>speed.ms*parseInt(speed.label,10)===200)),
      'mobile playback delay matches labeled speed');
  }
  await page.evaluate(async m=>{
    if(m) {
      openSheet();
      document.querySelector('.sheet-item[data-param="reflectivity"]').click();
    }
    else document.querySelector('.param-btn[data-param="reflectivity"]').click();
  },mobile);
  await page.waitForFunction(m=>(m?S.overlayLayer:state.overlayLayer)?.getElement()?.src.includes('/reflectivity/'),mobile);
  check(await page.evaluate(m=>(m?scrubSlider:scrubber).value==='2' &&
    (m?S.fxx:state.currentFxx)===2 && !(m?S:state).isPlaying &&
    (m?S:state).overlayLayer.getElement().src.includes('/reflectivity/f02.'),
    mobile),`${layout} switching products preserves the paused forecast hour`);
  if(mobile) {
    await page.evaluate(async()=>{S.model='gdps';await loadRun();});
    check(await page.evaluate(()=>S.runId==='2026093000'),'mobile uses fresh partial data before old completed runs');
    await page.evaluate(async()=>{S.model='gfs';const a=loadRun();S.model='rrfs';const b=loadRun();await Promise.all([a,b]);});
    check(await page.evaluate(()=>S.model==='rrfs'&&S.modelRuns.every(r=>r.model==='rrfs')),'mobile model switching ignores delayed responses');
    await page.evaluate(async()=>{await loadRun('2026092900');S.param='reflectivity';await loadRun(S.runId);});
    check(await page.evaluate(()=>S.runId==='2026092900'&&S.param==='reflectivity'),'mobile product change preserves selected run');
    await page.locator('#selectorPill').click();
    await page.locator('#modelProductSearch').fill('snow');
    check(await page.locator('[data-param]:visible').count()>0,'mobile product search');
    check(await page.locator('.chip[data-model="gfs"]').count()===1,'mobile GFS available');
    await page.keyboard.press('Escape');
    await page.evaluate(async()=>{const a=switchTab('satellite');const b=switchTab('models');await Promise.all([a,b]);});
    await page.waitForFunction(()=>S.overlayLayer?.getElement()?.complete);
    check(await page.evaluate(()=>S.tab==='models'&&!S.overlayLayer.getElement().src.includes('satellite/test')),'mobile tab switching cannot restore old satellite overlay');
    await page.evaluate(async()=>{await switchTab('radar');S.radarTilt=1.5;await loadRadarFrames();});
    await page.waitForFunction(()=>S.overlayLayer?.getElement()?.src.includes('upper.png'));
    check(await page.evaluate(()=>S.radarFrames.length===1&&S.radarFrames[0].tilt===1.3&&S.radarTilt===1.3&&S.overlayLayer.getElement().src.includes('upper.png')),'mobile upper radar tilt uses the requested sweep');
    check(await page.evaluate(()=>S.overlayLayer.getElement().src.includes('palette=2')),'mobile radar cache uses the frame palette version');
    check(await page.evaluate(()=>{const css=getComputedStyle(S.overlayLayer.getElement());return css.imageRendering==='pixelated'&&css.transitionDuration==='0s';}),'mobile radar preserves gate edges without crossfading');
    const oldLegend = page.waitForRequest(r=>r.url().includes('radar_palette_version=1'));
    await page.evaluate(()=>{S.radarFrames[S.radarIdx].palette_version=1;showRadarFrame(false);});
    await oldLegend;check(true,'mobile legend follows archived radar frames');
    await page.setViewportSize({width:320,height:740});
    check(await page.evaluate(()=>document.documentElement.scrollWidth===innerWidth),'mobile has no horizontal overflow at 320px');
    const pill=await page.locator('#selectorPill').boundingBox();
    const legend=await page.locator('#legendBar').boundingBox();
    check(pill && legend && (pill.x+pill.width<=legend.x || legend.x+legend.width<=pill.x ||
      pill.y+pill.height<=legend.y || legend.y+legend.height<=pill.y),'mobile product selector and legend do not overlap');
    await page.evaluate(()=>switchTab('models'));
    await page.waitForFunction(()=>S.overlayLayer?.getElement()?.complete);
    check(await page.evaluate(()=>getComputedStyle(S.overlayLayer.getElement()).imageRendering==='auto'),'mobile model imagery retains its own rendering after leaving radar');
    await page.evaluate(async()=>{S.model='rtma';await switchTab('models');});
    check(await page.evaluate(()=>S.runId===null&&S.overlayLayer===null&&playBtn.disabled),'mobile empty model clears old imagery and disables playback');
  } else {
    await page.evaluate(async()=>{state.model='gdps';await loadRuns();});
    check(await page.evaluate(()=>state.runId==='2026093000'),'desktop uses fresh partial data before old completed runs');
    await page.evaluate(async()=>{state.model='gfs';const a=loadRuns();state.model='rrfs';const b=loadRuns();await Promise.all([a,b]);});
    check(await page.evaluate(()=>state.model==='rrfs'&&state.runMeta.model==='rrfs'),'desktop model switching ignores delayed responses');
    await page.evaluate(async()=>{const a=selectRun('2026092900');const b=selectRun('2026093000');await Promise.all([a,b]);});
    check(await page.evaluate(()=>state.runId==='2026093000'&&state.runMeta.run_id==='2026093000'),'desktop run metadata commits atomically');
    await page.evaluate(async()=>{switchDataSource('satellite');await new Promise(r=>setTimeout(r,40));switchDataSource('models');await new Promise(r=>setTimeout(r,900));});
    check(await page.evaluate(()=>state.dataSource==='models'&&!state.satOverlayLayer),'desktop ignores satellite data after leaving the tab');
    await page.evaluate(async()=>{switchDataSource('radar');await new Promise(r=>setTimeout(r,100));state.radarTilt=1.5;await loadRadarTilt();});
    await page.waitForFunction(()=>state.radarOverlayLayer?.getElement()?.src.includes('upper.png'));
    check(await page.evaluate(()=>state.radarFrames.length===1&&state.radarFrames[0].tilt===1.3&&state.radarTilt===1.3&&state.radarOverlayLayer.getElement().src.includes('upper.png')),'desktop upper tilt updates playback and image together');
    check(await page.evaluate(()=>state.radarOverlayLayer.getElement().src.includes('palette=2')),'desktop radar cache uses the frame palette version');
    check(await page.evaluate(()=>{const css=getComputedStyle(state.radarOverlayLayer.getElement());return css.imageRendering==='pixelated'&&css.transitionDuration==='0s';}),'desktop radar preserves gate edges without crossfading');
    const oldLegend = page.waitForRequest(r=>r.url().includes('radar_palette_version=1'));
    await page.evaluate(()=>{state.radarFrames[state.radarFrameIdx].palette_version=1;showRadarFrame(state.radarFrameIdx);});
    await oldLegend;check(true,'desktop legend follows archived radar frames');
    await page.waitForSelector('.radar-site-icon[aria-label*="KOAX"]');
    check(await page.locator('.radar-site-icon[tabindex="0"]').count()===1 &&
      await page.locator('.radar-site-icon[aria-label]').count()===2,'radar stations have names and one keyboard entry point');
    await page.setViewportSize({width:1024,height:768});
    check(await page.evaluate(()=>{const el=document.querySelector('#radarSiteSelect');const r=el.getBoundingClientRect();return r.width>150&&r.left>=0&&r.right<=innerWidth;}),'desktop radar station selector remains visible at tablet width');
    await page.setViewportSize({width:1440,height:1000});
    await page.evaluate(async()=>{state.model='rtma';switchDataSource('models');await new Promise(r=>setTimeout(r,300));});
    check(await page.evaluate(()=>state.runId===null&&state.overlayLayer===null&&state.availableFxx.length===0),'desktop empty model clears previous run');
    await page.waitForFunction(()=>Boolean(window._stateBoundaryLayer));
    check(true,'desktop geographic boundary layer loads');
  }
  const previews=[];
  page.on('request',req=>{if(req.url().includes('.loop.webp')) previews.push(req.url());});
  await page.goto(`${models}&model=gfs&param=temp_850mb&run=${run}&fxx=0`);
  const waitFrame = file => page.waitForFunction(({mobile,file})=>{
    const el=(mobile?S:state).overlayLayer?.getElement();
    return el?.complete && el.naturalWidth && el.currentSrc.includes('/temp_850mb/'+file+'?');
  },{mobile,file});
  await waitFrame('f00.png');
  await page.waitForFunction(m=>document.getElementById(m?'scrubFrameCount':'frameCounter').textContent.includes('2/3'),mobile);
  check(await page.evaluate(m=>{
    const bar=m?scrubSlider:scrubber;
    bar.value=2;
    bar.dispatchEvent(new Event('input',{bubbles:true}));
    return bar.disabled && bar.value==='0' && (m?S.fxx:state.currentFxx)===0;
  },mobile),'download count includes later frames but a gap blocks seeking');
  releaseMiddle();
  await page.waitForFunction(m=>!(m?scrubSlider:scrubber).disabled &&
    document.getElementById(m?'scrubFrameCount':'frameCounter').textContent.includes('3/3'),mobile);
  check(await page.locator(mobile?'#scrubFrameCount':'#frameCounter').isVisible(),'the downloaded count is visible on the map');
  const downloaded=downloads.length;
  await page.evaluate(()=>play());
  await waitFrame('f01.png');
  await page.evaluate(()=>pause());
  await waitFrame('f01.png');
  await page.evaluate(()=>play());
  await waitFrame('f02.png');
  await waitFrame('f00.png');
  check(true,`${mobile?'mobile':'desktop'} GFS playback stays full resolution through pause and wraparound`);
  await page.evaluate(m=>{
    const slider=m?scrubSlider:scrubber;
    for(const i of [1,0,1]){
      slider.value=i;
      slider.dispatchEvent(new Event('input',{bubbles:true}));
    }
  },mobile);
  await waitFrame('f01.png');
  check(await page.evaluate(m=>!(m?S:state).isPlaying,mobile), 'dragging holds the selected GFS hour at full detail');
  check(failedCopies>0,'missing lossless copies fall back to original PNG during playback');
  check(downloaded===4 && downloads.length===downloaded,'repeated scrubs and loops reuse the three downloaded frames and one fallback request');
  check(!previews.length,'no preview requests during model prefetch, playback or scrubbing');
  if (!mobile) {
    const downloads=[];
    page.on('download',d=>downloads.push(d));
    await page.getByText('3×',{exact:true}).first().click();
    await page.evaluate(()=>{
      const btn=document.getElementById('loopCaptureBtn');
      btn.click();
      btn.click();
    });
    await page.waitForFunction(()=>!_loopCapture);
    check(!downloads.length && await page.evaluate(()=>!document.getElementById('scrubberBar').inert &&
      state.currentFxx===1),'canceling the loop restores controls and downloads nothing');
    const saved=page.waitForEvent('download',{timeout:30000});
    await page.locator('#loopCaptureBtn').click();
    const video=await saved;
    const file=await fs.readFile(await video.path());
    check(downloads.length===1 && video.suggestedFilename().endsWith('-loop.mp4') &&
      file.toString('ascii',4,8)==='ftyp' && file.includes('avcC'),'one H.264 MP4 download per loop');
    // This encoder writes a version 0 media header and one constant-rate time entry.
    const timescale=file.readUInt32BE(file.lastIndexOf('mdhd')+16);
    const timing=file.lastIndexOf('stts');
    check(timescale/file.readUInt32BE(timing+16)===12 && file.readUInt32BE(timing+12)===14,
      '3× MP4 has two advancing frames and a one-second hold on frame three');
    check(await page.evaluate(()=>state.currentFxx===1 && !state.isPlaying &&
      !document.getElementById('scrubberBar').inert),'export restores the selected hour and playback state');
  }
  const motion=await page.evaluate(async m=>{
    const s=m?S:state;
    const layer=s.overlayLayer;
    const anchor=L.imageOverlay(layer.getElement().currentSrc,s.overlayBounds,{opacity:0}).addTo(leafletMap);
    const slider=m?scrubSlider:scrubber;
    const startZoom=leafletMap.getZoom();
    let maxError=0,swaps=0,previous=layer.getElement();
    for(let i=0;i<60;i++) {
      if(i===12||i===36) leafletMap.setZoom(startZoom+(i===12?1:0),{animate:true});
      if(i<12||i>=52) leafletMap.panBy([i%2?57:-53,i%2?-18:22],{animate:false});
      if(i%4===0) {
        slider.value=(i/4)%3;
        slider.dispatchEvent(new Event('input',{bubbles:true}));
      }
      await new Promise(requestAnimationFrame);
      const img=layer.getElement();
      if(img!==previous) swaps++;
      previous=img;
      const actual=img.getBoundingClientRect(),expected=anchor.getElement().getBoundingClientRect();
      for(const side of ['left','top','right','bottom']) maxError=Math.max(maxError,Math.abs(actual[side]-expected[side]));
    }
    anchor.remove();
    return {maxError,swaps};
  },mobile);
  check(motion.swaps>2 && motion.maxError<1,`model frames stay aligned through pan and zoom (${motion.swaps} swaps, ${motion.maxError}px drift)`);
  check(errors.length===0,`${mobile?'mobile':'desktop'} no JavaScript errors: ${errors.join(', ')}`);
  await context.close();
 }
 console.log(`${passed} browser checks passed`);
 } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
