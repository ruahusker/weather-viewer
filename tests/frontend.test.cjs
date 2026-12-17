'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const source = (file) => fs.readFileSync(path.join(root, file), 'utf8');

for (const filename of ['web/static/js/app.js', 'web/static/js/mobile.js']) {
 test(`${filename}: hidden playback pauses and resumes only if it was playing`, () => {
  const code = source(filename).match(/let resumePlaybackWhenVisible = false;[\s\S]*?^\}/m)[0];
  const state = {isPlaying: true};
  const ctx = vm.createContext({state, S: state, document:{hidden:true},
   pause(){state.isPlaying=false;}, play(){state.isPlaying=true;},
   window:{ViewerUI:{frames:{pump(){}}}}});
  vm.runInContext(code+';handlePageVisibility();',ctx);
  assert.equal(state.isPlaying,false);
  ctx.document.hidden=false;vm.runInContext('handlePageVisibility()',ctx);
  assert.equal(state.isPlaying,true);
  state.isPlaying=false;ctx.document.hidden=true;vm.runInContext('handlePageVisibility()',ctx);
  ctx.document.hidden=false;vm.runInContext('handlePageVisibility()',ctx);
  assert.equal(state.isPlaying,false);
 });
}

function mobileContext(search = '') {
  const elements = new Map();
  const element = () => ({textContent:'',innerHTML:'',value:'0',max:'0',disabled:false,hidden:false,
    classList:{add(){},remove(){},contains(){return true;},toggle(){}},
    setAttribute(){},addEventListener(){},querySelectorAll(){return [];},getContext(){return {clearRect(){},createLinearGradient(){return {addColorStop(){}}},fillRect(){}}},appendChild(){}});
  const context = vm.createContext({URL,URLSearchParams,AbortController,Image:class{},setTimeout,clearTimeout,setInterval,clearInterval,console,
    window:{location:{pathname:'/',search,href:'http://localhost/'+search}},
    document:{getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},addEventListener(){},querySelectorAll(){return [];},createElement:element},
    navigator:{},localStorage:{setItem(){}}});
  vm.runInContext(source('web/static/js/mobile.js'),context);
  return context;
}

test('mobile: all desktop products and explicit model support are available', () => {
 const ctx=mobileContext();
 const catalog=vm.runInContext('PARAMS.flatMap(group => group.items)',ctx);
 const desktop=[...source('web/static/index.html').matchAll(/<button\b([^>]*)>[\s\S]*?<\/button>/g)];
 const expected=new Map();
 for(const [,attrs] of desktop){const param=attrs.match(/data-param="([^"]+)"/);const models=attrs.match(/data-models="([^"]+)"/);if(param&&models)expected.set(param[1],models[1].split(',').sort());}
 assert.equal(catalog.length,expected.size);
 for(const item of catalog) assert.deepEqual(Array.from(item.models).sort(),expected.get(item.id),item.id);
 for (const id of ['kuchera_6hr', 'kuchera_12hr', 'snow_10to1_6hr', 'snow_10to1_12hr']) {
  assert.ok(expected.get(id).includes('ecmwf'), id);
  assert.ok(expected.get(id).includes('aifs'), id);
  assert.ok(expected.get(id).includes('aigfs'), id);
 }
 for (const [id, end] of Object.entries({ecmwf:360,eps:360,aifs:360,aigfs:384,gefs:384})) {
  assert.equal(vm.runInContext(`MODELS.${id}.maxFxx`,ctx),end);
  assert.ok(expected.get('temp_2m').includes(id));
 }
 assert.deepEqual(expected.get('eps_snow_24h_6in'),['eps']);
 assert.ok(expected.get('precip_6h').includes('aigfs'));
 assert.equal(vm.runInContext("modelSupportsParam('rap', {models:['hrrr']})",ctx),false);
});

test('mobile: subhourly forecast and satellite ordinal times remain valid', () => {
 const ctx=mobileContext();
 assert.equal(viewerUIContext().ui.forecastMinutes('01_15min'),75);
 const ordinal=vm.runInContext("formatTs('2026-273T17:56:00Z')",ctx);
 const calendar=vm.runInContext("formatTs('2026-09-30T17:56:00Z')",ctx);
 assert.equal(ordinal,calendar);
 assert.ok(!ordinal.includes('273T'));
});

test('mobile: shell switching retains the requested weather view', () => {
 const ctx=mobileContext('?view=mobile&source=models&model=gfs');
 assert.equal(vm.runInContext('S.tab',ctx),'models');
 assert.equal(vm.runInContext('S.model',ctx),'gfs');
});

test('mobile: switching models preserves equivalent weather parameters', () => {
 const ctx=mobileContext();
 assert.equal(vm.runInContext("firstSupportedModelParam('rrfs', 'mlcape')",ctx),'cape_ml');
 assert.equal(vm.runInContext("firstSupportedModelParam('gdps', 'cape')",ctx),'cape_surface');
 assert.equal(vm.runInContext("firstSupportedModelParam('gefs', 'precip')",ctx),'precip_6h');
 assert.equal(vm.runInContext("firstSupportedModelParam('rtma', 'mslp')",ctx),'psfc');
 assert.equal(vm.runInContext("firstSupportedModelParam('hrrr', 'psfc')",ctx),'mslp');
});

test('mobile: delayed model response cannot overwrite a newer selection', async () => {
 const ctx=mobileContext();
 vm.runInContext(`S.tab='models'; S.model='hrrr'; S.param='temp_2m';
   let releaseOld;
   api = (path) => path.includes('model=hrrr') ? new Promise(resolve => { releaseOld=resolve; }) : Promise.resolve([]);
   clearOverlay=()=>{};
   const oldLoad=loadRun();
   S.model='gfs';
   const newLoad=loadRun();`,ctx);
 await vm.runInContext('newLoad',ctx);
 vm.runInContext("releaseOld([{run_id:'2026010100'}])",ctx);
 await vm.runInContext('oldLoad',ctx);
 assert.equal(vm.runInContext('S.model',ctx),'gfs');
 assert.equal(vm.runInContext('S.runId',ctx),null);
 assert.equal(vm.runInContext('S.modelRuns.length',ctx),0);
});

test('mobile: failed surface frames are handled and stop playback', async () => {
 const ctx=mobileContext();
 vm.runInContext("S.tab='surface';S.surfaceFrames=[{generated:123}];S.isPlaying=true;window.ViewerUI={frames:{show:(i,draw)=>draw('blob:frame')}};fetch=async()=>{throw new Error('offline')}",ctx);
 vm.runInContext('showSurfaceFrame(0)',ctx);
 await new Promise(resolve=>setImmediate(resolve));
 assert.equal(vm.runInContext('S.isPlaying',ctx),false);
 assert.match(vm.runInContext('topInfo.textContent',ctx),/Unable to load/);
});

test('service worker: activation preserves unrelated application caches', async () => {
 const handlers={},deleted=[];
 const ctx=vm.createContext({self:{addEventListener(name,fn){handlers[name]=fn;},clients:{claim:async()=>{}},location:{origin:'https://example.test'}},caches:{keys:async()=>['unrelated-app','wx-pwa-v42',...vm.runInContext('[CACHE_NAME, IMAGE_CACHE]',ctx)],delete:async name=>deleted.push(name)}});
 vm.runInContext(source('web/static/sw.js'),ctx);
 let work;handlers.activate({waitUntil(promise){work=promise;}});await work;
 assert.deepEqual(deleted,['wx-pwa-v42']);
});

test('service worker: offline weather API returns an explicit failure, not stale data', async () => {
 const handlers={};const ctx=vm.createContext({URL,Response,self:{addEventListener(n,f){handlers[n]=f;},location:{origin:'https://example.test'}},fetch:async()=>{throw Error('offline')}});
 vm.runInContext(source('web/static/sw.js'),ctx);
 let response;handlers.fetch({request:{url:'https://example.test/api/alerts',method:'GET'},respondWith(promise){response=promise;}});
 assert.equal((await response).status,503);
});

test('service worker: image storage stays bounded', async () => {
 const deleted=[];const ctx=vm.createContext({self:{addEventListener(){}},caches:{open:async()=>({put:async()=>{},keys:async()=>Array.from({length:120},(_,i)=>i),delete:async key=>deleted.push(key)})}});
 vm.runInContext(source('web/static/sw.js'),ctx);
 await vm.runInContext("saveResponse('test',{}, {ok:true},96)",ctx);
 assert.equal(deleted.length,24);
});

test('all shipped scripts parse before browser execution', () => {
 assert.doesNotThrow(()=>new vm.Script(source('web/static/js/loop-video-worker.js')));
 for(const file of ['web/static/js/app.js','web/static/js/ui-v4.js','web/static/js/mobile.js','web/static/js/mobile-ui-v4.js','web/static/js/pressure-contours.js','web/static/js/map-capture.js','web/static/js/viewer-ui.js','web/static/js/surface-obs.js','web/static/js/meteogram.js','web/static/sw.js']) {
  assert.doesNotThrow(()=>new vm.Script(source(file)),file);
 }
});

function mapCaptureContext() {
 const originals={model:{style:{visibility:''}},boundary:{style:{visibility:'visible'}}};
 const pane=(original)=>({children:[original],appendChild(canvas){this.children.push(canvas);canvas.parent=this;}});
 const panes={modelCanvasPane:pane(originals.model),boundaryPane:pane(originals.boundary)};
 const fills=[];
 const rectangle={options:{stroke:false,fill:true,fillColor:'#000000',fillOpacity:1},
  getLatLngs:()=>[[{lat:-200,lng:-300},{lat:-200,lng:1400},{lat:900,lng:1400},{lat:900,lng:-300}]]};
 const border={options:{stroke:true,color:'#ffffff',weight:1},getLatLngs:()=>[{lat:10,lng:10},{lat:20,lng:20}]};
 const mapEl={clientWidth:1000,clientHeight:600};
 const context=vm.createContext({state:{},window:{devicePixelRatio:2,_modelCanvasBackingLayer:rectangle,_stateBoundaryLayer:border},
  leafletMap:{getContainer:()=>mapEl,getPane:(name)=>panes[name],hasLayer:(layer)=>layer===rectangle||layer===border,
   containerPointToLayerPoint:()=>({x:237,y:-81}),latLngToContainerPoint:(point)=>({x:point.lng,y:point.lat})},
  document:{querySelector:()=>mapEl,createElement(){
   const drawing={scale(){},beginPath(){},moveTo(){},lineTo(){},closePath(){},stroke(){},fill(){fills.push(this.fillStyle);}};
   return {style:{},getContext:()=>drawing,remove(){this.parent.children=this.parent.children.filter(child=>child!==this);}};
  }},requestAnimationFrame:(callback)=>callback(),loadHtml2Canvas:async()=>{},buildCaptureMetadata:()=>'',beginMapLoading(){},endMapLoading(){}});
 const app=source('web/static/js/app.js');
 const start=app.indexOf('async function captureMapSectionCanvas(');
 vm.runInContext(app.slice(start,app.indexOf('\nfunction buildCaptureFilename()',start)),context);
 return {context,panes,originals,fills};
}

test('map export preserves the full model background, pan position and layer order', () => {
 const {context,panes,originals,fills}=mapCaptureContext();
 vm.runInContext('cleanup=prepareMapCaptureOverlays()',context);
 assert.deepEqual(fills,['#000000']);
 for(const name of ['modelCanvasPane','boundaryPane']) {
  const canvas=panes[name].children[1];
  assert.equal(canvas.width,2000);assert.equal(canvas.height,1200);
  assert.equal(canvas.style.left,'237px');assert.equal(canvas.style.top,'-81px');
 }
 assert.equal(originals.model.style.visibility,'hidden');
 assert.equal(originals.boundary.style.visibility,'hidden');
 vm.runInContext('cleanup()',context);
 assert.equal(originals.model.style.visibility,'');
 assert.equal(originals.boundary.style.visibility,'visible');
 assert.deepEqual(panes.modelCanvasPane.children,[originals.model]);
 assert.deepEqual(panes.boundaryPane.children,[originals.boundary]);
});

test('failed screenshot export restores the map background and boundaries', async () => {
 const {context,panes,originals}=mapCaptureContext();
 context.html2canvas=async()=>{throw new Error('capture failed');};
 await assert.rejects(vm.runInContext('captureMapSectionCanvas()',context),/capture failed/);
 assert.equal(originals.model.style.visibility,'');
 assert.equal(originals.boundary.style.visibility,'visible');
 assert.deepEqual(panes.modelCanvasPane.children,[originals.model]);
 assert.deepEqual(panes.boundaryPane.children,[originals.boundary]);
});

test('old model runs are clearly distinguished from recent runs', () => {
 const ctx=mobileContext();
 assert.equal(vm.runInContext("modelRunIsOld('2026093000','gdps',Date.UTC(2026,8,30,18))",ctx),false);
 assert.equal(vm.runInContext("modelRunIsOld('2026052100','gdps',Date.UTC(2026,8,30,18))",ctx),true);
 assert.equal(vm.runInContext("modelRunIsOld('2026093000','hrrr',Date.UTC(2026,8,30,18))",ctx),true);
});

function fakeTimers(ctx) {
 const timers=new Map();let id=0;
 ctx.setTimeout=(fn,delay)=>{timers.set(++id,{fn,delay});return id;};
 ctx.clearTimeout=key=>timers.delete(key);
 return {timers, next(){assert.equal(timers.size,1);const [key,task]=timers.entries().next().value;timers.delete(key);task.fn();return task.delay;}};
}
function desktopPlaybackContext() {
 const ctx=vm.createContext({state:{dataSource:'radar',radarFrames:[{},{},{}],radarFrameIdx:0},
  leafletMap:null,playBtn:{setAttribute(){}},PAUSE_ICON_SVG:'pause',PLAY_ICON_SVG:'play',
  window:{ViewerUI:{frames:{next:i=>(i+1)%3}}},currentFramePosition:()=>({idx:ctx.state.radarFrameIdx})});
 const clock=fakeTimers(ctx);const app=source('web/static/js/app.js');
 vm.runInContext(app.slice(app.indexOf('const LOOP_END_PAUSE_MULTIPLIER'),app.indexOf('\nfunction play()'))+'\n'+app.match(/function pause\(\) \{[\s\S]*?^\}/m)[0],ctx);
 return {ctx,clock};
}
test('MP4 and playback share the labeled 1×, 3×, 5× and 10× rates and end pause',()=>{
 const {ctx}=desktopPlaybackContext();
 const defaults=source('web/static/js/core/state.js');
 ctx.state.playSpeedMs=Number(defaults.match(/playSpeedMs:\s*(\d+)/)[1]);
 const buttons=[...source('web/static/index.html').matchAll(/data-speed="(\d+)">(\d+)×/g)];
 assert.deepEqual(buttons.map(b=>Number(b[2])),[1,3,5,10]);
 for (const [,speed,label] of buttons) {
  ctx.state.playSpeed=Number(speed);
  const {fps,interval}=vm.runInContext('loopTiming()',ctx);
  assert.equal(fps,4*Number(label));
  assert.equal(interval,1000/fps);
  assert.equal(vm.runInContext('playbackDelay(loopTiming().interval,true)',ctx),1000);
 }
});
test('desktop animation holds the last frame before wrapping; first frame has normal timing',()=>{
 const {ctx,clock}=desktopPlaybackContext();
 vm.runInContext('startLoopPlayback(100,()=>{state.radarFrameIdx=(state.radarFrameIdx+1)%3;});',ctx);
 assert.equal(ctx.state.radarFrameIdx,1);
 assert.equal(clock.next(),100);
 assert.equal(ctx.state.radarFrameIdx,2);
 assert.equal(clock.next(),1000);
 assert.equal(ctx.state.radarFrameIdx,0);
 assert.equal(clock.next(),100);
 vm.runInContext('pause()',ctx);assert.equal(clock.timers.size,0);
});
test('desktop last-frame hold begins after image load and canceled callbacks cannot resume playback',()=>{
 const {ctx,clock}=desktopPlaybackContext();const listeners=new Map();
 ctx.img={complete:false,addEventListener:(name,fn)=>listeners.set(name,fn),removeEventListener:(name,fn)=>{if(listeners.get(name)===fn)listeners.delete(name);}};
 vm.runInContext('getActiveOverlayImage=()=>img;state.radarFrameIdx=1;startLoopPlayback(100,()=>{state.radarFrameIdx=(state.radarFrameIdx+1)%3;});',ctx);
 assert.equal(clock.timers.size,0);const oldLoad=listeners.get('load');
 ctx.img.complete=true;oldLoad();assert.equal(clock.timers.values().next().value.delay,1000);
 vm.runInContext('pause();img.complete=false;startLoopPlayback(100,()=>{});',ctx);
 oldLoad();assert.ok(listeners.has('load'));assert.equal(clock.timers.size,0);
 vm.runInContext('pause()',ctx);assert.equal(listeners.size,0);
 oldLoad();assert.equal(clock.timers.size,0);
});
test('desktop last-frame detection supports subhourly models and every animated view',()=>{
 const {ctx}=desktopPlaybackContext();
 for(const [type,props] of [['models',{currentFxx:'00_45min',availableFxx:[0,'00_15min','00_45min']}],['satellite',{satFrameIdx:1,satFrames:[{},{}]}],['home',{homeRadarFrameIdx:1,homeRadarFrames:[{},{}]}]]) {
  Object.assign(ctx.state,props,{dataSource:type});assert.equal(vm.runInContext('isLastPlaybackFrame()',ctx),true,type);
 }
});
test('phone radar animation holds the final frame, then wraps without an extra first-frame pause',()=>{
 const ctx=mobileContext();const clock=fakeTimers(ctx);
 vm.runInContext("window.ViewerUI={frames:{next:i=>(i+1)%3}};S.tab='radar';S.speedIdx=0;scrubSlider.max='2';scrubSlider.value='0';frameUrl=()=>null;onScrub=()=>{S.radarIdx=Number(scrubSlider.value)};play();",ctx);
 const normal=vm.runInContext('SPEEDS[S.speedIdx].ms',ctx);
 assert.equal(vm.runInContext('S.radarIdx',ctx),1);
 assert.equal(clock.next(),normal);assert.equal(vm.runInContext('S.radarIdx',ctx),2);
 assert.equal(clock.next(),Math.max(1000,normal*1.75));assert.equal(vm.runInContext('S.radarIdx',ctx),0);
 assert.equal(clock.next(),normal);vm.runInContext('pause()',ctx);assert.equal(clock.timers.size,0);
});

function pressureVectorContext() {
 const requests=new Map(),events=[];
 function Group() {}
 Group.prototype.initialize=function(layers,options){this.options=options||{};this.layers=[];};
 Group.prototype.clearLayers=function(){this.layers=[];};
 Group.prototype.addLayer=function(layer){this.layers.push(layer);};
 Group.prototype.onRemove=function(){};
 Group.prototype.fire=function(name){events.push(name);};
 Group.extend=function(methods){function Layer(...args){this.initialize(...args);}Layer.prototype=Object.assign(Object.create(Group.prototype),methods);return Layer;};
 const ctx=vm.createContext({window:{},Event,fetch:(url)=>new Promise(resolve=>requests.set(url,resolve)),
  L:{LayerGroup:Group,Marker:class{},geoJSON:(data,options)=>({data,options}),marker:(position,options)=>({position,options}),divIcon:(options)=>options}});
 vm.runInContext(source('web/static/js/pressure-contours.js'),ctx);
 const layer=ctx.window.PressureContours.layer('old.contours.json');
 layer._map={};layer._renderer={_container:new EventTarget(),remove(){}};
 const data=(value)=>({type:'FeatureCollection',features:[{type:'Feature',properties:{kind:'isobar',major:true,opacity:.65,value},geometry:{type:'MultiLineString',coordinates:[[[0,0],[1,1]]]}}]});
 const resolve=(url,value)=>requests.get(url)({ok:true,json:async()=>data(value)});
 return {ctx,layer,events,resolve};
}

test('late pressure-vector downloads cannot replace the selected forecast frame', async()=>{
 const {layer,events,resolve}=pressureVectorContext();
 layer.setUrl('old.contours.json');const old=layer._loading;
 layer.setUrl('new.contours.json');const current=layer._loading;
 resolve('new.contours.json',1008);await current;
 resolve('old.contours.json',1004);await old;
 assert.equal(layer._data.features[0].properties.value,1008);
 assert.deepEqual(events,['load']);
 assert.equal(layer.getElement().complete,true);
});

test('removing pressure vectors cancels pending frame updates', async()=>{
 const {layer,events,resolve}=pressureVectorContext();
 layer.setUrl('old.contours.json');const pending=layer._loading;
 layer.onRemove({});resolve('old.contours.json',1004);await pending;
 assert.deepEqual(layer.layers,[]);assert.deepEqual(events,[]);
 assert.equal(layer._data,null);
});

test('pressure frame selection uses vectors when available and PNGs for older frames',()=>{
 const ctx=mobileContext();
 ctx.window.PressureContours={isUrl:()=>true};
 vm.runInContext("S.model='nam3km';S.runId='2026100812';S.param='mslp';S.vectorAvailability={mslp:[0,2]};",ctx);
 assert.match(vm.runInContext('mobileModelFrameUrl(0)',ctx),/f00\.contours\.json/);
 assert.match(vm.runInContext('mobileModelFrameUrl(1)',ctx),/f01\.png/);
});

test('desktop and phone prefer scalable wind images and retain PNG fallback',()=>{
 const mobile=mobileContext();
 mobile.window.PressureContours={};
 vm.runInContext("S.model='hrrr';S.runId='2026101719';S.param='wind_speed';S.vectorAvailability={wind_speed:[0]};",mobile);
 assert.match(vm.runInContext('mobileModelFrameUrl(0)',mobile),/f00\.wind\.svg/);
 assert.match(vm.runInContext('mobileModelFrameUrl(1)',mobile),/f01\.png/);
 const desktop=vm.createContext({BASE:'/wx',MODEL_IMAGE_VERSION:'wind-test',window:{PressureContours:{}},state:{model:'hrrr',vectorAvailableByParam:{wind_speed:[0]}}});
 const code=source('web/static/js/app.js').match(/function overlayUrl\(runId, param, fxx\) \{[\s\S]*?^\}/m)[0];
 vm.runInContext(code,desktop);
 assert.match(vm.runInContext("overlayUrl('2026101719','wind_speed',0)",desktop),/f00\.wind\.svg/);
 assert.match(vm.runInContext("overlayUrl('2026101719','wind_speed',1)",desktop),/f01\.png/);
 // Gusts and max wind carry barbs too, published as the same vector sidecar.
 vm.runInContext("state.vectorAvailableByParam={wind_gusts:[0],max_wind:[0],mslp:[0]}",desktop);
 assert.match(vm.runInContext("overlayUrl('2026101719','wind_gusts',0)",desktop),/wind_gusts\/f00\.wind\.svg/);
 assert.match(vm.runInContext("overlayUrl('2026101719','max_wind',0)",desktop),/max_wind\/f00\.wind\.svg/);
 assert.match(vm.runInContext("overlayUrl('2026101719','mslp',0)",desktop),/mslp\/f00\.contours\.json/);
 vm.runInContext("S.param='max_wind';S.vectorAvailability={max_wind:[0]};",mobile);
 assert.match(vm.runInContext('mobileModelFrameUrl(0)',mobile),/max_wind\/f00\.wind\.svg/);
});

function captureMetadataContext() {
 const ctx=vm.createContext({window:{},Date});
 vm.runInContext(source('web/static/js/map-capture.js'),ctx);
 return ctx.window.MapCaptureMetadata;
}

test('export metadata contains the selected model, run and subhourly valid time across midnight',()=>{
 const capture=captureMetadataContext();
 const text=capture.model({model:'nam3km',product:'MSLP (mb)',runId:'2026100823',fxx:'01_15min'});
 assert.match(text,/NAM 3 km · MSLP \(mb\)/);
 assert.match(text,/Run: 2026-10-08 23:00 UTC · F\+01:15/);
 assert.match(text,/Valid: 2026-10-09 00:15 UTC/);
 assert.match(capture.model({model:'hrrr',runId:'invalid',fxx:0}),/Valid: --/);
});

test('export caption resets the scaled capture context and fits inside phone images',()=>{
 const capture=captureMetadataContext(),rectangles=[],texts=[],transforms=[];
 const ctx={save(){},restore(){},measureText:(text)=>({width:text.length*7}),
  setTransform:(...matrix)=>transforms.push(matrix),beginPath(){},roundRect:(...rect)=>rectangles.push(rect),fill(){},stroke(){},
  fillText:(text,x,y)=>texts.push({text,x,y})};
 const canvas={width:780,height:1688,getContext:()=>ctx};
 const text=capture.model({model:'nam3km',product:'A long product title that should wrap neatly inside the exported phone image',runId:'2026100812',fxx:48});
 assert.equal(capture.stamp(canvas,text,{scale:2}),canvas);
 assert.deepEqual(transforms,[[2,0,0,2,0,0]]);
 const [x,y,width,height]=rectangles[0];
 assert.ok(x>=0&&y>=0&&x+width<=390&&y+height<=844);
 assert.ok(texts.every(row=>row.x>=0&&row.x+ctx.measureText(row.text).width<=390&&row.y<=844));
 assert.ok(texts.some(row=>row.text.includes('Run:')));
 assert.ok(texts.some(row=>row.text.includes('Valid:')));
});

function viewerUIContext(saved='[]') {
 const storage=new Map([['wx_favorite_products',saved]]),handlers={};
 const ctx=vm.createContext({window:{addEventListener:(name,handler)=>{handlers[name]=handler;}},
  localStorage:{getItem:(key)=>storage.get(key),setItem:(key,value)=>storage.set(key,value)}});
 vm.runInContext(source('web/static/js/viewer-ui.js'),ctx);
 return {ui:ctx.window.ViewerUI,storage,handlers,ctx};
}

test('both layouts select lossless copies only when compatible with the original frame',()=>{
 const mobile=mobileContext();
 mobile.window.PressureContours={};
 const desktop=vm.createContext({BASE:'/wx',MODEL_IMAGE_VERSION:'test',window:{PressureContours:{}},state:{}});
 for (const name of ['overlayUrl','desktopFrameUrl']) {
  vm.runInContext(source('web/static/js/app.js').match(new RegExp('function '+name+'[(][\\s\\S]*?^}', 'm'))[0],desktop);
 }
 for (const [param,ext] of [['wind_500mb','wind.svg'],['temp_850mb','png'],['vort_500mb','png'],['mslp','contours.json']]) {
  const available={[param+'.loop']:[0],_compact:[param]};
  if(ext!=='png') available[param]=[0];
  Object.assign(desktop.state,{dataSource:'models',model:'gfs',runId:'2026121512',parameter:param,vectorAvailableByParam:available,availableFxx:[0,1]});
  Object.assign(vm.runInContext('S',mobile),{tab:'models',model:'gfs',runId:'2026121512',param,vectorAvailability:available,fxxList:[0,1]});
  for (const [ctx,name] of [[mobile,'frameUrl'],[desktop,'desktopFrameUrl']]) {
   assert.ok(vm.runInContext(name+'(0)',ctx).includes('/'+param+'/f00.'+ext+'?'));
   assert.ok(vm.runInContext(name+'(1)',ctx).includes('/'+param+'/f01.png?'));
   ctx.window.ViewerUI=viewerUIContext().ui;
   const copy=ext==='wind.svg'?'lossless.svg':'webp';
   available._lossless={[param]:{f00:copy,f01:'loop.webp'}};
   assert.ok(vm.runInContext(name+'(0)',ctx).includes('/'+param+'/f00.'+(ext==='contours.json'?ext:copy)+'?'));
   assert.ok(vm.runInContext(name+'(1)',ctx).includes('/'+param+'/f01.png?'));
   delete available._lossless;
  }
 }
});

test('failed model images retry the matching original exactly once',()=>{
 const {ui}=viewerUIContext();
 for (const [input,expected] of [['/f03_15min.webp?v=1','/f03_15min.png?v=1'],
  ['blob:uuid#/f101.lossless.svg?v=2','/f101.wind.svg?v=2']]) {
  const img={src:input};
  assert.equal(ui.retryOriginal(img),true);
  assert.equal(img.src,expected);
  assert.equal(ui.retryOriginal(img),false);
 }
 assert.equal(ui.retryOriginal({src:'/f01.loop.webp'}),false);
});

function timeline() {
 const {ui,ctx}=viewerUIContext();
 const clock=fakeTimers(ctx), requests=[], revoked=[];
 const counter={id:'frameCounter',classList:{toggle(){},remove(){}},setAttribute(){},removeAttribute(){}};
 const slider={dataset:{},style:{setProperty(k,v){this[k]=v;}}};
 Object.assign(ctx,{AbortController,document:{hidden:false},Image:class{},
   URL:{createObjectURL:b=>'blob:'+b.id,revokeObjectURL:id=>revoked.push(id)},
   fetch:(url,{signal})=>new Promise(resolve=>requests.push({url,signal,resolve}))});
 const finish=async (url,ok=true)=>{
   const req=requests.find(r=>r.url===url && !r.done);
   assert.ok(req,'requested '+url);
   req.done=true;
   req.resolve({ok,blob:async()=>({id:url,size:80*1024*1024})});
   await new Promise(resolve=>setImmediate(resolve));
 };
 return {cache:ui.frames,clock,counter,slider,requests,finish,revoked,ctx};
}

test('full forecast downloads start immediately, stay bounded and survive repeated scrubs',async()=>{
 const {cache,counter,slider,requests,finish,revoked}=timeline();
 const urls=Array.from({length:209},(_,i)=>'/rendered/gfs/run/precip/f'+i+'.png');
 cache.plan(urls,0,counter,slider);
 assert.deepEqual(requests.map(r=>r.url),urls.slice(0,4));
 const shown=[];
 cache.show(0,src=>shown.push(src));
 await finish(urls[0]);
 await finish(urls[2]);
 assert.equal(cache.clamp(208),0);
 assert.ok(slider.disabled);
 assert.equal(cache.next(0),null);
 assert.match(counter.textContent,/2\/209 downloaded/);
 await finish(urls[1]);
 assert.equal(cache.clamp(208),2);
 assert.equal(cache.next(2),0);
 assert.equal(slider.disabled,false);
 for(const i of [2,0,1,0]) cache.show(i,src=>shown.push(src));
 assert.equal(shown.length,5);
 assert.equal(shown[0],shown.at(-1));
 for(const url of urls.slice(3)) await finish(url);
 assert.equal(requests.length,209);
 assert.equal(cache.clamp(208),208);
 assert.equal(slider.style['--ready-to'],'100%');
 assert.match(counter.title,/209 of 209/);
 assert.ok(urls.every(u=>cache.source(u).startsWith('blob:')));
 await Promise.all([...urls].reverse().map(cache.load));
 assert.equal(requests.length,209);
 cache.clear();
 assert.equal(revoked.length,209);
 assert.equal(slider.dataset.prefetch,undefined);
});

test('revisiting distant frames reuses painted images within the decoded memory limit',async()=>{
 const {cache,finish,clock}=timeline();
 const urls=['a.png','b.png','c.png','d.png','e.png','f.png'];
 cache.plan(urls,0);
 for (const url of urls) await finish(url);
 const paint=idx=>cache.show(idx,src=>cache.remember(src,{naturalWidth:2560,naturalHeight:2048}));
 paint(0);
 const first=cache.image(cache.source(urls[0]));
 paint(5);
 clock.next();
 assert.equal(cache.image(cache.source(urls[0])),first);
 paint(4);
 assert.equal(cache.image(cache.source(urls[0])),undefined);
 assert.ok(cache.has(urls[0]));
 const last=cache.source(urls[4]);
 cache.clear();
 assert.equal(cache.image(last),undefined);
});

function comparisonQueue() {
 const {ctx,requests,finish,revoked}=timeline();
 const groups=Array.from({length:4},(_,i)=>['a','b','c','d'].map(m=>m+i+'.webp'));
 const paints=[], progress=[], failures=[];
 const code=source('web/static/js/viewer-tools.js');
 Object.assign(ctx,{mobile:false,ViewerUI:ctx.window.ViewerUI,PressureContours:{isUrl:()=>false},
   Image:class {naturalWidth=100;naturalHeight=100;async decode(){}},
 });
 vm.runInContext(code.slice(code.indexOf('  function comparisonTimeline('),code.indexOf('  /** The same selection')),ctx);
 const queue=ctx.comparisonTimeline(groups,
  (n,total,retry)=>progress.push([n,total,retry]),
  (index,items,current)=>paints.push([index,current,...Array.from(items,item=>item.src)]),
  ()=>failures.push(true));
 return {groups,queue,paints,progress,requests,finish,revoked,failures};
}

test('comparison counts complete shared times and reuses decoded groups in both directions',async()=>{
 const {groups,queue,paints,progress,requests,finish,revoked,failures}=comparisonQueue();
 queue.seek(0);
 assert.deepEqual(requests.map(r=>r.url),groups[0]);
 for(const url of groups[0].slice(0,3)) await finish(url);
 assert.deepEqual(progress.at(-1),[0,4,false]);
 assert.equal(paints.length,0);
 await finish(groups[0][3]);
 assert.deepEqual(progress.at(-1),[1,4,false]);
 assert.deepEqual(paints[0],[0,true,...groups[0].map(url=>'blob:'+url+'#'+url)]);
 for(const url of groups.slice(1).flat()) await finish(url);
 assert.deepEqual(progress.at(-1),[4,4,false]);
 for(const index of [1,2,3,2,1,0]) queue.seek(index);
 assert.deepEqual(paints.map(row=>row[0]),[0,1,2,3,2,1,0]);
 assert.equal(requests.length,16);
 assert.deepEqual(failures,[]);
 queue.clear();
 assert.equal(revoked.length,16);
});

test('rapid seeks keep one load moving and ignore late responses after clearing',async()=>{
 const {groups,queue,paints,requests,finish,failures}=comparisonQueue();
 queue.seek(0);
 for(const url of groups[0]) await finish(url);
 for(const index of [1,2,3]) queue.seek(index);
 assert.equal(requests.length,8);
 assert(requests.every(r=>!r.signal.aborted));
 for(const url of groups[1]) await finish(url);
 assert.deepEqual(paints.map(row=>row.slice(0,2)),[[0,true],[1,false]]);
 for(const url of groups[3]) await finish(url);
 assert.deepEqual(paints.at(-1).slice(0,2),[3,true]);
 queue.seek(2);
 queue.clear();
 for(const url of groups[2]) await finish(url);
 assert.equal(paints.length,3);
 assert.deepEqual(failures,[]);
});

test('paused product changes follow forecast time across different cadences',()=>{
 const {pausedForecastIndex:index}=viewerUIContext().ui;
 assert.equal(index([0,3,6,9],6),2);
 assert.equal(index([1,2,3],null),0);
 assert.equal(index([0,'01','01_15min','01_30min'],1),1);
 assert.equal(index([0,1,2],'01_45min'),2);
 assert.equal(index([0,1,2],'01_30min'),1);
 assert.equal(index([0,3,6],15),2);
});

test('satellite and forecast timelines prefetch forward, including from a shared time',async()=>{
 const urls=['a','b','c','d','e','f'];
 for(const source of ['satellite','models']) {
  for(const start of [0,2]) {
   const {cache,requests,finish,counter,slider}=timeline();
   cache.plan(urls,start,counter,slider,source);
   const order=urls.slice(start).concat(urls.slice(0,start));
   assert.deepEqual(requests.map(r=>r.url),order.slice(0,4));
   for(const url of order) await finish(url);
   assert.deepEqual(requests.map(r=>r.url),order);
   assert.equal(cache.clamp(0),0);
   assert.equal(cache.clamp(9),5);
  }
 }
});

test('newest-first live history, refresh overlap and switching products respect the selected frame',async()=>{
 const {cache,requests,finish,counter,slider,revoked}=timeline();
 const urls=['a','b','c','d','e','f'];
 cache.plan(urls,5,counter,slider);
 assert.deepEqual(requests.map(r=>r.url),['f','e','d','c']);
 await finish('f');await finish('e');await finish('c');
 assert.equal(cache.clamp(0),4);
 assert.equal(cache.next(5),4);
 await finish('d');
 assert.equal(cache.clamp(0),2);
 cache.plan(['c','d','e','f','g'],4,counter,slider);
 assert.ok(requests.find(r=>r.url==='a').signal.aborted);
 assert.ok(requests.find(r=>r.url==='b').signal.aborted);
 await finish('g');
 assert.match(counter.title,/5 of 5/);
 assert.equal(cache.clamp(0),0);
 cache.plan(['x','y','z'],1,counter,slider);
 assert.equal(revoked.length,5);
 assert.deepEqual(requests.slice(-3).map(r=>r.url),['y','z','x']);
 cache.show(1,()=>assert.fail('discarded paint'));
 cache.clear();
 await finish('y');
 assert.ok(!cache.has('y'));
 cache.plan(['y'],0,counter,slider);
 await finish('y');
 assert.ok(cache.has('y'));
});

test('failed downloads are retried and never counted or skipped across',async()=>{
 const {cache,clock,finish,counter,slider}=timeline();
 cache.plan(['a','b','c'],0,counter,slider);
 await finish('a');await finish('b',false);await finish('c');
 assert.match(counter.title,/2 of 3.*Retrying/);
 assert.equal(cache.clamp(2),0);
 clock.next();await finish('b');
 assert.equal(cache.clamp(2),2);
 assert.match(counter.textContent,/✓ 3\/3/);
});

test('favorites persist, reject invalid identifiers, and follow storage changes',()=>{
 const {ui,storage,handlers}=viewerUIContext('["mslp","mslp","bad/id",null]');
 assert.deepEqual(Array.from(ui.favorites.list()),['mslp']);
 ui.favorites.toggle('temp_2m');ui.favorites.toggle('bad/id');
 assert.deepEqual(JSON.parse(storage.get('wx_favorite_products')),['mslp','temp_2m']);
 ui.favorites.toggle('mslp');assert.equal(ui.favorites.has('mslp'),false);
 storage.set('wx_favorite_products','["reflectivity"]');handlers.storage({key:'wx_favorite_products'});
 assert.deepEqual(Array.from(ui.favorites.list()),['reflectivity']);
 assert.deepEqual(Array.from(viewerUIContext('invalid JSON').ui.favorites.list()),[]);
});

test('run labels distinguish completeness, progress and age in plain language',()=>{
 const {ui}=viewerUIContext();
 assert.equal(ui.runStatus({is_complete:true}),'Complete');
 assert.equal(ui.runStatus({completed_fxx:[0,1]}),'Updating');
 assert.equal(ui.runStatus({completed_fxx:[]}),'Waiting');
 assert.equal(ui.runStatus({is_complete:true},true),'Older · Complete');
});

test('reference-layer refreshes retain the viewport unless fitting is requested',()=>{
 let fits=0;
 const ctx=vm.createContext({state:{parameter:'mslp'},window:{},
  leafletMap:{getZoom:()=>8,setMaxBounds(){},setMinZoom(){}},baseTileLayer:null,labelTileLayer:null,
  defaultMinZoom:0,REFERENCE_COUNTY_ZOOM_THRESHOLD:5,
  updateSatelliteViewport:()=>fits++,updateModelViewport:()=>fits++,resetModelBackgroundWash(){},resetSatelliteBackgroundWash(){},
  clearSatellitePaneClip(){},updateModelCityLayerVisibility(){},updateModelDetailLayerVisibility(){},updateModelFrame(){},setLayerVisible(){}});
 const app=source('web/static/js/app.js'),start=app.indexOf('function setReferenceOverlayMode(');
 vm.runInContext(app.slice(start,app.indexOf('\nfunction setSatelliteBasemapMode(',start)),ctx);
 vm.runInContext("setReferenceOverlayMode('models');setReferenceOverlayMode('satellite');",ctx);
 assert.equal(fits,0);
 vm.runInContext("setReferenceOverlayMode('models',{fitViewport:true});",ctx);
 assert.equal(fits,1);
});

test('grid probes preserve wind, category and provenance and never estimate wind from pixels',async()=>{
 const {ctx,ui}=viewerUIContext();
 ctx.URLSearchParams=URLSearchParams;
 const point=(param)=>ui.modelPoint('', 'hrrr','2026121602',1,param,41,-96);
 ctx.fetch=async()=>({ok:true,json:async()=>({value:6.009,unit:'mph',source:'grib',direction_deg:152})});
 assert.equal((await point('wind_speed')).summary,'6.0 mph · from 152°');
 ctx.fetch=async()=>({ok:true,json:async()=>({source:'grib',text:'Snow · 30–35 dBZ'})});
 assert.equal((await point('precip_type')).value,'Snow · 30–35 dBZ');
 const urls=[];
 ctx.fetch=async url=>{
   urls.push(url);
   return url.includes('estimate=1')?{ok:true,json:async()=>({value:22,unit:'°F',source:'webp'})}:
     {ok:false,status:404,json:async()=>({detail:'GRIB file not found'})};
 };
 assert.equal(await point('wind_speed'),null);
 assert.equal(urls.length,1);
 assert.equal((await point('temp_2m')).value,'≈22.0 °F');
 assert.equal(urls.length,2);
 assert.equal(ui.modelNote('gfs','precip',9),'Precipitation over 3 h');
 assert.match(ui.modelNote('gfs','kuchera_6hr',123),/Estimated snow fraction.*500 mb/);
 assert.match(ui.modelNote('ecmwf','snow_10to1_12hr',360),/snowfall water equivalent × 10/);
 assert.match(ui.modelNote('eps','eps_snow_24h_6in',360),/10:1/);
 assert.equal(ui.modelNote('aifs','precip',360),'Run total · 360 h');
 assert.equal(ui.modelNote('ecmwf','precip',9),'Run total · 9 h');
 assert.equal(ui.modelNote('hrrr','precip_12h',3),'3 h');
});

test('only the four AIGFS snow estimates carry experimental labels', () => {
 const {ui} = viewerUIContext();
 const mobile = mobileContext();
 mobile.window.ViewerUI = ui;
 for (const id of ['kuchera_6hr','kuchera_12hr','snow_10to1_6hr','snow_10to1_12hr']) {
  const label = ui.experimentalSnowLabel('aigfs',id);
  assert.match(label,/Experimental/);
  assert.match(ui.modelNote('aigfs',id,384),/Freezing/);
  assert.equal(vm.runInContext(`S.model='aigfs';paramLabel('${id}')`,mobile),label);
  for (const model of ['aifs','gfs','ecmwf']) {
   assert.equal(ui.experimentalSnowLabel(model,id),'');
   assert.doesNotMatch(vm.runInContext(`S.model='${model}';paramLabel('${id}')`,mobile),/Experimental/);
  }
 }
 assert.equal(ui.experimentalSnowLabel('aigfs','precip_6h'),'');
});

test('visible snow probes recover from a busy decoder without retrying warmups',async()=>{
 const {ctx,ui}=viewerUIContext();
 ctx.URLSearchParams=URLSearchParams;
 const args=['','nbm','2026121518',12,'snow_ratio',41,-96];
 let calls=0;
 ctx.fetch=async()=> ++calls===2 ? {ok:true,json:async()=>({value:14.5,unit:':1',source:'grib'})} : {ok:false,status:503};
 assert.equal((await ui.modelPoint(...args)).value,'14.5:1');
 assert.equal(calls,2);
 assert.equal(await ui.modelPoint(...args,undefined,true),null);
 assert.equal(calls,3);
 assert.equal(await ui.modelPoint(...args,{aborted:true}),null);
 assert.equal(calls,4);
});

function radarBufferContext() {
 const layers = new Set();
 const mapListeners = new Map();
 const leafletMap = {
  _animatingZoom: false,
  hasLayer: (l) => layers.has(l),
  removeLayer: (l) => layers.delete(l),
  once(type, fn) {
   if (!mapListeners.has(type)) mapListeners.set(type, new Set());
   mapListeners.get(type).add(fn);
  },
  off(type, fn) { mapListeners.get(type)?.delete(fn); },
  triggerZoomEnd() {
   leafletMap._animatingZoom = false;
   const fns = [...(mapListeners.get('zoomend') || [])];
   mapListeners.get('zoomend')?.clear();
   for (const fn of fns) fn();
  },
 };
 const makeImg = (url) => {
  const listeners = { load: new Set(), error: new Set() };
  let decodeResolve = null;
  const img = {
   src: url,
   complete: false,
   naturalWidth: 0,
   style: { transition: '', visibility: '' },
   addEventListener(type, fn) { listeners[type]?.add(fn); },
   removeEventListener(type, fn) { listeners[type]?.delete(fn); },
   decode() {
    return new Promise((resolve) => { decodeResolve = resolve; });
   },
   triggerLoad() {
    this.complete = true;
    this.naturalWidth = 512;
    for (const fn of [...listeners.load]) fn();
   },
   triggerError() {
    this.complete = true;
    this.naturalWidth = 0;
    for (const fn of [...listeners.error]) fn();
   },
   finishDecode() {
    if (decodeResolve) { const r = decodeResolve; decodeResolve = null; r(); }
   },
   listenerCount(type) { return listeners[type]?.size || 0; },
  };
  return img;
 };
 const L = {
  imageOverlay(url, bounds, options = {}) {
   const img = makeImg(url);
   const layer = {
    _url: url,
    _bounds: bounds,
    setBoundsCount: 0,
    options: { ...options },
    _img: img,
    addTo(map) { layers.add(layer); return layer; },
    setOpacity(op) { layer.options.opacity = op; },
    setBounds(b) { layer.setBoundsCount += 1; layer._bounds = b; },
    setUrl(u) {
     layer._url = u;
     const nextListeners = { load: img.listenerCount('load'), error: img.listenerCount('error') };
     img.src = u;
     img.complete = false;
     img.naturalWidth = 0;
     void nextListeners;
    },
    getElement() { return img; },
   };
   return layer;
  },
 };
 const state = { radarOverlayLayer: null };
 const ctx = vm.createContext({ L, leafletMap, state });
 const app = source('web/static/js/app.js');
 const start = app.indexOf('function createOverlayBuffer(');
 const end = app.indexOf('\nfunction clearHomeRadarLayers(', start);
 vm.runInContext(app.slice(start, end), ctx);
 const buf = vm.runInContext("createOverlayBuffer('radarOverlayLayer', { opacity: 1.0, className: 'radar-overlay' })", ctx);
 return { ctx, buf, state, layers, leafletMap };
}

test('desktop radar double-buffer renders first frame synchronously', () => {
 const { ctx, buf, state, layers } = radarBufferContext();
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f1.png', [[0, 0], [1, 1]]);
 assert.ok(buf.front);
 assert.equal(buf.back, null);
 assert.equal(state.radarOverlayLayer, buf.front);
 assert.equal(layers.size, 1);
 assert.equal(buf.front.options.opacity, 1.0);
 assert.equal(buf.front.getElement().style.visibility, '');
});

test('desktop radar double-buffer loads and decodes next frame hidden, then swaps atomically', async () => {
 const { ctx, buf, state, layers } = radarBufferContext();
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f1.png', [[0, 0], [1, 1]]);
 const firstLayer = buf.front;

 ctx.updateBufferedOverlay(buf, '/rendered/radar/f2.png', [[0, 0], [1, 1]]);
 const backLayer = buf.back;
 assert.ok(backLayer);
 assert.equal(layers.size, 2);
 // While loading & decoding, front remains visible and back remains hidden
 assert.equal(buf.front, firstLayer);
 assert.equal(firstLayer.options.opacity, 1.0);
 assert.equal(firstLayer.getElement().style.transition, '');
 assert.equal(backLayer.options.opacity, 0);
 assert.equal(backLayer.getElement().style.transition, '');
 assert.equal(backLayer.getElement().style.visibility, 'hidden');

 backLayer.getElement().triggerLoad();
 // Still waiting on decode() — front must stay visible until decode finishes
 assert.equal(buf.front, firstLayer);
 assert.equal(backLayer.options.opacity, 0);

 backLayer.getElement().finishDecode();
 await buf.pendingPromise;
 assert.equal(buf.front, backLayer);
 assert.equal(buf.back, firstLayer);
 assert.equal(state.radarOverlayLayer, backLayer);
 assert.equal(backLayer.options.opacity, 1.0);
 assert.equal(backLayer.getElement().style.transition, '');
 assert.equal(backLayer.getElement().style.visibility, '');
 assert.equal(firstLayer.options.opacity, 0);
 assert.equal(firstLayer.getElement().style.transition, '');
 assert.equal(firstLayer.getElement().style.visibility, 'hidden');
});

test('desktop radar double-buffer ignores superseded frame loads', async () => {
 const { ctx, buf, state } = radarBufferContext();
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f1.png', [[0, 0], [1, 1]]);
 const firstLayer = buf.front;

 ctx.updateBufferedOverlay(buf, '/rendered/radar/f2.png', [[0, 0], [1, 1]]);
 const backImg = buf.back.getElement();
 // Before f2 finishes loading, user scrubs to f3
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f3.png', [[0, 0], [1, 1]]);
 assert.equal(buf.front, firstLayer);
 assert.equal(buf.back._url, '/rendered/radar/f3.png');

 backImg.triggerLoad();
 backImg.finishDecode();
 await buf.pendingPromise;
 assert.equal(buf.front._url, '/rendered/radar/f3.png');
 assert.equal(state.radarOverlayLayer._url, '/rendered/radar/f3.png');
});

test('desktop radar double-buffer keeps front visible if next frame fails to load', async () => {
 const { ctx, buf, state } = radarBufferContext();
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f1.png', [[0, 0], [1, 1]]);
 const firstLayer = buf.front;

 ctx.updateBufferedOverlay(buf, '/rendered/radar/f2.png', [[0, 0], [1, 1]]);
 const pending = buf.pendingPromise;
 buf.back.getElement().triggerError();
 await pending;

 assert.equal(buf.front, firstLayer);
 assert.equal(state.radarOverlayLayer, firstLayer);
 assert.equal(firstLayer.options.opacity, 1.0);
 assert.equal(buf.back.options.opacity, 0);
 assert.equal(buf.pendingPromise, null);
});

test('desktop radar clearOverlayBuffer removes both front and back layers', () => {
 const { ctx, buf, state, layers } = radarBufferContext();
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f1.png', [[0, 0], [1, 1]]);
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f2.png', [[0, 0], [1, 1]]);
 assert.equal(layers.size, 2);

 ctx.clearOverlayBuffer(buf);
 assert.equal(layers.size, 0);
 assert.equal(buf.front, null);
 assert.equal(buf.back, null);
 assert.equal(buf.pendingPromise, null);
 assert.equal(state.radarOverlayLayer, null);
});

test('desktop radar double-buffer skips setBounds on matching bounds and defers mid-zoom resets', async () => {
 const { ctx, buf, state, layers, leafletMap } = radarBufferContext();
 const bounds = [[30, -95], [35, -90]];
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f1.png', bounds);

 // Initial second frame creates back layer
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f2.png', bounds);
 buf.back.getElement().triggerLoad();
 buf.back.getElement().finishDecode();
 await buf.pendingPromise;

 // Subsequent swaps with equal bounds while zooming reuse back layer WITHOUT calling setBounds()
 leafletMap._animatingZoom = true;
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f3.png', [[30, -95], [35, -90]]);
 buf.back.getElement().triggerLoad();
 buf.back.getElement().finishDecode();
 await buf.pendingPromise;
 assert.equal(state.radarOverlayLayer._url, '/rendered/radar/f3.png');
 assert.equal(buf.front.setBoundsCount, 0);
 assert.equal(buf.back.setBoundsCount, 0);

 // Clear buffer so creating a brand-new back layer is needed during zoom
 leafletMap._animatingZoom = false;
 ctx.clearOverlayBuffer(buf);
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f1.png', bounds);
 leafletMap._animatingZoom = true;
 ctx.updateBufferedOverlay(buf, '/rendered/radar/f2.png', bounds);
 // Deferred until zoomend: only front layer exists mid-zoom
 assert.equal(layers.size, 1);
 assert.equal(buf.back, null);

 leafletMap.triggerZoomEnd();
 assert.equal(layers.size, 2);
 assert.ok(buf.back);
 buf.back.getElement().triggerLoad();
 buf.back.getElement().finishDecode();
 await buf.pendingPromise;
 assert.equal(state.radarOverlayLayer._url, '/rendered/radar/f2.png');
});

test('desktop selectRadarSite dispatches frame, tilt, and pan loads without awaiting tilts', () => {
 const appSource = source('web/static/js/app.js');
 const match = appSource.match(/function selectRadarSite\(siteId\) \{[\s\S]*?^\}/m);
 assert.ok(match, 'selectRadarSite function should exist in app.js');

 const events = [];
 const selectEl = { value: 'KOAX' };
 const state = { dataSource: 'radar', radarSite: 'KOAX', radarTilt: 1.5 };
 let releaseTilts;
 const tiltsGate = new Promise((resolve) => { releaseTilts = resolve; });

 const ctx = vm.createContext({
  state,
  document: { getElementById: (id) => (id === 'radarSiteSelect' ? selectEl : null) },
  persistRadarSite(site) { events.push(`persist:${site}`); },
  switchDataSource(src) {
   events.push(`switch:${src}:${state.radarSite}`);
   state.dataSource = src;
  },
  pause() { events.push('pause'); },
  clearRadarLayers() { events.push('clear'); },
  syncShareableDesktopUrl() { events.push('syncUrl'); },
  loadRadarData() { events.push('loadRadarData'); return Promise.resolve(); },
  loadRadarTilts() { events.push('loadRadarTilts'); return tiltsGate; },
  flyToRadarSite(site) { events.push(`fly:${site}`); return Promise.resolve(); },
  updateMapInfoForRadar() { events.push('updateMapInfo'); },
 });

 vm.runInContext(match[0], ctx);

 // Already in radar view: loadRadarData starts synchronously alongside loadRadarTilts and flyToRadarSite
 ctx.selectRadarSite('KSHV');
 assert.equal(state.radarSite, 'KSHV');
 assert.equal(state.radarTilt, 0.5);
 assert.equal(selectEl.value, 'KSHV');
 assert.ok(events.includes('loadRadarData'), 'loadRadarData must start immediately without awaiting tilts');
 assert.ok(events.includes('loadRadarTilts'));
 assert.ok(events.includes('fly:KSHV'));
 releaseTilts();

 // Switching from home view: sets target site BEFORE switchDataSource so only the target site loads
 events.length = 0;
 state.dataSource = 'home';
 ctx.selectRadarSite('KCLE');
 assert.deepEqual(events.slice(0, 3), ['persist:KCLE', 'switch:radar:KCLE', 'syncUrl']);
});

test('desktop topbar #refreshPageBtn stays visible on Forecast tab and reloads cleanly', () => {
 const html = source('web/static/index.html');
 assert.match(html, /class="topbar-right"[\s\S]*id="refreshPageBtn"/, 'refreshPageBtn should live inside .topbar-right');
 const forecastCss = source('web/static/css/forecast-page.css');
 assert.ok(!forecastCss.includes('#refreshPageBtn'), 'forecast-page.css must not hide #refreshPageBtn');

 const appSource = source('web/static/js/app.js');
 const match = appSource.match(/function refreshCurrentPage\([\s\S]*?^\}/m);
 assert.ok(match, 'refreshCurrentPage function should exist in app.js');

 const events = [];
 const classes = new Set();
 let fcOn = false;
 const btn = { classList: { add: (c) => classes.add(c) } };
 const ctx = vm.createContext({
  document: { documentElement: { classList: { contains: (c) => c === 'fc-on' && fcOn } } },
  window: { location: { reload: () => events.push('reload') } },
  syncShareableDesktopUrl: () => events.push('syncUrl'),
 });
 vm.runInContext(match[0], ctx);

 ctx.refreshCurrentPage(btn);
 assert.equal(classes.has('is-refreshing'), true);
 assert.deepEqual(events, ['syncUrl', 'reload']);

 events.length = 0;
 fcOn = true;
 ctx.refreshCurrentPage(btn);
 assert.deepEqual(events, ['reload']);
});

/** Exercise the forecast page's pure hour selection and merging helpers. */
function hourlyHelpers() {
 const js = source('web/static/js/forecast-page.js');
 const ctx = vm.createContext({tOf: Date.parse,num: Number.isFinite});
 vm.runInContext(js.slice(js.indexOf('  const HOUR_MS ='),js.indexOf('  async function renderHours()')),ctx);
 return ctx;
}

test('forecast: pick the newest run covering all 24 future hours, or best partial coverage',()=>{
 const {selectHourlyRun} = hourlyHelpers();
 const start = Date.parse('2026-12-14T20:00Z');
 const run = (hour,last) => ({
  run_id:'20261214'+hour,init_time:'2026-12-14T'+hour+':00Z',
  completed_fxx:Array.from({length:last+1},(_,i)=>i),
 });
 const latest = run(19,18), extended = run(18,48), earlier = run(12,48);
 assert.equal(selectHourlyRun([latest,earlier,extended],start),extended);
 assert.equal(selectHourlyRun([run(18,6),latest],start),latest);
 assert.equal(selectHourlyRun([run('06',48),run(21,48)],start),null);
});

test('forecast: preserve Mac hours and fill missing timestamps without differencing precipitation',()=>{
 const {cityHours} = hourlyHelpers();
 const start = Date.parse('2026-12-14T20:00Z');
 const published = {run:'2026121419',rows:[
  {valid:'2026-12-14T20:00Z',t:12,p:0},
  {valid:'2026-12-14T21:00Z',t:39.4,p:.12},
  {valid:'2026-12-14T23:00Z',t:34,p:null},
 ]};
 const point = {run_id:'2026121418',init_time:'2026-12-14T18:00Z',precip_hourly:true,
  series:{temp_2m:[[3,40],[4,37.61],[5,35],[6,33],[26,42],[27,45]],precip:[[3,.1],[4,.04],[5,0],[6,-.01]]}};
 const rows = cityHours(start,published,point);
 assert.deepEqual(Array.from(rows,r=>[(r.time-start)/3600000,r.t,r.p,r.run]),[
  [1,39.4,.12,published.run],[2,37.6,.04,point.run_id],[3,34,null,published.run],
  [4,33,0,point.run_id],[24,42,null,point.run_id],
 ]);
 assert.equal(cityHours(start,published,null).length,2);
 assert.equal(cityHours(start,null,{...point,precip_hourly:false})[0].p,null);
});

/** Exercise comparison timing independently of Leaflet and the live API. */
function comparisonHelpers() {
 const js = source('web/static/js/viewer-tools.js');
 const ctx = vm.createContext({});
 vm.runInContext(js.slice(js.indexOf('  const compareHour ='),js.indexOf('  function comparisonScale(')),ctx);
 return ctx;
}

test('comparison aligns UTC times across cycles and omits truncated accumulation periods',()=>{
 const {matchFrames,rainWindow} = comparisonHelpers();
 const pair = [{init_time:'2026-12-14T18:00Z'},{init_time:'2026-12-14T12:00Z'}];
 const frames = matchFrames(pair,[[0,1,3,6,12,'01_15min'],[6,7,12,18]],6);
 assert.deepEqual(Array.from(frames,f=>[new Date(f.time).toISOString(),...f.hours]),[
  ['2026-12-15T00:00:00.000Z',6,12],['2026-12-15T06:00:00.000Z',12,18],
 ]);
 assert.equal(matchFrames(pair,[[3],[3]]).length,0);
 assert.equal(rainWindow('hrrr',12),1);
 assert.equal(rainWindow('rrfs',12),1);
 assert.equal(rainWindow('gfs',12),6);
 assert.equal(rainWindow('gfs',13),1);
 assert.equal(rainWindow('ecmwf',24),24);
});

test('comparison prefers a common cycle and skips incompatible palettes and empty runs',()=>{
 const {comparisonRuns} = comparisonHelpers();
 const now = Date.parse('2026-12-14T21:00Z');
 const run = (hour,last=48) => ({
  run_id:'20261214'+hour,init_time:'2026-12-14T'+hour+':00Z',palette_version:3,
  completed_fxx:Array.from({length:last+1},(_,i)=>i),
 });
 const shared=run(18), latest=run(20,18), empty=run(21,-1), global=run(12);
 assert.equal(comparisonRuns([[latest,shared,empty],[shared,empty]],now)[0][0],shared);
 assert.equal(comparisonRuns([[latest],[global]],now)[0][1],global);
 assert.equal(comparisonRuns([[latest],[{...global,palette_version:2}]],now).length,0);
});

test('four model comparison intersects product frames, palettes and full snow windows',()=>{
 const {sharedProducts,comparisonRuns} = comparisonHelpers();
 const runs = ['18','12','06','00'].map((hour,i)=>({
  run_id:'20261214'+hour,init_time:'2026-12-14T'+hour+':00Z',palette_version:7,
  completed_fxx:[0,6,12,15,18].map(h=>h+i*6),
 }));
 const candidates = comparisonRuns(runs.map(r=>[r]),Date.parse('2026-12-14T20:00Z'));
 assert.equal(candidates.length,1);
 const data = runs.map(({completed_fxx})=>({
  images:{temp_2m:completed_fxx,kuchera_12hr:completed_fxx,reflectivity:completed_fxx},
  vectors:{},
 }));
 delete data[3].images.reflectivity;
 data[3].images.kuchera_12hr=[24,30,36];
 const fields = sharedProducts(runs,data,{});
 assert.deepEqual([...fields.keys()],['temp_2m','kuchera_12hr']);
 assert.deepEqual(Array.from(fields.get('kuchera_12hr').frames,frame=>[...frame.hours]),
  [[12,18,24,30],[18,24,30,36]]);
 assert.equal(sharedProducts(runs.slice(0,3),data.slice(0,3),{}).has('reflectivity'),true);
 data[2].vectors._legacy_snow=true;
 data[1].vectors._palette_versions={temp_2m:6};
 assert.equal(sharedProducts(runs,data,{}).size,0);
 data[3].images.kuchera_12hr=[24];
 data[2].vectors._legacy_snow=false;
 assert.equal(sharedProducts(runs,data,{}).size,0);
});

test('model legend bands have equal widths and ticks follow real thresholds', () => {
 const {ui} = viewerUIContext();
 const scale = {discrete:true, bounds:[0.01,0.05,0.10,1,3]};
 assert.equal(ui.legendPosition(scale, 0.1), .5);
 assert.equal(ui.legendPosition(scale, 3), 1);
 assert.equal(ui.legendPosition({discrete:false,vmin:-10,vmax:30}, 0), .25);
 const bands = [];
 ui.paintLegendBands({fillRect(x, y, width) { bands.push([x, width]); }}, {width:101, height:10}, ['a','b','c','d']);
 assert.deepEqual(bands, [[0,25],[25,26],[51,25],[76,25]]);
});
