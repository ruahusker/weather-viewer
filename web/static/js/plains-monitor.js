'use strict';

(() => {
  const phases = {
    waiting: 'Waiting for observations', complete: 'Cycle complete', loading: 'Loading networks',
    observations: 'Collecting observations', forecast: 'Making the forecast', render: 'Rendering maps',
    check: 'Checking all frames', failed: 'Run failed', timeout: 'Run timed out',
    missed: 'Missed this cycle', offline: 'No publisher heartbeat'
  };
  const steps = {
    training: 'Training', cooling: 'Cooling down', quiet: 'No recent progress', trained: 'Training complete',
    calibration: 'Calibrating', selection: 'Selecting inputs', testing: 'Verifying', evaluated: 'Evaluation complete'
  };
  const active = new Set(['loading', 'observations', 'forecast', 'render', 'check']);
  const failed = new Set(['offline', 'timeout', 'failed', 'missed']);
  const find = id => document.getElementById(id);
  const put = (id, text) => {
    if (find(id).textContent !== text) find(id).textContent = text;
  };
  const clock = seconds => new Date(1000 * seconds).toISOString().slice(11, 16) + 'Z';
  const runName = stamp => stamp.slice(-2) + 'Z';
  const number = n => n.toLocaleString('en-US');
  const duration = s => Math.floor(s / 60) + 'm ' + String(s % 60).padStart(2, '0') + 's';
  const percent = ratio => (ratio * 100).toFixed(1) + '%';

  /** Mount once, outside the model grid so its ordinary cards keep their spacing. */
  function mount() {
    const section = document.createElement('section');
    section.id = 'plains-status';
    section.className = 'card';
    section.setAttribute('aria-label', 'FART operations');
    section.innerHTML = `
      <div class="pm-current">
        <div class="pm-row"><h2 title="Forecasts from Atmospheric Reports and Trends">FART</h2><span id="pm-edition" class="badge badge-complete"></span></div>
        <strong id="pm-latest"></strong>
        <div class="pm-muted" id="pm-coverage"></div>
        <div class="pm-muted" id="pm-retention"></div>
        <div class="pm-links"><a href="/wx/?view=models&amp;model=plains&amp;param=temp_2m">Forecast ↗</a>
          <a href="/static/plains.html">Data &amp; skill ↗</a></div>
        <a id="pm-live-echo" hidden></a>
        <div class="pm-sub" id="pm-release" hidden>
          <h3>Forecast version</h3>
          <div id="pm-live-version"></div>
          <div id="pm-candidate" class="pm-muted"></div>
        </div>
      </div>
      <div class="pm-cycle">
        <h3>Hourly forecast</h3>
        <strong id="pm-stage" role="status"></strong>
        <div class="pm-muted" id="pm-next"></div>
        <a id="pm-view-update" hidden></a>
        <div id="pm-feedback"></div>
        <div class="pm-sub" id="pm-daily" hidden>
          <h3>Daily Mac learning</h3>
          <div id="pm-adaptation"></div>
          <div id="pm-history" class="pm-muted"></div>
        </div>
      </div>
      <div class="pm-obs">
        <h3>Latest observations</h3>
        <div id="pm-land"></div>
        <div id="pm-pressure"></div>
        <div id="pm-radar"></div>
        <div id="pm-wind"></div>
        <div class="pm-muted" id="pm-space"></div>
        <div class="pm-sub" id="pm-verification" hidden>
          <h3>Mac verification</h3>
          <div id="pm-checks"></div>
        </div>
      </div>
      <div class="pm-fit" id="pm-fit" hidden>
        <div class="pm-row"><h3 id="pm-training">Network training</h3><span id="pm-percent"></span></div>
        <div id="pm-extended" hidden>
          <div id="pm-extended-label"></div>
          <div id="pm-extended-jobs"></div>
        </div>
        <div id="pm-echo-fit" hidden>
          <div id="pm-echo-label"></div>
          <div id="pm-echo-bars"></div>
        </div>
        <div id="pm-special" hidden>
          <div id="pm-special-steps"></div>
          <div id="pm-current-fits"></div>
          <details id="pm-extra"><summary id="pm-extra-label"></summary><div id="pm-extra-jobs"></div></details>
        </div>
        <div id="pm-steps"></div>
        <div id="pm-jobs"></div>
        <a id="pm-training-help" href="/static/plains.html#trainingGuide" hidden>What the training bars mean ↗</a>
      </div>`;
    find('section-models').append(section);
    if (location.hash === '#plains-status') {
      requestAnimationFrame(() => section.scrollIntoView({block: 'center'}));
    }
  }

  /** Avoid replacing the progress bars on every dashboard refresh. */
  function bars(id, members) {
    const jobs = find(id);
    const key = JSON.stringify(members);
    if (jobs.dataset.jobs === key) return;
    jobs.dataset.jobs = key;
    const rows = members.map(member => {
      const row = document.createElement('div');
      row.className = 'pm-member';
      const label = document.createElement('span');
      const bar = document.createElement('progress');
      const value = document.createElement('span');
      const phase = ({queued: 'Queued', training: member.device || 'Training', complete: 'Done',
        quiet: 'Quiet', collecting: 'Scans', cooling: 'Cooling', stopped: 'Stopped', planned: 'Planned'})[member.status] || '';
      const note = document.createElement('small');
      note.textContent = phase;
      row.dataset.phase = member.status;
      label.textContent = member.name;
      bar.max = member.total;
      bar.value = member.step;
      const unit = member.unit || 'training steps';
      bar.setAttribute('aria-label', member.name + ' ' + unit + ' · ' + phase);
      value.textContent = percent(member.step / member.total);
      row.title = phase + ' · ' + number(member.step) + ' of ' + number(member.total) + ' ' + unit +
        (member.updated ? ' · ' + clock(member.updated) : '');
      row.append(label, bar, note, value);
      return row;
    });
    jobs.replaceChildren(...rows);
  }

  /** Verification uses observations. Its counts do not change the training denominator. */
  function verification(job, latest) {
    const checks = job?.checks || [];
    find('pm-verification').hidden = !checks.length;
    const labels = {checking: 'Checking', checked: 'Checked', held: 'Held back', passed: 'Passed', quiet: 'Last report'};
    const list = find('pm-checks');
    const key = JSON.stringify(checks);
    if (list.dataset.key !== key) {
      list.dataset.key = key;
      list.replaceChildren(...checks.map(item => {
        const row = document.createElement('div');
        const count = item.total ? ' · ' + number(item.step) + ' / ' + number(item.total) + ' ' + (item.unit || 'scans')
          : item.pairs ? ' · ' + number(item.pairs) + ' pairs' : '';
        const name = item.name === 'Radar detail' ? 'First radar detail trial' : item.name;
        row.textContent = name + ' · ' + labels[item.status] + count;
        row.dataset.phase = item.status;
        row.title = new Date(item.updated * 1000).toUTCString() +
          (item.total && !item.unit ? ' · Observation windows processed, including incomplete scans.' : '');
        return row;
      }));
    }
    find('pm-release').hidden = !latest?.version;
    put('pm-live-version', latest?.version ? latest.version + ' · Live' : '');
    put('pm-candidate', job?.candidate && job.candidate !== latest?.version ? job.candidate + ' · Packaged' : '');
    find('pm-daily').hidden = latest?.domain !== 'conus';
    const daily = latest?.daily_adopted;
    const early = (latest?.issues || 0) < 168;
    put('pm-adaptation', daily == null ? early ? 'Collecting forecast history' : 'No fit reported for this run'
      : daily ? number(daily) + ' corrections accepted' : 'Checked · No new corrections');
    put('pm-history', daily == null && early ? 'Needs 10 days of data plus 4 days for testing' : 'Checked against later observations');
  }

  /** Keep main-network steps, specialist fits and verification distinct. */
  function fit(job, latest) {
    verification(job, latest);
    find('pm-fit').hidden = !job;
    find('plains-status').classList.toggle('pm-no-fit', !job);
    if (!job) return;
    find('pm-training-help').hidden = job.domain !== 'conus';
    put('pm-training', job.domain === 'conus' ? 'Mac training · Lower 48' : job.host === 'Mac' ? 'Mac training' : 'Network training');
    const specialists = job.specialists || [];
    const unfinished = specialists.filter(item => item.status !== 'complete');
    const completed = specialists.filter(item => item.status === 'complete');
    const top = unfinished[0] || completed[0];
    find('pm-special').hidden = !top;
    if (top) {
      const device = top.device ? ' · ' + top.device : '';
      const state = {complete: 'Done', training: 'Training', quiet: 'Last report', stopped: 'Stopped', cooling: 'Cooling'};
      put('pm-special-steps', top.name + ' · ' + state[top.status] + (['complete','training'].includes(top.status) ? device : '') +
        ' · ' + number(top.step) + ' / ' + number(top.total) + ' steps');
      bars('pm-current-fits', unfinished);
      find('pm-extra').hidden = !completed.length;
      put('pm-extra-label', number(completed.length) + ' specialist ' + (completed.length === 1 ? 'fit' : 'fits') + ' completed');
      bars('pm-extra-jobs', completed);
    }
    const last = Math.max(0, ...job.members.map(item => item.updated || 0));
    const status = job.stage === 'quiet' && last ? 'Last update ' + clock(last)
      : !latest?.preview && job.stage === 'evaluated' ? 'Evaluated' : steps[job.stage];
    const running = job.members.find(item => item.status === 'training' && item.device);
    const device = running ? ' on ' + running.device : '';
    const mainDone = job.total && job.step === job.total;
    const radar = job.radar_growth;
    const rows = [];
    find('pm-echo-fit').hidden = !radar;
    if (radar) {
      if (radar.total) {
        rows.push({name: 'Radar data', unit: 'dates checked', step: radar.scanned, total: radar.total,
          updated: radar.updated, status: radar.status});
      }
      if (radar.network) rows.push(radar.network);
      if (radar.regular) rows.push(radar.regular);
      if (radar.extra_sites) rows.push(radar.extra_sites);
      if (radar.test_sites) rows.push(radar.test_sites);
      if (radar.expanded) rows.push(radar.expanded);
      if (radar.scans) rows.push(radar.scans);
      if (radar.pilot) rows.push(radar.pilot);
      if (radar.background) rows.push(radar.background);
      if (radar.motion) rows.push(radar.motion);
      if (radar.additional) rows.push(radar.additional);
      put('pm-echo-label', '12-hour echo growth and decay' +
        (radar.total ? ' · ' + number(radar.matched) + ' matched cases' : '') +
        (radar.scans ? ' · ' + number(radar.scans.usable) + ' satellite pairs' : ''));
      bars('pm-echo-bars', rows);
    }
    const extended = job.extension || [];
    find('pm-extended').hidden = !extended.length;
    if (extended.length) {
      const at = extended.reduce((sum, row) => sum + row.step, 0);
      const end = extended.reduce((sum, row) => sum + row.total, 0);
      const executing = extended.find(item => item.status === 'training');
      put('pm-extended-label', '84-hour extension' + (executing?.device ? ' · ' + executing.device : '') +
        ' · ' + number(at) + ' / ' + number(end) + ' steps');
      bars('pm-extended-jobs', extended);
    }
    // The completed extension has its own total. Show which job is active here.
    const jobs = [...rows, ...extended, ...specialists];
    const focus = jobs.find(item => item.status === 'training') ||
      jobs.find(item => item.status === 'collecting');
    const main = job.total && !mainDone ? 'Main · ' + percent(job.step / job.total) : '';
    put('pm-percent', focus?.total ? focus.name + ' · ' + percent(focus.step / focus.total) : main);
    put('pm-steps', !job.members.length ? '' : (top && mainDone ? 'Main networks' : status + device) +
      ' · ' + number(job.step) + (job.total && (!mainDone || !top) ? ' / ' + number(job.total) : '') +
      ' steps' + (top && mainDone ? ' · 100%' : ''));
    bars('pm-jobs', job.members);
  }

  /** Keep the last complete forecast and the growing run separately accessible. */
  function update(data) {
    const m = data?.plains;
    if (!m || !find('section-models')) return;
    if (!find('plains-status')) mount();
    const busy = active.has(m.phase);
    const warning = failed.has(m.phase) || m.stale;
    const latest = m.latest;
    const stage = phases[m.phase] || 'Checking publisher';
    const badge = find('badge-plains');
    if (badge) {
      find('card-plains').querySelector('.model-name').textContent = 'FART';
      badge.className = 'badge badge-' + (warning ? 'stale' : busy ? 'processing' : latest ? 'complete' : 'idle');
      badge.textContent = m.stale ? 'STALE' : failed.has(m.phase) ? m.phase.toUpperCase() :
        busy ? 'PROCESSING' : latest ? 'COMPLETE' : 'WAITING';
      const n = busy ? m.frames : latest?.frames || 0;
      const count = busy ? m.expected : latest?.frames;
      const last = 'F' + String((count || 1) - 1).padStart(3, '0');
      const run = busy ? m.run : latest?.run;
      put('run-plains', run ? (busy ? 'Run: ' : 'Last: ') + formatRunId(run) : 'Awaiting first run');
      find('prog-plains').style.width = (100 * n / (count || 1)) + '%';
      put('progtxt-plains', busy ? (n ? n + ' / ' + count + ' frames' : stage) : latest ? last + ' / ' + last : '—');
    }
    put('pm-edition', latest?.preview ? 'Preview' : 'Experimental');
    put('pm-latest', latest ? runName(latest.run) + ' run · published ' + clock(latest.published) : 'Awaiting first run');
    put('pm-coverage', latest ? latest.frames + ' frames · ' + latest.layers + ' layers' + (latest.domain === 'conus' ? ' · 3 km' : '') : 'Awaiting coverage');
    // A run can have an observed F00 for several minutes before its forecast is ready.
    const echo = m.updating_echo || latest?.echo;
    const radarLink = find('pm-live-echo');
    radarLink.hidden = !/^\d{10}$/.test(echo?.run);
    if (radarLink.hidden) {
      radarLink.removeAttribute('href');
    } else {
      radarLink.href = '/wx/?view=models&model=plains&param=reflectivity&run=' + echo.run + '&fxx=1';
      const method = echo.continental ? 'Continental echoes' : echo.tracking ? 'Storm tracking' : 'Echo growth';
      put('pm-live-echo', runName(echo.run) + ' radar · ' + method + ' · F01 ↗');
    }
    const keep = m.retention;
    const retention = find('pm-retention');
    retention.hidden = !keep;
    if (keep) {
      const warning = keep.failures || (!busy && (keep.unmatched || keep.paired > keep.limit));
      retention.classList.toggle('pm-warning', Boolean(warning));
      let action = keep.checked ? 'Checked ' + clock(keep.checked) : 'Auto-prune';
      if (keep.removed === 1) action = 'Pruned ' + runName(keep.last_removed);
      if (keep.removed > 1) action = 'Pruned ' + keep.removed + ' runs';
      if (warning) action = keep.failures ? 'Prune failed' : keep.unmatched ? 'Unpaired data' : 'Prune pending';
      const replacing = busy && !warning && keep.paired === keep.limit + 1;
      put('pm-retention', replacing ? keep.limit + ' runs · 1 updating' :
        keep.paired + ' / ' + keep.limit + ' runs · ' + action);
      retention.title = 'Maps and grids are pruned together after each successful forecast.' +
        (replacing ? ' The oldest run stays on disk until the new one finishes.' : '') +
        (keep.checked ? ' Last check ' + new Date(keep.checked * 1000).toUTCString() : '');
    }
    find('pm-stage').classList.toggle('pm-warning', warning);
    put('pm-stage', (m.stale ? 'Stale forecast · ' : '') + (busy ? runName(m.run) + ' · ' : '') + stage);
    const same = m.next_start && new Date(1000 * m.next_start).toISOString().slice(0, 13).replace(/[-T]/g, '') === m.run;
    const next = m.next_start ? (same && failed.has(m.phase) ? 'Retry ' : 'Next start ') + clock(m.next_start) : 'Check publisher service';
    put('pm-next', busy ? m.frames + ' / ' + m.expected + ' frames · ' + duration(m.elapsed || 0) :
      next + (m.runtime ? ' · Last ' + duration(m.runtime) : ''));
    const viewUpdate = find('pm-view-update');
    const through = m.available_through;
    viewUpdate.hidden = !(busy && Number.isInteger(through) && through >= 0 && through < m.expected &&
      /^\d{10}$/.test(m.run));
    if (!viewUpdate.hidden) {
      viewUpdate.href = '/wx/?view=models&model=plains&param=temp_2m&run=' + m.run + '&fxx=' + through;
      viewUpdate.textContent = 'View through F' + String(through).padStart(2, '0') + ' ↗';
    } else {
      viewUpdate.removeAttribute('href');
    }
    put('pm-feedback', !latest ? '' : latest.corrections ? number(latest.corrections) + ' learned corrections' :
      latest.recent ? 'Recent errors applied' : latest.issues ? number(latest.issues) +
        (latest.issues === 1 ? ' earlier run checked' : ' earlier runs checked') : 'Collecting verification data');
    put('pm-land', latest ? number(latest.surface) + ' stations' + (latest.cwop ? ' · ' + number(latest.cwop) + ' CWOP' : '') + ' · ' + latest.balloons + ' balloons' : '—');
    put('pm-pressure', latest?.pressure ? number(latest.pressure) + ' CWOP barometers' : '');
    put('pm-radar', latest ? latest.radars + ' radars' +
      (latest.volumes == null ? '' : ' · ' + latest.volumes + ' volume scans') : '—');
    const activeWinds = latest?.doppler != null;
    put('pm-wind', !latest ? '' : !activeWinds ? 'Doppler winds off for this run' :
      latest.doppler ? latest.doppler + ' Doppler wind profiles' : 'No usable Doppler wind profiles');
    find('pm-wind').title = activeWinds
      ? latest.wind_levels + ' wind estimates at individual pressure levels from radar velocity scans'
      : 'This count covers radar wind adjustments only. Balloon reports are counted separately.';
    find('pm-wind').classList.toggle('pm-warning', activeWinds && latest.doppler === 0);
    const flashes = latest?.lightning;
    put('pm-space', latest ? 'GOES ' + (latest.satellite ? '✓' : 'missing') + ' · Lightning ' +
      (flashes == null ? 'off' : flashes ? '✓' : 'missing') : '');
    fit(m.training, latest);
  }

  window.addEventListener('wx:dashboard', function refreshPlains(event) { update(event.detail); });
  if (window.__lastDashData) update(window.__lastDashData);
})();
