'use strict';

(() => {
  const element = id => document.getElementById(id);
  const put = (id, value) => { element(id).textContent = value; };
  const count = n => n.toLocaleString('en-US');
  const fmt = (n, unit = '', digits = 1) => Number.isFinite(n) ? n.toFixed(digits) + unit : '—';
  const pct = fraction => fraction == null ? '—' : fmt(fraction * 100, '%');
  const calendar = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' });
  const date = time => calendar.format(new Date(time));
  const stamp = time => date(time) + ' · ' + new Date(time).toISOString().slice(11, 13) + 'Z';
  const requested = new URLSearchParams(location.search).get('run');
  const lead = element('lead');
  const scores = new Map();
  let horizon = 60;
  const stateNames = {
    AL:'Alabama', AZ:'Arizona', AR:'Arkansas', CA:'California', CO:'Colorado', CT:'Connecticut',
    DE:'Delaware', DC:'District of Columbia', FL:'Florida', GA:'Georgia', ID:'Idaho', IL:'Illinois',
    IN:'Indiana', IA:'Iowa', KS:'Kansas', KY:'Kentucky', LA:'Louisiana', ME:'Maine', MD:'Maryland',
    MA:'Massachusetts', MI:'Michigan', MN:'Minnesota', MS:'Mississippi', MO:'Missouri', MT:'Montana',
    NE:'Nebraska', NV:'Nevada', NH:'New Hampshire', NJ:'New Jersey', NM:'New Mexico', NY:'New York',
    NC:'North Carolina', ND:'North Dakota', OH:'Ohio', OK:'Oklahoma', OR:'Oregon', PA:'Pennsylvania',
    RI:'Rhode Island', SC:'South Carolina', SD:'South Dakota', TN:'Tennessee', TX:'Texas', UT:'Utah',
    VT:'Vermont', VA:'Virginia', WA:'Washington', WV:'West Virginia', WI:'Wisconsin', WY:'Wyoming'
  };

  /** Populate accessible tables without injecting HTML from downloaded metadata. */
  function addRow(id, values) {
    const tr = document.createElement('tr');
    for (const value of values) {
      const td = document.createElement('td');
      td.textContent = value;
      tr.append(td);
    }
    const table = element(id).closest('table');
    if (table?.tHead) {
      for (const th of table.tHead.rows[0].cells) {
        const cell = tr.children[th.cellIndex];
        if (cell) cell.dataset.label = th.textContent;
      }
    }
    element(id).append(tr);
    return tr;
  }

  function rainSkill(row) {
    const rain = row.rain;
    element('gaugeSkill').hidden = !rain?.reliability?.length;
    if (!rain?.reliability?.length) return;
    put('rainContext', '+' + lead.value + 'h · ' + count(rain.n) + ' gauge reports · ' +
      pct(rain.predicted) + ' mean forecast · ' + pct(rain.observed) + ' wet hours');
    element('rainRows').replaceChildren();
    for (const bin of rain.reliability) {
      const label = Math.round(bin.left * 100) + '–' + Math.round(bin.right * 100) + '%';
      const tr = addRow('rainRows', [label, count(bin.n), pct(bin.forecast), pct(bin.observed)]);
      for (const [index, fraction] of [[2, bin.forecast], [3, bin.observed]]) {
        const bar = document.createElement('i');
        bar.style.width = 100 * fraction + '%';
        tr.children[index].append(bar);
      }
    }
    const amount = row.rain_amount;
    let note = Number.isFinite(row.rain_six) ? 'Six-hour Brier skill was ' + fmt(row.rain_six, '', 3) + '. ' : '';
    if (amount?.n) {
      note += '24-hour totals averaged ' + fmt(amount.predicted, ' in', 3) + ' forecast and ' +
        fmt(amount.observed, ' in', 3) + ' measured. ';
      if (amount.heavy_count) {
        note += 'Across ' + count(amount.heavy_count) + ' totals that reached 0.50 in, average bias was ' +
          fmt(amount.heavy_bias, ' in', 2) + '.';
      }
    }
    put('rainTotals', note);
    element('rainTotals').hidden = !note;
  }

  /** Compare each event against the station's usual frequency at the selected lead. */
  function eventSkill(row) {
    const labels = {
      pop: 'Precip ≥0.01 in', rain_ge010: 'Precip ≥0.10 in', rain_ge050: 'Precip ≥0.50 in',
      thunder: 'Thunder', snow: 'Snow', prob_ice: 'Freezing precip or sleet',
      low_ceiling: 'Ceiling <1,000 ft', low_visibility: 'Visibility <3 mi', wind30: 'Peak wind ≥30 mph',
      prob_freeze: 'Temp ≤32°F', prob_heat: 'Temp ≥90°F'
    };
    const body = element('eventRows');
    body.replaceChildren();
    for (const [key, label] of Object.entries(labels)) {
      const value = row.events?.[key];
      if (!value?.n) continue;
      const range = value.interval95 ? value.interval95.map(pct).join(' to ') : '—';
      const cells = addRow('eventRows', [label, count(value.events), pct(value.brier_skill), range]);
      if (value.brier_skill < 0) cells.children[2].classList.add('negative');
      if (value.interval95?.[0] > 0) cells.children[2].classList.add('positive');
      if (!value.interval95) cells.children[3].classList.add('no-range');
    }
    element('events').hidden = !body.children.length;
    put('eventLead', '+' + lead.value + 'h · One-hour precipitation totals and station reports at the selected time');
  }

  function additionalChecks(report) {
    if (report.reference_sites) {
      put('referenceDescription', 'NOAA’s ' + count(report.reference_sites) +
        ' U.S. Climate Reference Network stations in the forecast area were kept out of training and forecasting. ' +
        'The nearest surface input was roughly ' + report.distance_km.map(Math.round).join('–') + ' km away.');
    }
    if (report.gusts?.products?.length) {
      const gusts = report.gusts;
      const selected = key => gusts.products.includes(key);
      for (const [period, group] of Object.entries(gusts.groups)) {
        if (period === '1-' + Math.min(horizon, 60)) continue;
        addRow('gustRows', [period.replace('-', '–') + 'h', count(group.gust_p50.n),
          selected('gust_p50') ? fmt(group.gust_p50.mae, ' mph') : '—',
          selected('gust_p90') ? pct(group.gust_p90.coverage) : '—',
          selected('gust_ge40') ? pct(group.gust_ge40.brier_skill) : '—',
          selected('gust_ge50') ? pct(group.gust_ge50.brier_skill) : '—']);
      }
      const all = gusts.groups['1-' + Math.min(horizon, 60)];
      for (const speed of [40, 50]) {
        const k = 'gust_ge' + speed;
        const entry = all[k];
        if (!selected(k) || !entry?.n || !Number.isFinite(entry.mean)) continue;
        const interval = entry.interval95?.map(pct).join(' to ') || '—';
        addRow('gustRateRows', ['≥' + speed + ' mph', fmt(entry.mean * 100, '%', 2),
          fmt(100 * entry.events / entry.n, '%', 2), interval]);
        element('gustRates').hidden = false;
      }
      put('gustCases', 'Tested at ' + count(gusts.sites) + ' airports from ' + date(gusts.earliest) +
        ' through ' + date(gusts.last) + '. Each hour needs 60 distinct minute readings. ' +
        count(all.gust_ge50.events) + ' matched pairs reached 50 mph over ' +
        count(all.gust_ge50.event_weeks) + ' weeks. Several forecasts can verify against the same gust.');
      element('gustSkill').hidden = false;
    }
    if (report.immediate) {
      const field = element('recentField');
      function showRecent() {
        element('recentRows').replaceChildren();
        for (const [h, measures] of Object.entries(report.immediate)) {
          const row = measures[field.value];
          const [first, last] = h.split('-');
          const label = '+' + (first === last ? first : first + '–' + last) + 'h';
          const range = row.savings95?.map(x => fmt(x, '', 3)).join(' to ') || '—';
          addRow('recentRows', [label, count(row.n), fmt(row.after, '', 3), fmt(row.before, '', 3), range]);
        }
      }
      field.addEventListener('change', showRecent);
      showRecent();
      element('recentSkill').hidden = false;
    }
    if (report.echo_window) {
      for (const [h, group] of Object.entries(report.echo_window.groups)) {
        const [first, last] = h.split('-');
        const label = '+' + (first === last ? first : first + '–' + last) + 'h';
        for (const [key, series] of Object.entries(group)) {
          const range = series.interval?.map(pct).join(' to ') || '—';
          const threshold = key === 'echo_35dbz_6h' ? '≥35' : '≥45';
          addRow('echoWindowRows', [label, threshold, count(series.n), pct(series.predicted),
            pct(series.observed), pct(series.skill), range]);
        }
      }
      element('echoWindowSkill').hidden = false;
    }
    if (report.ocean) {
      for (const [h, row] of Object.entries(report.ocean)) {
        const [first, last] = h.split('-');
        const label = '+' + (first === last ? first : first + '–' + last) + 'h';
        const range = row.savings95?.map(x => fmt(x, '', 3)).join(' to ') || '—';
        addRow('buoyRows', [label, count(row.n), fmt(row.after, '', 3), fmt(row.before, '', 3), range]);
      }
      const data = report.ocean[Math.min(horizon, 60) + '-' + Math.min(horizon, 60)];
      put('buoyCases', count(data.available) + ' of ' + count(data.starts) +
        ' model runs had enough reports from both the Pacific and the Gulf. The comparison includes runs with no change.');
      element('buoySkill').hidden = false;
    }
    if (report.phase) {
      for (const [h, row] of Object.entries(report.phase)) {
        const label = '+' + h + 'h';
        const wet = row.mapped ? pct(1 - row.dry_mapped / row.mapped) : '—';
        const right = row.reported ? pct(row.visible_correct / row.reported) : '—';
        addRow('phaseRows', [label, count(row.mapped), wet, count(row.reported), right,
          count(row.visible_mix) + ' / ' + count(row.mix.events)]);
        const values = [row.any, row.rain, row.snow, row.mix];
        const cells = addRow('phaseScores', [label, pct(row.any.skill), row.any.interval?.map(pct).join(' to ') || '—',
          pct(row.rain.skill), pct(row.snow.skill), pct(row.mix.skill)]);
        values.forEach((r, i) => {
          if (r.skill < 0) cells.children[i ? i + 2 : 1].classList.add('negative');
        });
      }
      element('phaseSkill').hidden = false;
      for (const [h, row] of Object.entries(report.phase_radar || {})) {
        if (!row.gain) continue;
        const range = row.saved95.map(x => fmt(x, '', 5)).join(' to ');
        addRow('phaseEchoRows', ['+' + h + 'h', count(row.n), fmt(row.after, '', 5), fmt(row.before, '', 5), range]);
        element('phaseEcho').hidden = false;
      }
    }
    const wind = report.doppler;
    if (wind?.bands && wind.applied?.n) {
      for (const [band, levels] of Object.entries(wind.bands)) {
        const [lo, hi] = band.split('-');
        const label = '+' + (lo === hi ? lo : lo + '–' + hi) + 'h';
        for (const level of ['925', '850', '700']) {
          const r = levels[level];
          if (!r?.n) continue;
          const range = r.savings95?.map(x => fmt(x, '', 2)).join(' to ') || '—';
          addRow('dopplerRows', [label + ' · ' + level + ' mb', count(r.n), fmt(r.adjusted, ' kt', 2),
            fmt(r.base, ' kt', 2), range]);
        }
      }
      put('dopplerCases', count(wind.volumes) + ' complete radar scans were available for ' + count(wind.attempted) +
        ' forecast cases. We matched ' + count(wind.applied.n) + ' adjusted wind vectors to balloon readings. ' +
        'The pressure and sounding tables above show the forecast before this local adjustment.');
      element('dopplerSkill').hidden = false;
    }
    const motion = report.motion;
    if (motion?.radar && motion?.cloud) {
      let radars = Infinity;
      let clouds = Infinity;
      const areas = [];
      for (const lead of ['1', '2', '3']) {
        const r = motion.radar.by_hour[lead];
        const c = motion.cloud.by_hour[lead];
        radars = Math.min(radars, r.scans);
        clouds = Math.min(clouds, c.scans);
        const score = t => fmt(r.movement[t].fss, '', 2) + ' / ' + fmt(r.stationary[t].fss, '', 2);
        const ratio = r.movement['35'].forecast_frequency_ratio;
        if (Number.isFinite(ratio)) areas.push(pct(ratio) + ' at +' + lead + 'h');
        addRow('motionRows', ['+' + lead + 'h', score('20'), score('35'),
          fmt(c.mae_c) + ' / ' + fmt(c.stationary_mae_c, '°C')]);
      }
      put('motionArea', areas.length
        ? 'At 35 dBZ or higher, forecast echoes covered ' + areas.join(', ') +
          ' of the observed area. A result below 100% means too little coverage. This measure ignores location.'
        : '');
      put('motionCases', 'At least ' + count(radars) + ' radar and ' + count(clouds) + ' satellite starts per lead.');
      element('motionSkill').hidden = false;
    }
    if (report.snow?.sparse && report.snow?.full) {
      const test = report.snow.sparse;
      put('packNotes', 'The tests compared hours 0–' + Math.min(horizon, 60) + ' with ' + count(test.n) +
        ' forecast and observation pairs. At least one inch was measured in ' + count(test.snow) +
        ' pairs over ' + count(test.snow_weeks) + ' weeks.');
      for (const [name, row] of [['Sparse', test], ['Full', report.snow.full]]) {
        addRow('packRows', [name, fmt(row.snow_or_initial_mae, ' in', 2), fmt(row.snow_or_initial_persistence, ' in', 2)]);
      }
      element('packSkill').hidden = false;
    }
    const snow = report.interval;
    if (snow?.products?.length) {
      const labels = {snow_6h_ge01:'≥0.1 in', snow_6h_ge05:'≥0.5 in'};
      const samples = [];
      for (const [h, row] of Object.entries(snow.by_hour)) {
        for (const key of snow.products) {
          const item = row[key];
          if (!item?.n) continue;
          samples.push(item.n);
          addRow('intervalRows', ['+' + h + 'h', labels[key], pct(item.forecast_rate),
            pct(item.observed_rate), pct(item.brier_skill), item.interval95?.map(pct).join(' to ') || '—']);
        }
      }
      if (samples.length) {
        const n = count(Math.min(...samples));
        const cases = samples.every(x => x === samples[0]) ? n : n + '–' + count(Math.max(...samples));
        put('intervalSamples', cases + ' six-hour measurements per lead across ' + snow.sites.length +
          ' reporting sites (' + snow.sites.join(', ') + '). We match reports within ten minutes of the hour.');
        element('intervalSkill').hidden = false;
      }
    }
    if (report.daily) {
      const labels = {new_snow_ge1: 'Snow ≥1 in', new_snow_ge3: 'Snow ≥3 in',
        liquid_ge05: 'Liquid ≥0.50 in', liquid_ge1: 'Liquid ≥1 in'};
      for (const [key, label] of Object.entries(labels)) {
        const value = report.daily[key];
        if (value) addRow('dailyRows', [label, count(value.n), pct(value.observed), fmt(value.brier_skill, '', 3)]);
      }
      const depth = report.daily.new_snow_24h;
      if (depth) put('snowDepth', 'Mean absolute new snow error was ' + fmt(depth.mae, ' in', 2) +
        ' across ' + count(depth.n) + ' measurements, including snow-free days.');
      element('dailySkill').hidden = !element('dailyRows').children.length && !depth;
    }
  }

  /** Summarize only the comparison available for the requested lead. */
  function layerScores(row) {
    for (const name of ['thermal', 'column', 'sensor']) element(name + 'Rows').replaceChildren();
    const thermal = [
      ['wet_bulb_2m', 'Wet bulb', '°F'], ['apparent_temp', 'Feels-like', '°F'],
      ['rh_2m', 'Humidity', ' pts']
    ];
    for (const [key, label, unit] of thermal) {
      const a = row.thermal?.[key];
      if (!a?.pairs) continue;
      addRow('thermalRows', [label, count(a.pairs), fmt(a.paired_mae, unit, 2),
        fmt(a.persistence, unit, 2), fmt(a.bias, unit, 2)]);
    }
    put('thermalCases', '+' + lead.value + 'h · Humidity differences are in percentage points.');
    const profiles = [
      ['frzlvl', 'Freezing level', ' ft', 0], ['srh_01km', '0–1 km SRH', ' m²/s²', 0],
      ['srh_03km', '0–3 km SRH', ' m²/s²', 0], ['shear_06km', '0–6 km shear', ' kt', 1],
      ['cape', 'Surface CAPE', ' J/kg', 0], ['cin', 'Surface CIN', ' J/kg', 0],
      ['mlcape', 'MLCAPE', ' J/kg', 0], ['mlcin', 'MLCIN', ' J/kg', 0],
      ['mucape', 'MUCAPE', ' J/kg', 0], ['mucin', 'MUCIN', ' J/kg', 0],
      ['cape_03km', '0–3 km CAPE', ' J/kg', 0], ['dcape', 'DCAPE', ' J/kg', 0],
      ['lcl', 'LCL', ' ft', 0], ['pwat', 'PWAT', ' in', 2]
    ];
    for (const [key, label, unit, digits] of profiles) {
      const a = row.profiles?.[key];
      if (!a?.n || !Number.isFinite(a.mae)) continue;
      addRow('columnRows', [label, count(a.n), fmt(a.mae, unit, digits),
        fmt(a.previous_mae, unit, digits), fmt(a.bias, unit, digits)]);
    }
    if (row.band) put('columnCases', 'Hours ' + row.band.replace('-', '–') + ' · ' +
      row.launches + ' balloon sites · 00 and 12 UTC profiles');
    pressureScores();
    for (const [key, label] of [['echo_20dbz', '≥20 dBZ'], ['echo_35dbz', '≥35 dBZ'],
        ['echo_45dbz', '≥45 dBZ'], ['flash_40km', 'Lightning']]) {
      const methods = key === 'flash_40km' ? ['flash', 'glm'] : ['echo', 'radar'];
      for (const [i, prefix] of methods.entries()) {
        const a = row.sensor_scores?.[prefix + '/' + key];
        if (!a?.n) continue;
        const tr = addRow('sensorRows', [label + (i ? ' + scan' : ''), count(a.n),
          pct(a.observed), pct(a.predicted), pct(a.brier_skill)]);
        if (a.brier_skill < 0) tr.lastChild.classList.add('negative');
      }
    }
    let text = '+' + lead.value + 'h · Base reflectivity within 20 km and lightning within 40 km.';
    const p90 = row.radar_p90 || row.direct_p90;
    if (p90) text += ' Observations exceeded P90 in ' + pct(p90.observed_above) + ' of ' +
      count(p90.n) + ' cases' + (row.radar_p90 ? ' with starting scans' : '') + '.';
    put('sensorCases', text);
    for (const name of ['thermal', 'column', 'sensor']) {
      element(name + 'Skill').hidden = !element(name + 'Rows').children.length;
    }
  }

  /** Compare each pressure level on matching pairs of balloon observations. */
  function pressureScores() {
    const row = scores.get(lead.value);
    const pressure = element('pressure').value;
    const levels = row?.pressure?.[pressure];
    element('pressureSkill').hidden = !row?.pressure || !Object.keys(row.pressure).length;
    element('pressureRows').replaceChildren();
    if (!levels) return;
    put('pressureCases', 'Hours ' + row.band.replace('-', '–') + ' · ' + row.launches + ' sites');
    for (const [key, label, unit, digits] of [
      ['temp_f', 'Temperature', '°F', 1], ['rh_pct', 'Humidity', ' pts', 1],
      ['wind_kt', 'Wind speed', ' kt', 1], ['vector_kt', 'Wind vector', ' kt', 1],
      ['height_m', 'Height', ' m', 0]
    ]) {
      const a = levels[key];
      if (!a?.n || !Number.isFinite(a.mae)) continue;
      addRow('pressureRows',[label, count(a.n), fmt(a.mae, unit, digits),
        fmt(a.previous_mae, unit, digits), fmt(a.bias, unit, digits)]);
    }
  }

  /** Compare two frozen forecasts on the selected lead's matched observations. */
  function versionScores(change) {
    const panel = element('generation');
    if (!panel) return;
    element('generationRows').replaceChildren();
    panel.hidden = !change;
    if (!change) return;
    const measures = [
      ['temperature_mae_f', 'Temperature', ' °F', 2],
      ['dewpoint_mae_f', 'Dew point', ' °F', 2],
      ['wind_mae_mph', 'Wind speed', ' mph', 2],
      ['gust_mae_mph', 'Peak wind', ' mph', 2],
      ['pressure_mae_hpa', 'Sea-level pressure', ' hPa', 2],
      ['sky_mae_pct', 'Cloud cover', ' pts', 2],
      ['visibility_mae_mi', 'Visibility', ' mi', 3],
      ['rain_brier', 'Rain probability', '', 5],
      ['rain_mae_in', 'Hourly rain', ' in', 5]
    ];
    for (const [key, label, unit, digits] of measures) {
      const row = change[key];
      if (!row?.pairs) continue;
      const [low, high] = row.interval95 || [];
      const result = low > 0 ? 'Improved' : high < 0 ? 'Declined' : 'Unclear';
      const difference = row.candidate - row.reference;
      const delta = Number(difference.toFixed(digits));
      const signed = delta > 0 ? '+' : '';
      addRow('generationRows', [label, fmt(row.reference, unit, digits),
        fmt(row.candidate, unit, digits), signed + fmt(delta, unit, digits), result]);
    }
    put('generationNote', '+' + lead.value + 'h · Both versions used the same forecast dates and were scored against the same station reports for each measure. Change the lead above to compare a different hour.');
    panel.hidden = !element('generationRows').children.length;
  }

  /** Pair a selected lead with its historical scores. */
  function selectLead() {
    const row = scores.get(lead.value);
    versionScores(row.change);
    rainSkill(row);
    eventSkill(row);
    layerScores(row);
    element('independent').hidden = !row.reference;
    if (row.reference) {
      const reference = row.reference.temp_f;
      put('referenceMAE', fmt(reference.mae, '°F', 2));
      put('referenceBase', fmt(reference.persistence, '°F', 2));
      put('referenceN', count(reference.pairs));
      put('referenceRain', fmt(row.reference.pop.brier_skill, '', 3));
    }
    put('dew', fmt(row.dew_mae, ' °F', 2));
    put('wind', fmt(row.wind_mae, ' mph', 2));
    put('range', pct(row.coverage));
    const intervals = row.ranges || {};
    element('rangeRows').replaceChildren();
    element('rangeSkill').hidden = !Object.keys(intervals).length;
    for (const [key, name, unit] of [
      ['temp_2m', 'Temperature', ' °F'], ['dewpoint_2m', 'Dew point', ' °F'], ['wind_speed', 'Sustained wind', ' mph']
    ]) {
      const r = intervals[key];
      if (r) addRow('rangeRows', [name, count(r.n), pct(r.below), pct(r.coverage), pct(r.above), fmt(r.width, unit, 1)]);
    }
    put('brier', fmt(row.pop_skill, '', 3));
    put('pairs', count(row.pairs) + ' temperature pairs');
    element('breakdown').hidden = !row.by_state;
    if (row.by_state) {
      const byState = element('stateScores');
      byState.replaceChildren();
      for (const [state, score] of Object.entries(row.by_state)) {
        if (!Object.hasOwn(stateNames, state)) continue;
        const pair = document.createElement('div');
        const label = document.createElement('dt');
        label.textContent = stateNames[state];
        const value = document.createElement('dd');
        value.id = state;
        value.textContent = fmt(score, ' °F', 2);
        pair.append(label, value);
        byState.append(pair);
      }
      const [low, high] = row.interval || [];
      put('uncertainty', row.interval
        ? 'At +' + lead.value + 'h, the mean error has an estimated 95% interval of ' +
          fmt(low, '', 2) + ' to ' + fmt(high, ' °F', 2) + ' when resampling whole weeks. Individual forecasts can have much larger errors.'
        : '');
      const table = element('temperatures');
      table.replaceChildren();
      for (const [label, stats, skill] of [['≤32°F', row.extremes?.freeze, row.freezing], ['≥90°F', row.extremes?.heat, row.heat]]) {
        if (!stats) continue;
        addRow('temperatures', [label, count(stats.n), fmt(stats.mae, ' °F', 2), fmt(stats.bias, ' °F', 2), fmt(skill, '', 3)]);
      }
    }
    for (const bar of element('chart').children) {
      bar.setAttribute('aria-pressed', String(bar.dataset.lead === lead.value));
    }
  }

  function fromChart(event) {
    lead.value = event.currentTarget.dataset.lead;
    selectLead();
  }

  /** Bar labels and button names expose the values without depending on color. */
  function drawChart(report) {
    const rows = Object.entries(report.by_hour);
    const max = Math.max(1, ...rows.flatMap(([, d]) => [d.temp_mae, d.persistence]));
    for (const [h, row] of rows) {
      scores.set(h, row);
      lead.add(new Option(h + (h === '1' ? ' hour' : ' hours'), h));
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.lead = h;
      const label = document.createElement('span');
      label.textContent = '+' + h + 'h';
      button.append(label);
      const band = document.createElement('span');
      band.className = 'tracks';
      button.append(band);
      button.setAttribute('aria-label', h + ' hour temperature error in °F, FART ' +
        fmt(row.temp_mae, '', 2) + ', persistence ' + fmt(row.persistence, '', 2));
      for (const value of [row.temp_mae, row.persistence]) {
        const bar = document.createElement('i');
        bar.style.width = (100 * value / max) + '%';
        band.append(bar);
        const score = document.createElement('span');
        score.textContent = fmt(value, '', 2);
        button.append(score);
      }
      button.addEventListener('click', fromChart);
      element('chart').append(button);
    }
    lead.value = scores.has('24') ? '24' : rows[0][0];
    lead.addEventListener('change', selectLead);
    element('pressure').addEventListener('change', pressureScores);
    selectLead();
  }

  const measuredFields = {
    temperature: ['Temperature', '°F'], dew_point: ['Dew point', '°F'],
    speed: ['Wind speed', 'mph'], peak: ['Peak wind', 'mph'], pressure: ['Sea level pressure', 'mb'],
    wet_hour: ['Precip ≥0.01 in'], low_ceiling: ['Ceiling <1,000 ft'],
    low_visibility: ['Visibility <3 mi'], wind_30: ['Peak wind ≥30 mph']
  };

  /** Compare each issued forecast to later observations with matching station coverage. */
  function liveVerification(regions) {
    const region = element('liveRegion');
    const field = element('liveField');
    for (const [key, [label]] of Object.entries(measuredFields)) {
      if (regions.all[key]) field.add(new Option(label, key));
    }
    for (const opt of region.options) opt.disabled = !regions[opt.value];

    function displayVerification() {
      const key = field.value;
      const unit = measuredFields[key][1];
      const rows = Object.entries(regions[region.value]?.[key] || {});
      const headings = unit
        ? ['Lead', 'Runs', 'Pairs', 'Error', 'Before learning', 'Unchanged', 'Bias']
        : ['Lead', 'Runs', 'Pairs', 'Brier', 'Before learning', 'Mean forecast', 'Observed'];
      element('liveIndicators').replaceChildren(...headings.map(label => {
        const th = document.createElement('th');
        th.scope = 'col';
        th.textContent = label;
        return th;
      }));
      element('localScores').replaceChildren();
      for (const [h, row] of rows) {
        const display = v => fmt(v, unit ? ' ' + unit : '', unit ? 2 : 4);
        const comparison = unit
          ? [display(row.persistence), (row.bias > 0 ? '+' : '') + display(row.bias)]
          : [pct(row.forecast), pct(row.events / row.n) + ' (' + count(row.events) + ')'];
        addRow('localScores', ['+' + h + 'h', count(row.runs), count(row.n), display(row.issued),
          display(row.before), ...comparison]);
      }
      let method = unit
        ? 'Error is the mean absolute difference from station reports. “Unchanged” holds the reading available at the start of each forecast fixed. A positive bias means forecasts ran high.'
        : 'A lower Brier score means smaller squared probability errors. Observed shows the measured frequency and event count.';
      if (!rows.length) method = 'Still collecting matched reports for this variable and area.';
      else method += ' “Before learning” uses the same forecasts before live corrections.';
      put('liveMethod', method);
    }
    region.addEventListener('change', displayVerification);
    field.addEventListener('change', displayVerification);
    displayVerification();
    element('liveChecks').hidden = false;
  }

  function learning(info) {
    const samples = info.issues;
    const daily = info.daily?.groups || [];
    const checking = info.evaluations.length > 0 || daily.length > 0;
    put('status', checking ? (info.adopted ? 'Adjusting' : 'Monitoring') : 'Collecting reports');
    let note = samples + ' prior hourly ' + (samples === 1 ? 'run is' : 'runs are') + ' available for this version. ';
    if (info.adopted) {
      note += info.adopted + (info.adopted === 1 ? ' correction passed' : ' corrections passed') + ' the checks for this run.';
    } else {
      note += 'No live corrections were applied to this run.';
    }
    put('tracking', note);
    const live = Object.entries(info.live);
    for (const [h, row] of live) {
      const wet = row.gauge_pairs ? count(row.wet_events) + ' / ' + count(row.gauge_pairs) : '—';
      addRow('history', ['+' + h + 'h', count(row.runs), count(row.n), fmt(row.temp_mae, ' °F', 2),
        fmt(row.unadjusted_mae, ' °F', 2), wet, fmt(row.wet_brier, '', 4)]);
    }
    const overview = info.regions?.all;
    if (overview) liveVerification(info.regions);
    element('latest').hidden = !live.length || !!overview;
    if (info.daily?.adopted) {
      const when = date(info.daily.trained_through);
      put('dailyLearning', 'The daily network used observations through ' + when +
        '. Its rows compare the local correction alone with the combined result. Each variable and forecast period counts once.');
      element('dailyLearning').hidden = false;
    }
    for (const item of [...info.evaluations, ...daily]) {
      for (const key of item.accepted) {
        const index = item.fields?.indexOf(key);
        if (!(index >= 0) || !measuredFields[key]) continue;
        const [label, unit] = measuredFields[key];
        const display = v => fmt(v, unit ? ' ' + unit : '', unit ? 2 : 4);
        const start = item.before[index];
        const end = item.after[index];
        const name = daily.includes(item) ? label + ' · Daily network' : label;
        addRow('adopted', [name, item.leads.join('–'), count(item.pairs[index]), display(start),
          display(end), start > 0 ? pct(1 - end / start) : '—']);
      }
    }
    element('applied').hidden = !element('adopted').children.length;
    element('learn').hidden = false;
  }

  function warning(message) {
    put('notice', message);
    element('notice').hidden = false;
  }

  /** Group the selected run's actual maps and preserve its time in deep links. */
  function mapFamily(id) {
    if (/^(temp|rh|gh|wind|dewpoint|omega|vort)_\d+mb$/.test(id)) return 'Upper air';
    if (/^(echo_|cloud_ir|flash_|lightning|base_echo|reflectivity|refl_1km|hail|vil|precip_type)/.test(id)) return 'Radar & satellite';
    if (/^(precip|pop_|rain_|liquid_|(new_)?snow|kuchera_|weasd|frozen_pct|prob_(ice|snow))/.test(id)) return 'Rain & snow';
    if (/^(wind_(speed|gusts)|max_wind|gust_|peak_)/.test(id)) return 'Surface winds';
    if (/^(efhl|stp|scp|cti|msi|smi|ship|dcp|citi|cvi|llmt|ascent|hp_risk)$/.test(id)) return 'Storms';
    if (/(cape|cin|srh|shear|lapse_rate|lifted_index|lcl|pwat|frzlvl|thunder)/.test(id)) return 'Storms';
    return 'Surface';
  }

  /** Report gaps if a product is missing at intermediate hours. */
  function hourRanges(hours) {
    const ranges = [];
    for (const hour of hours) {
      const last = ranges.at(-1);
      if (last && last[1] === hour - 1) last[1] = hour;
      else ranges.push([hour, hour]);
    }
    return ranges.map(([a, b]) => (a === b ? a : a + '–' + b) + 'h').join(', ');
  }

  /** Only request the extra inventory when the reader opens it. */
  function mapBrowser(record) {
    const container = element('maps');
    const text = element('layerQuery');
    const category = element('layerGroup');
    const lead = element('layerHour');
    const list = element('mapList');
    const results = element('mapCount');
    const reset = element('layerReset');
    const products = [];
    let loading = false;
    const aliases = {
      frzlvl:'freezing height', pwat:'precipitable water moisture', lcl:'lifting condensation level',
      srh_01km:'srh rotation', srh_03km:'srh rotation', mslp:'sea level pressure',
      base_echo:'reflectivity radar dbz', cloud_ir:'clouds infrared satellite brightness',
      pop_24h:'daily rain precipitation probability chance melted snow liquid equivalent wet day',
      weasd:'snow water equivalent SWE ground', frozen_pct:'winter snow fraction frozen precipitation',
      efhl:'storm relative helicity rotation', ceil:'aviation cloud base height',
      omega_700mb:'lift ascent rising air', vort_500mb:'absolute vorticity rotation',
      apparent_temp:'heat index wind chill', prob_ice:'ice freezing rain freezing drizzle sleet',
      visibility_lt3:'aviation fog', ceiling_lt1000:'aviation clouds', temp_2m:'surface air temperature',
      precip_phase:'snow rain ice mix winter precipitation type'
    };
    const details = {
      temp_2m: '2 m temperature', dewpoint_2m: '2 m dew point', rh_2m: '2 m relative humidity',
      mslp: 'Sea-level pressure', wind_speed: '10 m wind', pressure_change_6h: '6 h pressure change',
      temp_change_24h: '24 h temperature change', cloud_ir: 'Infrared motion', base_echo: 'Radar motion',
      wind_gusts: 'Report-time wind or gust', thunder_1h: 'Chance of reported thunder',
      pop_1h: '1 h precipitation ≥0.01 in', pop_6h: 'Chance of a wet hour in 6 h',
      pop_24h: '24 h precipitation ≥0.01 in'
    };
    function renderMaps() {
      const terms = text.value.toLowerCase().trim().split(/\s+/);
      const choice = category.value;
      const hour = Number(lead.value);
      const preview = document.createDocumentFragment();
      let matched = 0;
      for (const item of products) {
        if (choice && item.family !== choice) continue;
        if (hour >= 0 && !item.hours.includes(hour)) continue;
        if (!terms.every(word => item.keywords.includes(word))) continue;
        const at = hour >= 0 ? hour : (item.hours.includes(24) ? 24 : item.hours[0]);
        const link = document.createElement('a');
        const name = document.createElement('span');
        const info = document.createElement('small');
        const when = document.createElement('span');
        name.textContent = item.name;
        info.textContent = [item.family, item.unit].filter(Boolean).join(' · ');
        when.textContent = hourRanges(item.hours);
        name.append(info);
        link.href = '/wx/?' + new URLSearchParams({
          view:'models', model:'plains', run:record.run_id, param:item.id, fxx:String(at)
        });
        link.setAttribute('aria-label', item.name + ', open forecast hour ' + at);
        link.append(name, when);
        preview.append(link);
        matched++;
      }
      list.replaceChildren(preview);
      list.scrollTop = 0;
      list.hidden = !matched;
      results.textContent = matched
        ? matched + ' of ' + products.length + ' maps · ' + (hour < 0
            ? 'Links open hour 24 when available, otherwise the first hour.' : 'Links open hour ' + hour + '.')
        : 'No matching maps. Try another term or forecast hour.';
      reset.disabled = !text.value && !choice && hour < 0;
    }
    function clearFilters() {
      text.value = '';
      category.value = '';
      lead.value = '-1';
      renderMaps();
      text.focus();
    }
    async function populateMaps() {
      if (!container.open || products.length || loading) return;
      loading = true;
      results.textContent = 'Loading maps…';
      try {
        const [available, scales] = await Promise.all([
          load('/api/available/plains/' + record.run_id), load('/api/colorscales')
        ]);
        window.ViewerUI?.registerPlainsHours?.(available, record);
        const families = new Set();
        for (const id of record.parameters) {
          if (!/^[a-z0-9_]+$/.test(id) || !Array.isArray(available[id])) continue;
          const hours = available[id].filter(x => Number.isInteger(x) && x >= 0 && x <= horizon).sort((a,b) => a-b);
          if (!hours.length) continue;
          const scale = scales[id] || {};
          const family = mapFamily(id);
          const name = (record.plains?.echo_evolution?.fields?.includes(id) && window.ViewerUI?.plainsProduct(id, available)) || details[id] || window.ViewerUI?.plainsProduct(id, available) || scale.label || id;
          const unit = scale.unit && !name.includes(scale.unit) ? scale.unit : '';
          const keywords = [name, id, id.replaceAll('_', ' '), family, aliases[id], scale.label, unit].join(' ').toLowerCase();
          products.push({id, family, name, unit, hours, keywords});
          families.add(family);
        }
        if (!products.length) throw new Error('Empty map inventory');
        for (const family of [...families].sort()) category.add(new Option(family, family));
        for (let h = 0; h <= horizon; h++) lead.add(new Option('Hour ' + h, h));
        element('layerFilters').hidden = false;
        text.addEventListener('input', renderMaps);
        category.addEventListener('change', renderMaps);
        lead.addEventListener('change', renderMaps);
        reset.addEventListener('click', clearFilters);
        renderMaps();
      } catch {
        results.textContent = 'Could not load these maps. Reload for the latest run.';
      } finally {
        loading = false;
      }
    }
    put('mapSummary', 'Browse all ' + record.parameters.length + ' forecast maps');
    container.hidden = false;
    container.addEventListener('toggle', populateMaps);
    if (location.hash === '#maps') {
      container.open = true;
      container.scrollIntoView({block:'start'});
    }
    populateMaps();
  }

  /** Keep the later airport test distinct from development checks on the forecast. */
  function communitySkill(check) {
    if (!check?.by_hour) return;
    const labels = [
      ['temp_f', 'Temperature', ' °F', 2],
      ['dew_f', 'Dew point', ' °F', 2],
      ['pressure_hpa', 'Pressure change', ' hPa', 3]
    ];
    const body = element('cwopRows');
    body.replaceChildren();
    for (const [hour, scores] of Object.entries(check.by_hour)) {
      for (const [key, label, unit, digits] of labels) {
        const result = scores[key];
        if (!result) continue;
        const row = body.insertRow();
        const heading = document.createElement('th');
        heading.scope = 'row';
        const detail = document.createElement('small');
        detail.textContent = 'F' + hour.padStart(2, '0') + ' · ' + count(result.n) + ' checks';
        heading.append(label, document.createElement('br'), detail);
        row.append(heading);
        for (const value of [fmt(result.base, unit, digits), fmt(result.adjusted, unit, digits)]) {
          row.insertCell().textContent = value;
        }
      }
    }
    if (!body.rows.length) return;
    put('cwopTest', 'This separate check used ' + count(check.issues) + ' observation times in ' + check.year +
      '. We set aside one quarter of the ASOS airports at a time, excluding their readings from both the map and its quality checks. ' +
      'The table compares mean absolute errors at those airports before and after adding nearby Citizen Weather Observer Program (CWOP) stations.');
    put('cwopLimits', Object.keys(check.by_hour).some(h => Number(h) > 0)
      ? 'Only the fields and hours shown here use a CWOP correction.'
      : 'This version uses CWOP corrections only at hour zero. The test did not establish an improvement for later forecast hours.');
    element('cwopScore').hidden = false;
  }

  /** Load separate verification records only for extensions used by this run. */
  async function extensionScores(record) {
    const p = record.plains;
    const root = '/rendered/plains/' + record.run_id + '/';
    if (p.extension?.last === 84) {
      try {
        const stats = await load(root + 'extension.json');
        if (stats.approved && stats.first === 61 && stats.last === 84) {
          put('longSample', count(stats.starts) + ' test runs across ' + count(stats.stations) +
            ' station locations. The 24-hour rain amount covers only hours 61–84.');
          for (const [key, title, unit, digits] of [
            ['temperature_F', 'Temperature', '°F', 2], ['dewpoint_F', 'Dew point', '°F', 2],
            ['speed_mph', 'Wind speed', ' mph', 2], ['mslp_hPa', 'Sea-level pressure', ' hPa', 2],
            ['rain_24h_in', '24-hour precipitation', ' in', 3],
          ]) {
            const row = stats.summary[key];
            addRow('longRows', [title, count(row.n), fmt(row.forecast, unit, digits), fmt(row.repeat, unit, digits)]);
          }
          element('longScore').hidden = false;
        }
      } catch { /* A missing score file should not hide the published maps. */ }
    }
    if (p.echo_domain?.domain === 'continental') {
      put('growthTitle', 'Radar tracking component before the satellite blend');
      try {
        const simulated = await load(root + 'simulation.json');
        if (simulated.approved) {
          const first = p.observations?.echo_simulation?.['1']?.reflectivity;
          if (first?.cells > 0 && first.radar_context > 0 && first.radar_context < first.cells) {
            put('simulationStats', 'In this run, FART simulated hour one over ' + count(first.cells) +
              ' grid cells. Of the ' + count(first.cells - first.radar_context) +
              ' cells without a local composite radar reading at launch, ' + count(first.outside_20) +
              ' had simulated echoes of at least 20 dBZ. Those are estimates, including over water.');
            element('simulationStats').hidden = false;
          }
          const period = simulated.calendar_days ? ' on ' + count(simulated.calendar_days) +
            ' days in 2026, with up to two launches per day' : '';
          put('simulationSample', 'In this test FART used its station forecasts and satellite scans to predict composite reflectivity. All radar inputs were withheld. We checked ' +
            count(simulated.days) + ' forecast launches' + period + ', against later scans at ' +
            count(simulated.sites) + ' radar sites. Each launch tests one forecast hour.');
          for (const group of ['1-3', '4-6', '7-12']) {
            for (const level of ['20', '35']) {
              const row = simulated.summary.both[group].reflectivity[level];
              addRow('simulationRows', [group.replace('-', '–'), level, fmt(row.csi, '', 3),
                pct(row.detection), pct(row.false_alarm_ratio), fmt(row.fss_33km, '', 3)]);
            }
          }
          const atlantic = simulated.atlantic;
          const coast = atlantic.summary.both['1-12'].reflectivity['20'];
          const offshore = atlantic.summary.cloud['1-12'].reflectivity['20'];
          put('simulationCoast', 'At ' + count(atlantic.sites.length) + ' Atlantic sites reserved from this training, the 20 dBZ CSI was ' +
            fmt(coast.csi, '', 3) + ' with station and satellite inputs and ' + fmt(offshore.csi, '', 3) +
            ' with satellite inputs alone. Both scores come from areas radar can observe. Farther offshore there are fewer observations to check storm locations.');
          const paired = simulated.existing;
          const blend = paired?.['mixed-' + Number(simulated.decay).toFixed(2)];
          if (blend && paired.reference) {
            const before = paired.reference['1-12'].reflectivity['20'];
            const after = blend['1-12'].reflectivity['20'];
            put('simulationBlend', 'On ' + count(after.pairs) + ' matched grid points with radar coverage, the previous composite forecast scored ' +
              fmt(before.csi, '', 3) + ' CSI and the new blend scored ' + fmt(after.csi, '', 3) +
              ' at 20 dBZ across hours 1–12. Both use the same launch observations. This test assumes full radar coverage in the interior of each sample. It cannot measure accuracy beyond radar range.');
            for (const [key, name] of [['reflectivity', 'Composite'], ['refl_1km', '1 km'], ['base_echo', 'Base']]) {
              for (const group of ['1-3', '4-6', '7-12']) {
                const old = paired.reference[group][key]['20'];
                const next = blend[group][key]['20'];
                addRow('simulationMatched', [name, group.replace('-', '–'),
                  fmt(old.csi, '', 3), fmt(next.csi, '', 3),
                  fmt(old.fss_33km, '', 3), fmt(next.fss_33km, '', 3)]);
              }
            }
          }
          const gain = simulated.skill?.both?.reflectivity?.['20'];
          if (gain?.interval) {
            const [lo, hi] = gain.interval;
            const caution = lo <= 0 && hi >= 0
              ? ' The interval includes zero, so the advantage could reflect the particular weeks sampled.' : '';
            put('simulationSkill', 'For the chance of at least 20 dBZ across hours 1–12, adding satellite scans to the station forecast reduced mean squared probability error by ' +
              fmt(100 * gain.skill, '%', 2) + '. The 95% interval from resampling entire weeks was ' +
              fmt(100 * lo, '%', 2) + ' to ' + fmt(100 * hi, '%', 2) + '.' + caution);
          }
          element('simulationFile').href = root + 'simulation.json';
          element('simulationScore').hidden = false;
        }
      } catch { /* Keep the rest of the guide available while the run is updating. */ }
    }
    if (p.echo_evolution?.last === 12) {
      try {
        const stats = await load(root + 'growth.json');
        if (!stats.approved) return;
        const sample = stats.dates
          ? count(stats.cases) + ' radar cases on ' + count(stats.dates) + ' dates at '
          : count(stats.cases) + ' independent test dates at ';
        put('growthSample', 'Composite reflectivity tested on ' + sample +
          count(stats.sites.length) + ' radars. Both forecasts start with the same observations. The motion forecast moves the initial echoes forward unchanged.');
        const earlier = stats.previous?.['1-3']?.reflectivity;
        const current = stats.scores['1-3'].reflectivity;
        if (p.echo_evolution.detail && earlier?.spatial && current.spatial) {
          const old = earlier['35'].growth;
          const updated = current['35'].growth;
          put('growthDetail', 'For hours 1–3, average reflectivity error changed from ' +
            fmt(earlier.spatial.mae, '', 2) + ' to ' + fmt(current.spatial.mae, ' dBZ', 2) +
            ' compared with the previous version on the same cases. At 35 dBZ, agreement on the area covered in 33 km neighborhoods changed from ' +
            fmt(old.fss_33km, '', 3) + ' to ' + fmt(updated.fss_33km, '', 3) +
            ' (higher is better). CSI at individual grid cells changed from ' +
            fmt(old.csi, '', 3) + ' to ' + fmt(updated.csi, '', 3) + '.');
          element('growthDetail').hidden = false;
        }
        for (const group of ['1-3', '4-6', '7-12']) {
          for (const level of ['20', '35']) {
            const {growth, motion} = stats.scores[group].reflectivity[level];
            addRow('growthRows', [group.replace('-', '–'), level, fmt(growth.csi, '', 3),
              fmt(motion.csi, '', 3), pct(growth.detection), pct(growth.false_alarm)]);
          }
        }
        const {formation, decay} = stats.scores['1-12'].reflectivity['20'];
        const late = stats.scores['7-12'].reflectivity['20'];
        const caution = late.motion.csi > late.growth.csi
          ? ' In hours 7–12, motion alone scored higher at 20 dBZ. Treat exact storm locations and timing with caution.' : '';
        put('growthChanges', 'Where both the initial scan and the motion forecast were below 5 dBZ, FART detected ' +
          count(formation.correct) + ' of ' + count(formation.observed) + ' new 20 dBZ returns (' + pct(formation.recall) +
          '). Of the new echoes it predicted, ' + pct(formation.precision) +
          ' appeared at that location and hour. Where both were at least 20 dBZ, it detected ' +
          pct(decay.recall) + ' of declines below 20 dBZ. These comparisons count matched grid cells.' + caution);
        element('growthScore').hidden = false;
      } catch { /* Map availability is independent of the archive of scores. */ }
    }
  }

  /** Display exactly the metadata associated with the selected run. */
  function show(record, latest) {
    const p = record.plains;
    const o = p.observations;
    const national = p.domain === 'conus';
    horizon = [60, 84].includes(p.horizon) ? p.horizon : 48;
    for (const span of document.querySelectorAll('[data-horizon]')) span.textContent = horizon;
    put('editionArea', national ? horizon + '-hour national forecast' : '48-hour regional preview');
    for (const span of document.querySelectorAll('[data-core-end]')) span.textContent = Math.min(horizon, 60);
    element('extensionGuide').hidden = horizon !== 84;
    const coreCount = p.core_ensemble?.total_members ?? (p.core_ensemble?.kind === 'core6' ? 6 : null);
    if (coreCount) {
      let summary = 'This run combines ' + count(coreCount) + ' surface networks through hour ' +
        Math.min(horizon, 60) + '.';
      if (p.snow_depth_model?.active) {
        summary += ' A separate network uses measured snow depths and FART’s forecast to estimate snow on the ground through hour ' +
          p.snow_depth_model.last + '. The 10:1 and Kuchera maps track new snowfall separately.';
      }
      put('coreGuide', summary);
      element('coreGuide').hidden = false;
    }
    const [firstProfile, nextLaunch] = p.extension?.profile_join || [];
    if (horizon === 84 && firstProfile <= 60 && nextLaunch > 60) {
      put('airTiming', 'For this run, upper-air maps and soundings transition from the corrected forecast at hour ' +
        firstProfile + ' to the extended forecast at hour ' + nextLaunch +
        ', the next scheduled balloon launch time. The forecast uses only observations available at the start of this run.');
      element('airTiming').hidden = false;
    }
    if (p.echo_evolution?.last === 12) {
      put('radarTitle', 'Echo formation, motion and decay');
      for (const h of record.completed_fxx) {
        const cells = o.echo_changes?.[h]?.reflectivity;
        if (cells) addRow('echoChangeRows', ['+' + h, count(cells.formation), count(cells.decay), count(cells.matched)]);
      }
      element('echoChanges').hidden = !element('echoChangeRows').children.length;
      const detail = p.echo_evolution.detail
        ? ' FART follows fine features from the initial radar scan along the estimated storm tracks. Their influence fades with time and where the forecast suggests rapid growth or decay. Sharp edges do not imply precise storm locations.' : '';
      put('radarMethod', 'Hour zero shows radar observations. For each of the next 12 hours, FART estimates how strong the echoes could be, including the chance of clear air. It uses recent scans, storm motion and its own forecasts of moisture, temperature and winds aloft. Echoes can form where the initial scans were clear, intensify, weaken or disappear.' + detail + ' Exact storm locations and timing become more uncertain farther out.');
      put('radarForecast', 'Base, composite and 1 km reflectivity and echo type continue through hour 12. Echo tops, hail, integrated liquid and infrared imagery use shorter motion forecasts through hour 3. Unmeasured areas remain blank.');
      if (p.echo_domain?.domain === 'continental') {
        const sky = p.echo_domain.uses_satellite
          ? 'FART uses two GOES infrared and water vapor scans to estimate cloud motion, cooling and the positions of individual bands. Near stations it gives the cloud signal less weight as the forecast advances. Far from land stations it relies more on the satellite measurements.'
          : 'The paired satellite scans were unavailable for this run. Estimates far from reporting stations are especially uncertain.';
        const tracking = p.echo_domain.uses_radar
          ? ' Where recent radar scans overlap, FART also tracks individual echoes. It preserves stronger predicted cores as long as the storm forecast supports them. Radar influence fades toward the edge of reliable coverage.'
          : ' This run had too little radar coverage to track echoes.';
        put('radarMethod', 'Hour zero shows observations where available. Hours 1–12 simulate echoes across the continental grid, including over water. ' +
          sky + ' Near stations the forecast also uses FART’s predicted temperature, moisture and winds.' +
          tracking + ' Echoes can form, strengthen, weaken and disappear. Storm timing and location grow less certain with time.');
        put('radarForecast', 'FART simulates base, composite and 1 km reflectivity and echo type through hour 12. Echo tops, hail, integrated liquid and infrared imagery keep their shorter coverage through hour 3.');
        put('radarEdges', 'Inside the forecast area, blank spaces on a simulated reflectivity map mean the forecast is below 5 dBZ. On the observed first frame a blank area can also mean the radar did not sample it. Echoes beyond radar range are less certain.');
      }
    }
    if (!national && horizon === 48) {
      const nationalHours = latest.plains?.horizon === 84 ? 84 : 60;
      put('nationalHorizon', nationalHours);
      const available = latest.plains?.domain === 'conus' && latest.completed_fxx?.length;
      if (available) {
        put('nationalStatus', 'Available');
        put('nationalDetails', 'The latest version covers the Lower 48 and Washington, DC on a 3 km grid. The maps and scores below are for an earlier 48-hour regional run.');
        put('nationalLink', 'Open national guide ↗');
        element('nationalLink').href = '/static/plains.html?run=' + latest.run_id;
      }
      element('nationalUpdate').hidden = false;
    }
    const extended = national && p.map_domain === 'continental';
    put('domainLabel', extended
      ? 'the Lower 48, DC, parts of Canada and Mexico, and nearby waters on a 3 km grid'
      : national ? 'the lower 48 and Washington, DC on a 3 km grid' : 'Nebraska, Iowa, Kansas and Missouri');
    element('extendedArea').hidden = !extended;
    element('extendedTerrain').hidden = !extended;
    put('region', extended ? 'Forecast area' : national ? 'Lower 48' : 'Four states');
    const region = element('liveRegion');
    region.add(new Option(national ? 'All stations' : 'All four states', 'all'));
    for (const code of p.states || ['NE','IA','KS','MO']) {
      if (Object.hasOwn(stateNames, code)) region.add(new Option(stateNames[code], code));
    }
    if (o.cwop) {
      const c = o.cwop;
      const info = c.available ? count(c.accepted) + ' CWOP locations passed checks against nearby stations and ASOS airports. ' +
        count(c.temperature) + ' reported usable temperatures and ' + count(c.humidity) + ' reported usable humidity.' +
        (c.pressure ? ' For ' + count(c.pressure) + ' instruments, we measured the three-hour change in altimeter setting. Comparing each barometer with its earlier reading reduces the effect of a fixed calibration error.' : '') +
        ' Individual home locations stay private.' : 'CWOP reports were unavailable for this run.';
      put('cwopInputs', info);
      element('cwopInputs').hidden = false;
    }
    const url = '/rendered/plains/' + record.run_id + '/';
    const revision = national ? '?v=' + encodeURIComponent(p.version) : '';
    element('observations').href = url + 'observations.json' + revision;
    element('full').href = url + 'verification.json' + revision;
    element('map').href += '&run=' + record.run_id;
    element('pointLink').href += '?run=' + record.run_id;
    put('issue', stamp(record.init_time));
    put('version', p.version + ' · ' + record.parameters.length + ' layers');
    if (o.recent_errors) {
      const status = o.recent_errors;
      const description = status.applied
        ? 'This run matched ' + count(status.pairs) + ' temperature reports with predictions from ' +
          count(status.issues) + (status.issues === 1 ? ' earlier run.' : ' earlier runs.')
        : 'This run has no matching earlier forecasts yet.';
      put('recentHistory', description + ' The short-term adjustment learns from recent misses at nearby stations. It uses up to 48 hours of history and fades out by forecast hour 27. The scores labeled “Before learning” already include this adjustment.');
      element('recentHistory').hidden = false;
    }
    put('surface', count(o.surface));
    put('regional', count(o.regional) + ' in the region');
    put('gauge', count(o.gauges) + ' reporting gauges in the forecast area');
    put('balloons', count(o.balloons));
    put('launch', o.balloon_cycle.slice(11, 13) + 'Z launch cycle');
    if (p.air_networks) {
      const pressure = [925,850,700,500,400,300,250,200];
      const adjustments = [];
      for (const [index, label] of ['temperature and moisture', 'wind', 'height'].entries()) {
        const selected = pressure.filter((mb, i) => p.pressure_calibration?.[i]?.[index]);
        if (selected.length) {
          const where = selected.length === pressure.length ? 'all eight levels' : selected.join(', ') + ' mb';
          adjustments.push('Adjusted ' + label + ' at ' + where + '.');
        }
      }
      // The old four-member metadata counted the second set separately.
      const airCount = p.air_networks === 4 && p.air_v2?.members === 4 ? 8 : p.air_networks;
      let text = count(airCount) + (airCount === 1 ? ' network estimates' : ' networks estimate') +
        ' how the balloon profiles evolve every 12 hours.';
      if (adjustments.length) text += ' We checked each adjustment on weeks of balloon measurements kept out of its fit. ' +
        adjustments.join(' ');
      put('profileGuide', text);
      element('profileGuide').hidden = false;
    }
    put('radars', count(o.radars));
    put('area', o.radar_coverage ? pct(o.radar_coverage) + ' of map covered' : 'No radar layer');
    if (o.doppler_sites) {
      put('velocityInputs', count(o.doppler_sites) + ' radars provided ' + count(o.doppler_levels) +
        ' local wind estimates. We calculate them from measured radial speeds. The adjustment fades by hour ' +
        o.doppler_last + ' and only applies near the reporting radar. Birds and uneven radar coverage can distort these readings.');
      element('velocityInputs').hidden = false;
    } else if (p.profiles) {
      put('velocityInputs', (o.doppler_sites === 0
        ? 'No radar wind profiles passed the quality checks for this run.'
        : 'The Doppler wind adjustment is off for this run.') +
        ' The count refers only to winds estimated from radar. Weather balloon reports are counted separately.');
      element('velocityInputs').hidden = false;
    }
    put('goes', o.satellite_end ? o.satellite_end.slice(11, 16) + 'Z' : '—');
    put('bands', o.satellite_end ? 'IR and water vapor' : 'No satellite data');
    const modules = p.components || [];
    const feeds = [];
    if (modules.includes('radar') && o.radar_coverage) feeds.push('radar through hour 3');
    if (modules.includes('satellite') && o.satellite_end) feeds.push('infrared through hour 12');
    if (modules.includes('glm') && o.glm_end) feeds.push('GOES lightning through hour 3');
    put('inputs', feeds.length ? 'FART can adjust surface conditions and event probabilities using ' +
      feeds.join(' and ') + ' where observations and skill checks allow.' +
      (p.echo_evolution?.last === 12 ? ' The separate reflectivity forecast runs through hour 12.' : '') : '');
    element('echoGuide').hidden = !modules.includes('echo');
    const scan = o.volume_coverage?.[0];
    element('volumeGuide').hidden = !(scan?.reflectivity >= 0.2);
    if (scan?.reflectivity >= 0.2) {
      const low = scan.refl_1km >= 0.2 ? ' and ' + pct(scan.refl_1km) + ' at 1 km above ground' : '';
      put('volumeCoverage', count(o.volume_sites) + ' radars sampled ' + pct(scan.reflectivity) +
        ' of the Lower 48 for composite reflectivity' + low + ' at initialization.');
    }
    element('gustGuide').hidden = !p.gusts?.length;
    element('strengthGuide').hidden = !p.strength?.includes('echo_p90');
    element('echoWindowGuide').hidden = !p.echo_window?.length;
    element('flashGuide').hidden = !modules.includes('flash');
    element('activityGuide').hidden = !p.activity?.includes('lightning');
    const adjusted = (p.cloud_adjustments || []).flatMap((w, i) => w > 0 ? ['+' + (i + 1) + 'h'] : []);
    if (adjusted.length) {
      put('cloudGuide', 'At ' + adjusted.join(', ') +
        ', a neural network trained on GOES observations adjusts the infrared forecast where both bands are available. ' +
        'It estimates how the brightness temperature may change as clouds move.');
      element('cloudGuide').hidden = false;
    }
    if (p.tracking_hours?.length) {
      const hours = p.tracking_hours.map(h => '+' + h + 'h').join(', ');
      put('trackingGuide', 'At ' + hours + ', a neural network adjusts radar motion using recent base reflectivity. ' +
        'It can adjust strength during the first two hours. This loop only tracks existing echoes and can miss new storms.');
      element('trackingGuide').hidden = false;
    }
    element('phaseGuide').hidden = !p.phase?.length;
    const radarCells = Object.entries(o.phase_radar_cells || {}).filter(([, n]) => n > 0);
    if (radarCells.length) {
      const coverage = radarCells.map(([h, n]) => '+' + h + 'h · ' + pct(n / p.cells));
      put('phaseEchoGuide', 'Radar helped estimate the chance of falling precipitation over these shares of the map. ' +
        coverage.join(', ') + '. The adjustment leaves the relative odds of each type unchanged.');
      element('phaseEchoGuide').hidden = false;
    }
    element('intervalGuide').hidden = !p.interval?.length;
    element('dailyGuide').hidden = !p.daily?.length;
    element('depthGuide').hidden = !p.snow?.length;
    element('waterGuide').hidden = !p.snow?.includes('weasd');
    element('heavyGuide').hidden = !p.precip?.includes('rain_ge010');
    element('winterGuide').hidden = !p.precip?.includes('prob_ice');
    element('comparisonGuide').hidden = !p.comparisons?.includes('vort_500mb');
    element('inflowGuide').hidden = !p.inflow?.includes('efhl');
    element('ceilingGuide').hidden = !p.ceiling?.includes('ceil');
    element('accumulatedSnowGuide').hidden = !p.winter?.includes('kuchera_24hr');
    element('wetDayGuide').hidden = p.wet_day?.field !== 'pop_24h';
    element('winterCheck').hidden = p.version !== 'fart-conus-core-1';
    if (o.buoys) {
      put('buoyInputs', o.buoys.used
        ? count(o.buoys.available) + ' NOAA buoys supplied offshore weather reports from the Pacific and the Gulf. ' +
          'Changes in pressure, temperature, dew point and wind can shift day-two temperatures by up to 1.25°F.'
        : 'Too few offshore measurements were available to adjust day-two temperatures.');
      element('buoyInputs').hidden = false;
    }
    if (o.coop) {
      const detail = o.coop.used ? count(o.coop.depth) +
        ' cooperative snow depths reported by ' + stamp(o.coop.through) +
        '. Locations on the observation map show the nearest forecast cell.' :
        'Cooperative snow depth coverage was too sparse to use for this run.';
      put('coopInputs', detail);
      element('coopInputs').hidden = false;
    }
    if (o.road_sites && o.road_leads?.length) {
      const last = o.road_leads.at(-1);
      put('roadInputs', count(o.road_sites) + ' additional roadside air sensors helped fill gaps between airports ' +
        (last === 0 ? 'at initialization.' : 'through hour ' + last + '.') +
        ' Each instrument is checked against nearby reports and its own history.');
      element('roadInputs').hidden = false;
    } else {
      element('roadInputs').hidden = true;
    }
    if (o.rural_sites && o.rural_leads?.length) {
      const last = o.rural_leads.at(-1);
      put('ruralInputs', count(o.rural_sites) + ' rural air sensors sent measurements by satellite. ' +
        'These reports were 15 to 75 minutes old. They contributed ' +
        (last === 0 ? 'at initialization.' : 'through hour ' + last + '.'));
      element('ruralInputs').hidden = false;
    } else {
      element('ruralInputs').hidden = true;
    }
    element('sources').hidden = false;
    if (p.network) document.dispatchEvent(new CustomEvent('plains:run', {detail: record}));
    element('trainingGuide').hidden = !national;
    const report = p.evaluation;
    if (p.preview) {
      put('edition', 'Experimental preview');
      put('evalHeading', 'Preview · calibration checks');
    }
    put('sample', count(report.starts) + ' forecast starts · ' + count(report.sites) + ' stations · ' +
      date(report.first) + ' to ' + date(report.last));
    communitySkill(report.cwop);
    additionalChecks(report);
    drawChart(report);
    const years = p.training.map(m => new Date(m.start).getUTCFullYear());
    const ends = p.training.map(m => new Date(Date.parse(m.end_exclusive) - 1).getUTCFullYear());
    const span = Math.min(...years) === Math.max(...ends) ? String(years[0]) : Math.min(...years) + '–' + Math.max(...ends);
    put('period', 'Network training covered ' + span + '. Calibration used observations from ' +
      date(p.calibration.first) + ' through ' + date(p.calibration.last) +
      (p.preview ? '. Preview scores include the calibration period. These development checks do not measure performance on new weather. Use extra caution with precipitation amounts.' :
        '. These scores use later weather, held out from training and calibration. The main comparison measures the gridded forecast before radar, satellite and live corrections. Some reports in the historical archive may have arrived too late to use in real time.'));
    element('skill').hidden = false;
    if (national && location.hash === '#trainingGuide') {
      const guide = element('trainingGuide');
      guide.open = true;
      guide.scrollIntoView({block: 'start'});
    }
    learning(p.learning);
  }

  async function load(url) {
    const response = await fetch(url, {cache: 'no-store'});
    if (!response.ok) throw new Error('Run data unavailable');
    return response.json();
  }

  async function start() {
    try {
      const runs = await load('/api/runs?model=plains');
      const ready = runs.filter(r => (r.is_complete || r.completed_fxx?.length) && /^\d{10}$/.test(r.run_id));
      let run = ready.find(r => r.run_id === requested);
      let record;
      // A newly published run may be available before the cached list updates.
      if (!run && /^\d{10}$/.test(requested)) {
        try {
          const fresh = await load('/api/runs/plains/' + requested);
          if (fresh.run_id === requested && (fresh.is_complete || fresh.completed_fxx?.length) && fresh.plains) {
            record = fresh;
            run = fresh;
          }
        } catch {
          // Fall back to a known complete run when the link has expired.
        }
      }
      if (!run && !ready.length) throw new Error('No completed runs');
      if (requested && !run) {
        warning('That run has expired. Showing the latest available run.');
      }
      run = run || ready[0];
      if (!record) record = await load('/api/runs/plains/' + run.run_id);
      if (record.run_id !== run.run_id || !record.plains || !(record.is_complete || record.completed_fxx?.length)) {
        throw new Error('Unknown run');
      }
      show(record, ready[0] || record);
      if (!record.is_complete) {
        warning('Updating · Maps ready through hour ' + record.completed_fxx.at(-1) +
          ' of ' + record.plains.horizon + '. The map viewer adds new hours automatically.');
      }
      mapBrowser(record);
      extensionScores(record);
      if (Date.now() - Date.parse(record.init_time) >= 3 * 3600000) {
        warning('This forecast is more than three hours old. Check the run time before using it.');
      }
    } catch (error) {
      put('issue', 'Run unavailable');
      warning('Could not retrieve this forecast. Reload for the latest data and scores.');
    }
  }
  start();
})();
