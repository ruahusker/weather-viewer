'use strict';
const assert = require('node:assert/strict');
const test = require('node:test');
const D = require('../web/static/js/atms-data.js');

const epoch = Date.UTC(2026, 11, 25, 23) / 1000;
const iso = (time) => new Date(time * 1000).toISOString();
function entry(sensor, h, s, e, count = 1) {
  const start = epoch + h * 3600;
  const hour = iso(start).replace(/\D/g, '').slice(0, 10);
  return { satellite: sensor, epoch: start, count,
    first: iso(start + s), last: iso(start + e), updated: iso(start + e + 360),
    file: sensor + '-' + hour + '-0123456789abcdef.bin' };
}

function records(input) {
  return D.inventory({
    version: 1, columns: D.COLUMNS, generated: iso(epoch + 21000),
    observations: input,
  }).records;
}

function data(values) {
  const buf = new ArrayBuffer(2 * values.length);
  const view = new DataView(buf);
  values.forEach((v, i) => view.setUint16(i * 2, v, true));
  return buf;
}

const base = [-9950, 4000, 1750, 28100, 27300, 26500, 25900, 25000, 32, 65];

test('swath crossing midnight is one pass, with separate satellite IDs', () => {
  const entries = records([entry('n20', 1, 8, 45), entry('n21', 1, 55, 87),
    entry('n20', 0, 3575, 3608), entry('n20', 3, 0, 45)]);
  const passes = D.passes(entries);
  assert.equal(passes.length, 3);
  assert.equal(passes[0].satellite, 'n20');
  assert.equal(passes[2].count, 2);
  assert.equal(passes[2].first, epoch + 3575);
  assert.equal(passes[2].last, epoch + 3645);
});

test('only time and sensor matched binary assets can be requested', () => {
  const a = entry('n20', 0, 32, 65);
  for (const r of [
    { ...a, file: '../' + a.file }, { ...a, satellite: 'n21' },
    { ...a, epoch: a.epoch + 3600 }, { ...a, count: 0 },
    { ...a, last: a.first }, { ...a, updated: iso(epoch + 30000) },
  ]) assert.throws(() => records([r]), /Invalid/);
  assert.throws(() => records([a, a]), /Invalid/);
  assert.throws(() => D.inventory({ version: 2 }), /Invalid/);
});

test('wrong lengths, sensors, positions, temperatures and times fail closed', () => {
  const m = records([entry('n20', 0, 32, 65)])[0];
  assert.throws(() => D.unpack(m, data(base.slice(1))), /length/);
  for (const [i, v] of [[0, 100], [1, 0], [2, 5501], [5, 65000], [8, 12], [9, 70]]) {
    const values = base.slice();
    values[i] = v;
    assert.throws(() => D.unpack(m, data(values)), /Invalid/);
  }
});

test('measured channel order, observation time and empty space are preserved', () => {
  const p = D.unpack(records([entry('n20', 0, 32.8, 64.9)])[0], data(base));
  const m = D.mosaic([p], epoch, epoch + 80);
  const id = D.idAt(m, 40, -99.5);
  const r = D.reading(m, id);
  assert.equal(r.lon, -99.5);
  assert.equal(r.lat, 40);
  assert.equal(r.zenith, 17.5);
  assert.equal(r.start, epoch + 32);
  assert.equal(r.end, epoch + 65);
  assert.deepEqual(r.temperatures, [281, 273, 265, 259, 250]);
  assert.equal(D.idAt(m, 40, -99.2), 0);
  assert.equal(D.idAt(m, 56.1, -99.5), 0);
  assert.equal(D.reading(m, 0), null);
  const pos = m.owners.indexOf(id) * 4;
  const out = D.colorize(m, 18, false, 12, epoch + 3600);
  const other = D.colorize(m, 22, false, 12, epoch + 3600);
  assert.equal(out[3], 0);
  assert.equal(out[pos + 3], 255);
  assert.notDeepEqual(out.slice(pos, pos + 4), other.slice(pos, pos + 4));
  const age = D.colorize(m, 18, true, 12, epoch + 32);
  assert.deepEqual(Array.from(age.slice(pos, pos + 4)), [255, 243, 180, 255]);
});

test('overlap favors the newest pass, then the closest beam within a pass', () => {
  const [a, b] = records([entry('n20', 0, 32, 65), entry('n21', 1, 32, 65, 2)]);
  const x = D.unpack(a, data(base));
  const y = D.unpack(b, data([ -9946, ...base.slice(1), -9942, ...base.slice(1) ]));
  for (const order of [[x, y], [y, x]]) {
    const m = D.mosaic(order, epoch, epoch + 3700);
    const r = D.reading(m, D.idAt(m, 40, -99.5));
    assert.equal(r.satellite, 'n21');
    assert.equal(r.lon, -99.46);
    assert.equal(r.start, epoch + 3632);
    assert.equal(D.reading(m, D.idAt(m, 40, -99.40)).lon, -99.42);
  }
  assert.equal(D.mosaic([x], epoch + 33, epoch + 80, 200).count, 0);
  assert.equal(D.mosaic([x], epoch, epoch + 64, 200).count, 0);
});

test('legend ticks are exactly the displayed data breaks', () => {
  for (const age of [false, true]) for (const hours of [6, 12, 24]) {
    const { breaks, colors } = D.palette(age, hours);
    assert.equal(breaks.length, colors.length);
    if (age) assert.equal(breaks.at(-1), hours);
    assert.equal(D.rampIndex(-50, breaks), 0);
    assert.equal(D.rampIndex(350, breaks), colors.length - 1);
    breaks.forEach((v, i) => assert.equal(D.rampIndex(v, breaks), i));
  }
});
