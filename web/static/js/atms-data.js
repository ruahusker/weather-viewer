'use strict';

/** Pure data functions shared between the ATMS page and offline tests. */
const ATMSData = (() => {
  const REGION = Object.freeze({ west: -160, east: -65, north: 56, south: 22 });
  const WORDS = 10;
  const BLOCK = 1 << 18;
  const RAD = Math.PI / 180;
  const KM_PER_DEGREE = 6371 * RAD;
  const COLUMNS = ['lon100', 'lat100', 'zenith100', 'bt18_100', 'bt19_100',
    'bt20_100', 'bt21_100', 'bt22_100', 'start_second', 'end_second'];
  const SATELLITES = Object.freeze({ n20: 'NOAA-20', n21: 'NOAA-21' });
  const OFFSETS = Object.freeze([7.0, 4.5, 3.0, 1.8, 1.0]);
  const TIME = 3600;
  const mercator = (lat) => Math.asinh(Math.tan(lat * RAD)) / RAD;
  const Y0 = mercator(REGION.north);
  const Y1 = mercator(REGION.south);
  const SPAN = REGION.east - REGION.west;
  const seconds = (value) => Date.parse(value) / 1000;

  function check(test, label) {
    if (!test) throw new Error('Invalid ATMS ' + label);
  }

  /** Reject unrelated files and invalid clocks before making a request. */
  function inventory(raw) {
    check(raw && raw.version === 1 && Array.isArray(raw.columns)
      && raw.columns.join(',') === COLUMNS.join(','), 'index schema');
    const generated = seconds(raw.generated);
    check(Number.isFinite(generated) && Array.isArray(raw.observations)
      && raw.observations.length <= 72, 'index');
    const used = new Set();
    const records = raw.observations.map((entry) => {
      const { satellite, epoch, file, count } = entry;
      const first = seconds(entry.first);
      const last = seconds(entry.last);
      const updated = seconds(entry.updated);
      const id = /^(n20|n21)-(\d{10})-([0-9a-f]{16})\.bin$/.exec(file);
      check(id && id[1] === satellite && Number.isInteger(epoch) && epoch % TIME === 0
        && new Date(1000 * epoch).toISOString().replace(/\D/g, '').slice(0, 10) === id[2]
        && !used.has(id[1] + id[2]), 'file identity');
      check(first >= epoch && last > first && last <= epoch + TIME + 60
        && last <= updated && updated <= generated, 'pass time');
      check(Number.isInteger(count) && count > 0 && count < BLOCK, 'sample count');
      used.add(id[1] + id[2]);
      return { satellite, epoch, file, count, first, last, updated, digest: id[3] };
    });
    return { generated, records: records.sort((a, b) => a.first - b.first) };
  }

  /** A satellite pass may span a UTC hour or midnight. Keep sensors distinct. */
  function passes(records) {
    const result = [];
    for (const sat of Object.keys(SATELLITES)) {
      let last = null;
      for (const r of records.filter((item) => item.satellite === sat)) {
        if (!last || r.first - last.last > 900) {
          last = { id: r.file.slice(0, 14), satellite: sat, first: r.first,
            last: r.last, count: 0, records: [] };
          result.push(last);
        }
        last.last = Math.max(last.last, r.last);
        last.records.push(r);
        last.count += r.count;
      }
    }
    return result.sort((a, b) => b.last - a.last);
  }

  /** DataView makes the little-endian wire format independent of host byte order. */
  function unpack(meta, buffer) {
    check(buffer.byteLength === meta.count * WORDS * 2, 'file length');
    const view = new DataView(buffer);
    const words = new Uint16Array(view.byteLength / 2);
    for (let p = 0; p < words.length; p += WORDS) {
      const x = view.getInt16(2 * p, true);
      words[p] = x;
      for (let k = 1; k < WORDS; k++) words[p + k] = view.getUint16((p + k) * 2, true);
      check(x >= 100 * REGION.west && x <= 100 * REGION.east
        && words[p + 1] >= 100 * REGION.south && words[p + 1] <= 100 * REGION.north
        && words[p + 2] <= 5500, 'beam geometry');
      for (let k = 3; k < 8; k++) {
        check(words[p + k] >= 6500 && words[p + k] <= 33000, 'temperature');
      }
      const start = meta.epoch + words[p + 8];
      const end = meta.epoch + words[p + 9];
      check(start >= Math.floor(meta.first) && start < meta.epoch + TIME
        && end <= Math.ceil(meta.last) && end > start && end - start <= 61, 'measurement interval');
    }
    return { meta, words };
  }

  const longitude = (word) => (word - 65536) / 100;

  /**
   * Rasterize representative sample areas in Web Mercator. The nearest beam
   * wins within each overpass. Newer overpasses win overlaps. A capped radius
   * leaves gaps transparent. No averaging temperatures or extrapolating across
   * passes. An owner index keeps color, time and pointer queries in agreement.
   */
  function mosaic(pieces, since, until, width = 2360) {
    check(Number.isInteger(width) && width >= 96 && width <= 3000, 'image width');
    check(pieces.length <= 72 && until > since, 'time range');
    const height = Math.round((Y0 - Y1) / SPAN * width);
    const sx = width / SPAN;
    const sy = height / (Y0 - Y1);
    const owners = new Uint32Array(width * height);
    const cost = new Float32Array(owners.length).fill(Infinity);
    let first = Infinity;
    let last = -Infinity;
    let count = 0;
    const sources = new Set();
    const sorted = [...pieces].sort((a, b) => a.meta.first - b.meta.first);
    const groups = passes(sorted.map((piece) => piece.meta));
    const order = new Map();
    groups.forEach((pass, rank) => {
      pass.records.forEach((meta) => order.set(meta.file, rank));
    });
    for (let b = 0; b < sorted.length; b++) {
      const { meta, words } = sorted[b];
      const priority = order.get(meta.file) * 2048;
      for (let p = 0, j = 0; p < words.length; p += WORDS, j++) {
        const start = meta.epoch + words[p + 8];
        const end = meta.epoch + words[p + 9];
        if (start < since || end > until) continue;
        const lat = words[p + 1] / 100;
        const x = (longitude(words[p]) - REGION.west) * sx - 0.5;
        const y = (Y0 - mercator(lat)) * sy - 0.5;
        const km = Math.cos(lat * RAD) * KM_PER_DEGREE;
        // These are display cells around 16 km samples, never a footprint
        // retrieval. Allow for scan spreading, and stop at 18 km.
        const radius = Math.min(18, 11.5 / Math.cos(words[p + 2] / 100 * RAD));
        const reach = radius * Math.max(sx, sy) / km;
        const left = Math.max(0, Math.ceil(x - reach));
        const right = Math.min(width - 1, Math.floor(x + reach));
        const top = Math.max(0, Math.ceil(y - reach));
        const bottom = Math.min(height - 1, Math.floor(y + reach));
        const key = b * BLOCK + j + 1;
        let plotted = false;
        for (let v = top; v <= bottom; v++) {
          const dy = (v - y) * km / sy;
          for (let u = left; u <= right; u++) {
            const dx = (u - x) * km / sx;
            const dist2 = dx * dx + dy * dy;
            if (dist2 > radius * radius) continue;
            const pos = v * width + u;
            if (priority + dist2 < cost[pos]) {
              owners[pos] = key;
              cost[pos] = priority + dist2;
              plotted = true;
            }
          }
        }
        if (plotted) {
          count++;
          sources.add(meta.satellite);
          first = Math.min(first, start);
          last = Math.max(last, end);
        }
      }
    }
    return { width, height, owners, pieces: sorted, count, first, last, sources: [...sources] };
  }

  function idAt(grid, lat, lon) {
    if (!grid || !(lon >= REGION.west && lon <= REGION.east
      && lat >= REGION.south && lat <= REGION.north)) return 0;
    const x = Math.min(grid.width - 1, Math.floor((lon - REGION.west) / SPAN * grid.width));
    const y = Math.min(grid.height - 1, Math.floor((Y0 - mercator(lat)) / (Y0 - Y1) * grid.height));
    return grid.owners[y * grid.width + x];
  }

  function reading(grid, id) {
    if (!id) return null;
    const part = Math.floor((id - 1) / BLOCK);
    const p = ((id - 1) % BLOCK) * WORDS;
    const { words, meta } = grid.pieces[part];
    return {
      id,
      lon: longitude(words[p]), lat: words[p + 1] / 100, zenith: words[p + 2] / 100,
      temperatures: Array.from(words.subarray(p + 3, p + 8), (word) => word / 100),
      start: meta.epoch + words[p + 8], end: meta.epoch + words[p + 9],
      satellite: meta.satellite,
    };
  }

  /** Table entries are evenly spaced on the legend, with explicit data breaks. */
  const PALETTES = {
    temperature: {
      breaks: [200, 225, 238, 248, 258, 268, 278, 288, 300],
      colors: ['#ebe7ff', '#aa80fa', '#5048cd', '#157dd9', '#1ec9d4',
        '#8ee1ae', '#f7d76d', '#ef8543', '#c53d50'],
    },
    age: {
      breaks: [0, 1, 2, 4, 6, 9, 12, 18, 24],
      colors: ['#fff3b4', '#f4c875', '#6ce5ae', '#14bac7', '#2481bd',
        '#4a58aa', '#653a89', '#4c365d', '#332c42'],
    },
  };

  function palette(age, hours) {
    if (!age) return PALETTES.temperature;
    const { breaks, colors } = PALETTES.age;
    const n = breaks.findIndex((v) => v >= hours);
    return n < 0 ? PALETTES.age : { breaks: breaks.slice(0, n + 1), colors: colors.slice(0, n + 1) };
  }

  function rampIndex(value, breaks) {
    if (value <= breaks[0]) return 0;
    for (let k = 1; k < breaks.length; k++) {
      if (value <= breaks[k]) return k - 1 + (value - breaks[k - 1]) / (breaks[k] - breaks[k - 1]);
    }
    return breaks.length - 1;
  }

  /** Color each beam once before expanding to pixels, leaving gaps fully clear. */
  function colorize(grid, channel, age, hours, now) {
    const { colors, breaks } = palette(age, hours);
    const lut = colors.map((hex) => [1, 3, 5].map((pos) => parseInt(hex.slice(pos, pos + 2), 16)));
    const rgba = new Uint8ClampedArray(grid.owners.length * 4);
    const pixels = new Uint32Array(rgba.buffer);
    const tables = grid.pieces.map(({ meta, words }) => {
      const bytes = new Uint8ClampedArray(meta.count * 4);
      for (let j = 0, p = 0; j < meta.count; j++, p += WORDS) {
        const value = age ? (now - meta.epoch - words[p + 8]) / TIME : words[p + channel - 15] / 100;
        const offset = rampIndex(value, breaks);
        const i = Math.min(Math.floor(offset), colors.length - 2);
        const frac = offset - i;
        for (let c = 0; c < 3; c++) {
          bytes[j * 4 + c] = lut[i][c] * (1 - frac) + lut[i + 1][c] * frac;
        }
        bytes[j * 4 + 3] = 255;
      }
      return new Uint32Array(bytes.buffer);
    });
    for (let i = 0; i < pixels.length; i++) {
      const k = grid.owners[i] - 1;
      if (k >= 0) pixels[i] = tables[Math.floor(k / BLOCK)][k % BLOCK];
    }
    return rgba;
  }

  return { REGION, SATELLITES, OFFSETS, COLUMNS, inventory, passes, unpack, mosaic, idAt,
    reading, palette, rampIndex, colorize };
})();

if (typeof module !== 'undefined' && module.exports) module.exports = ATMSData;

