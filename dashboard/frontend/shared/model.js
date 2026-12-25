// Calculations with no drawing in them, so tests/test_dashboard.py can check them against the notebooks.

// Q3 model: a logistic regression per driver, then the chances of one race are scaled to add up to 1.
function winChances(rows, model, scaling) {
  const raw = rows.map(row => {
    let sum = model.intercept;
    model.inputs.forEach((name, i) => { sum += model.coef[i] * (row[name] - scaling.mean[name]) / scaling.std[name]; });
    return 1 / (1 + Math.exp(-sum));
  });
  const total = raw.reduce((a, b) => a + b, 0);
  return raw.map(chance => chance / total);
}

// The starting grid after one driver moves to `place` and the others close up. The real places stay, also if one is empty or shared.
function moveDriver(rows, driver, place) {
  const sorted = [...rows].sort((a, b) => a.grid - b.grid), places = sorted.map(row => row.grid), order = sorted.filter(row => row.driver_id !== driver);
  order.splice(place - 1, 0, sorted.find(row => row.driver_id === driver));
  return order.map((row, i) => ({ ...row, grid: places[i] }));
}

// Seconds needed to reach each point of a corner, from the speed at every point.
function cornerClock(metres, speeds) {
  const clock = [0];
  for (let i = 1; i < metres.length; i++) {
    const speed = (speeds[i] + speeds[i - 1]) / 2 / 3.6;
    clock.push(clock[i - 1] + (metres[i] - metres[i - 1]) / speed);
  }
  return clock;
}

// Value of ys at x, on a straight line between the two nearest xs (xs go up).
function between(xs, ys, x) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let i = 1;
  while (xs[i] < x) i++;
  return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
}

// Average speed of 2 drivers over several passes through a corner, at the metres that every pass of both has.
// passes = [[driver a, driver b], ...] and each driver = [metres, speeds].
function averageTraces(passes) {
  const metres = passes[0][0][0].filter(m => passes.flat().every(([ms]) => ms.includes(m)));
  return [0, 1].map(i => [metres, metres.map(m =>
    passes.reduce((sum, pass) => sum + pass[i][1][pass[i][0].indexOf(m)], 0) / passes.length)]);
}

// The same pair seen from the other driver: every gap changes its sign.
function turnAround(pair) {
  const minus = v => v == null ? null : -v;
  return { ...pair, a: pair.b, b: pair.a,
    habits: pair.habits.map(h => ({ ...h, mean: -h.mean, low: -h.high, high: -h.low })),
    races: pair.races.map(([session, ...gaps]) => [session, ...gaps.map(minus)]) };
}

// All pairs of one driver, always with this driver first, in the order of their races.
function pairsOf(pairs, driver) {
  return pairs.filter(p => p.a === driver || p.b === driver).map(p => p.a === driver ? p : turnAround(p))
    .sort((x, y) => x.races[0][0].localeCompare(y.races[0][0]));
}

// Speeds of both drivers at every turn of the latest of these races. files = race -> turn -> driver -> [metres, speeds],
// owner = race -> pair. Over several races only those count where the turn is at the same place.
function turnSpeeds(sessions, files, corners, owner) {
  const out = {}, main = sessions.at(-1), spot = (s, name) => corners[s]?.find(c => c[0] === name);
  for (const name of Object.keys(files.get(main)).sort((x, y) => x.localeCompare(y, "en", { numeric: true }))) {
    const here = spot(main, name);
    const passes = sessions.filter(s => {
      const there = spot(s, name), speed = files.get(s)[name], { a, b } = owner.get(s);
      return speed?.[a] && speed[b] && (s === main || (here && there && Math.hypot(here[1] - there[1], here[2] - there[2]) < 600));
    }).map(s => [owner.get(s).a, owner.get(s).b].map(id => files.get(s)[name][id]));
    if (!passes.length) continue;
    if (passes.length === 1) { out[name] = { two: passes[0], of: sessions.length > 1 ? "1 race" : null }; continue; }
    const two = averageTraces(passes);
    if (two[0][0].length > 3) out[name] = { two, each: passes, of: `${passes.length} races` };
  }
  return out;
}

// ---------------------------------------------------------------- statistics of the notebooks, for any selection

const MIN_RACES = 5;                                       // the notebooks give no interval below this

const meanOf = values => values.reduce((a, b) => a + b, 0) / values.length;

// 97.5% point of Student's t with df degrees of freedom (series around the normal value)
function t975(df) {
  const z = 1.959963985, p = k => z ** k;
  return z + (p(3) + z) / (4 * df) + (5 * p(5) + 16 * p(3) + 3 * z) / (96 * df ** 2)
    + (3 * p(7) + 19 * p(5) + 17 * p(3) - 15 * z) / (384 * df ** 3)
    + (79 * p(9) + 776 * p(7) + 1482 * p(5) - 1920 * p(3) - 945 * z) / (92160 * df ** 4);
}

// Q1 notebook: mean gap and 95% interval over races. Clear when 0 is outside and most races have the same sign.
function gapOver(values) {
  const n = values.length;
  if (!n) return { n, mean: null };
  const mean = meanOf(values);
  if (n < MIN_RACES) return { n, mean };
  const sd = Math.sqrt(values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / (n - 1)), half = t975(n - 1) * sd / Math.sqrt(n);
  const low = mean - half, high = mean + half, agree = values.filter(v => Math.sign(v) === Math.sign(mean)).length / n;
  return { n, mean, low, high, clear: (low > 0 || high < 0) && agree > .5 };
}

// 95% interval of a mean over calls or laps, counting races, because values of the same race are alike.
// groups = one [sum, count] per race. A t-interval: drawing races again and again is too narrow for few races.
function raceInterval(groups) {
  const n = groups.length;
  if (n < MIN_RACES) return null;
  const count = groups.reduce((t, g) => t + g[1], 0), mean = groups.reduce((t, g) => t + g[0], 0) / count;
  const half = t975(n - 1) * Math.sqrt(n / (n - 1) * groups.reduce((t, g) => t + (g[0] - mean * g[1]) ** 2, 0)) / count;
  return [mean - half, mean + half];
}

// The same for the difference of 2 shares. groups = one [hits a, size a, hits b, size b] per race.
// Gives [b minus a, low, high], or null with fewer than 5 races or fewer than 5 hits on one side.
function shareGap(groups) {
  const n = groups.length, [ka, na, kb, nb] = [0, 1, 2, 3].map(i => groups.reduce((t, g) => t + g[i], 0));
  if (n < MIN_RACES || Math.min(ka, kb) < 5) return null;
  const a = ka / na, b = kb / nb, off = groups.reduce((t, g) => t + ((g[2] - b * g[3]) / nb - (g[0] - a * g[1]) / na) ** 2, 0), half = t975(n - 1) * Math.sqrt(n / (n - 1) * off);
  return [b - a, b - a - half, b - a + half];
}

// [[race, value], ...] -> one [sum, count] per race
function perRace(pairs) {
  const by = new Map();
  for (const [race, value, count = 1] of pairs) { const g = by.get(race) ?? [0, 0]; g[0] += value; g[1] += count; by.set(race, g); }
  return [...by.values()];
}

// Q4 notebook: 95% interval of a share
function shareInterval(hits, n) {
  const p = hits / n, half = 1.96 * Math.sqrt(p * (1 - p) / n);
  return [Math.max(0, p - half), Math.min(1, p + half)];
}

// Round axis values between low and high, about `about` of them
function ticks(low, high, about = 4) {
  const raw = (high - low) / about, size = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(k => k * size).find(s => s >= raw * .75);
  const out = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + 1e-9; v += step) out.push(Math.abs(v) < step / 1e6 ? 0 : +v.toPrecision(8));
  return out;
}
