// Q2: how often a model names each driver, how it gets from a lap to a name, and who it names instead.

const namedLaps = rows => rows.reduce((sum, r) => sum + r[3], 0);
function namedShare(rows, interval = false) {              // share of laps with the right name
  const n = namedLaps(rows), span = n && interval ? raceInterval(perRace(rows.map(r => [r[0], r[1] === r[2] ? r[3] : 0, r[3]])))?.map(v => clamp(v, 0, 1)) : null;
  return { n, share: n ? namedLaps(rows.filter(r => r[1] === r[2])) / n : null, low: span?.[0], high: span?.[1] };
}

// Guessing: 1 of the possible drivers, whose number depends on the track
const chanceOf = (app, rows) => rows.reduce((sum, r) => sum + r[3] / app.data.q2.names[r[0]], 0) / namedLaps(rows);

const learnedRaces = app => app.data.split.races.notebook.filter(r => r[1] !== "test").length;   // of 2021 to 2024

const Q2_MODELS = { cnn: "CNN", logistic: "Logistic regression", forest: "Random forest", profile: "Closest profile", xgboost: "XGBoost" };
const inText = model => model === "xgboost" ? "XGBoost" : `the ${model === "cnn" ? "CNN" : Q2_MODELS[model].toLowerCase()}`;

function identify(app, view) {
  const { q2, drivers, races } = app.data, top = heading(app, view, "Can a model name the driver from one lap?"), grid = make("div", { class: "grid" }, view);
  make("span", { class: "quiet" }, top.tools, "Model");
  const modelBox = make("div", { class: "switch models", role: "group", "aria-label": "Model" }, top.tools);
  const kept = () => q2.named[app.state.model].filter(r => app.keep(r[0]));
  // Drivers who knew their team first, then those in a new team, always in this order
  const GROUPS = [0, 1].map(isNew => [...new Set(q2.named.cnn.map(r => r[1]))].map(id => ({ id, laps: q2.named.cnn.filter(r => r[1] === id) }))
    .filter(d => Number(namedLaps(d.laps.filter(r => r[4])) > namedLaps(d.laps) / 2) === isNew).sort((a, b) => namedShare(b.laps).share - namedShare(a.laps).share).map(d => d.id));

  const each = panel(app, grid, { id: "naming", title: "How often each driver is recognised", tall: 372, everyone: true, draw(box, scope) {
    const plot = wideBox(box);
    let groups = [], chance = q2.chance;
    const redraw = chart(plot, (svg, w, h) => {
      const { driver } = app.state, left = 44, between = 26, bottom = h - 24, y = scale(1, 0, 30, bottom), wide = (w - left - between) / (GROUPS[0].length + GROUPS[1].length);
      yAxis(svg, y, [0, .25, .5, .75, 1], left, w, v => percent(v));
      make("line", { x1: left, x2: w, y1: y(chance), y2: y(chance), stroke: MARK, "stroke-width": 1.2, opacity: .8 }, svg);
      let from = left;
      groups.forEach(({ all, rows }, k) => {
        const to = from + rows.length * wide;
        make("text", { x: from + 4, y: 13, class: "ink" }, svg, `${k ? "New in the team" : "Knew the team before"}: ${all.n ? percent(all.share) : "no test lap"}`);
        if (all.n) make("line", { x1: from, x2: to, y1: y(all.share), y2: y(all.share), stroke: INK, "stroke-width": 1.2, opacity: .7 }, svg);
        rows.forEach((e, i) => {
          const x = from + (i + .5) * wide, own = e.id === driver, g = make("g", { class: `column${driver && !own ? " other" : ""}`, role: "button", tabindex: 0, "aria-label": `${drivers[e.id].full}, ${e.share == null ? "no test lap" : percent(e.share)}` }, svg);
          make("rect", { x: x - wide / 2, y: 22, width: wide, height: h - 22, class: "row", rx: 3 }, g);
          if (e.share != null) estimate(g, { x, y: y(e.share), low: e.low == null ? null : y(e.low), high: e.low == null ? null : y(e.high), colour: own ? app.colour() : INK, filled: true, across: false, r: own ? 6.5 : 5 });
          make("text", { x, y: h - 5, "text-anchor": "middle", class: `code${own ? " strong" : ""}` }, g, wide > 62 ? drivers[e.id].name : drivers[e.id].code);
          const words = `${e.share == null ? "No test lap" : percent(e.share)} ${drivers[e.id].name}\n${count(e.n, "lap")}${e.low == null ? "" : `, 95% interval ${percent(e.low)} to ${percent(e.high)}`}`;
          const on = () => { const r = svg.getBoundingClientRect(); say(app, r.left + x, r.top + (e.share == null ? bottom : y(e.high ?? e.share)), words); }, off = () => say(app, 0, 0, "");
          g.addEventListener("pointerenter", on); g.addEventListener("pointerleave", off); g.addEventListener("focus", () => g.matches(":focus-visible") && on()); g.addEventListener("blur", off);
          const pick = () => app.set({ driver: own ? "" : e.id });
          g.addEventListener("click", pick); g.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } });
        });
        from = to + between;
      });
      make("text", { x: w, y: y(chance) - 7, "text-anchor": "end", class: "halo strong" }, svg, `Guessing ${percent(chance)}`);
    });
    return () => {
      const list = kept();
      chance = chanceOf(app, list);
      groups = GROUPS.map((ids, isNew) => ({ all: namedShare(list.filter(r => r[4] === isNew)), rows: ids.map(id => ({ id, ...namedShare(list.filter(r => r[1] === id), true) })) }));
      scope("The dot is the share of a driver's laps with the right name. The line is the 95% interval over races.\nClick a driver to follow them.");
      redraw();
    };
  },
  table: () => ({ columns: ["model", "season", "race", "driver", "new in the team", "named as", "laps", "correct"], rows: kept().map(r => [Q2_MODELS[app.state.model], String(races[r[0]].season), races[r[0]].event, drivers[r[1]].name, r[4] ? "yes" : "no", drivers[r[2]].name, r[3], r[1] === r[2] ? "yes" : "no"]) }),
  method: () => {
    const list = kept(), all = namedShare(list), right = namedLaps(list.filter(r => r[1] === r[2])), lap = q2.example, learned = learnedRaces(app), tested = new Set(list.map(r => r[0])).size;
    return { idea: "The model studies old seasons, then names the drivers of a new one.",
      steps: [
        { draw: drawRaces([[learned, GREY], [tested, MARK]]), title: "Learn, then test", text: `Grey: ${learned} races from 2021 to 2024 to learn from. Yellow: ${count(tested, "race")} of 2025 to test on.` },
        { sign: "→", draw: drawLine(lap.cnn.signals[0]), title: "Take one [[clean lap]]", text: `Here the speed over one lap of the ${app.raceName(lap.session_id)}. The model is not told who drove it.` },
        { sign: "→", value: drivers[lap.driver_id].name, title: "Give it one name", text: "That lap is named correctly. The panel below shows how." },
        { sign: "→", value: percent(all.share, 1), title: "Count the right names", text: `${right.toLocaleString("en")} of ${count(all.n, "lap")}.` }],
      limits: [`${(q2.clean_laps - q2.test_laps).toLocaleString("en")} more laps are left out: too few earlier laps by that driver or on that track.`, ...(app.state.model === "cnn" ? ["Training the CNN 5 times gives 57% to 62%."] : ["Every track has its own model, which learns only from earlier laps on that track."]), "“Knew the team” means at least one race for it in 2021 to 2024. The intervals are t-intervals over at least 5 races, added here and not in the notebook."] };
  } });

  const how = howPanel(app, grid);

  const instead = panel(app, grid, { id: "instead", title: "Who the model names", tall: 330, wide: 6, draw(box, scope, title) {
    const plot = make("div", { class: "plot" }, box);
    let bars = [];
    const redraw = chart(plot, (svg, w, h) => bars.length ? barRows(svg, w, h, bars) : note(svg, w, h, "No test lap in this selection."));
    return () => {
      const { driver } = app.state, mine = kept().filter(r => r[1] === driver), n = namedLaps(mine), by = new Map();
      mine.forEach(r => by.set(r[2], (by.get(r[2]) ?? 0) + r[3]));
      const names = [...by].sort((a, b) => b[1] - a[1]), rest = names.slice(5).reduce((sum, x) => sum + x[1], 0);
      bars = [...names.slice(0, 5).map(([id, k]) => [drivers[id].name, k / n, id === driver ? app.colour() : GREY]), ...(rest ? [["Everyone else", rest / n, FAINT]] : [])];
      if (!driver) {                                       // nobody chosen: the wrong names that come up most
        const laps = new Map(), wrong = new Map();
        for (const [, real, named, k] of kept()) { laps.set(real, (laps.get(real) ?? 0) + k); if (real !== named) wrong.set(`${real} ${named}`, (wrong.get(`${real} ${named}`) ?? 0) + k); }
        bars = [...wrong].map(([key, k]) => { const [real, named] = key.split(" "); return [`${drivers[real].name} as ${drivers[named].name}`, k / laps.get(real), GREY]; }).sort((a, b) => b[1] - a[1]).slice(0, 6);
      }
      title(driver ? `Who the model names on laps by ${drivers[driver].name}` : "Most common mix-ups");
      scope(!driver ? "The wrong names that come up most.\nThe bar is the share of that driver's laps." : n ? `${count(n, "lap")}, the most frequent names first.` : `${drivers[driver].name} has no test lap here.`);
      redraw();
    };
  } });

  const methods = panel(app, grid, { id: "methods", title: "Compared with other methods", tall: 330, wide: 6, draw(box, scope) {
    legend(box)([["block", MARK, "Right name"], ["glow", MARK, "Among the first 3 names"]]);
    const redraw = chart(make("div", { class: "plot" }, box), (svg, w, h) => {
      const row = Math.min(34, h / q2.methods.length), left = Math.min(150, Math.max(130, w * .3)), x = scale(0, Math.max(...q2.methods.map(m => m[3])), 0, w - left - 112);
      q2.methods.forEach(([name, share, ours, three], i) => {
        const y = (i + .5) * row, colour = ours ? MARK : GREY;
        make("text", { x: 0, y: y + 4.5 }, svg, name);
        make("rect", { x: left, y: y - 5, width: x(three), height: 10, rx: 2, fill: colour, opacity: .25 }, svg);
        make("rect", { x: left, y: y - 5, width: Math.max(2, x(share)), height: 10, rx: 2, fill: colour }, svg);
        make("text", { x: w - 54, y: y + 4.5, "text-anchor": "end", class: "strong" }, svg, percent(share, 1));
        make("text", { x: w, y: y + 4.5, "text-anchor": "end" }, svg, percent(three, 1));
      });
    });
    return () => { scope(`The same ${q2.test_laps.toLocaleString("en")} laps of 2025.\nAbout ${q2.candidates} possible drivers for each lap.`); redraw(); };
  },
  table: () => ({ columns: ["method", "right name", "among the first 3"], rows: q2.methods.map(([name, share, , three]) => [name, share, three]) }),
  method: () => ({ idea: "Every method names the same laps, so the scores can be compared directly.",
    table: [["Method", "What it reads of a lap", "How it decides"],
      ["CNN", "5 signals from the car, at 256 points", "Patterns that it learned from the signals"],
      ["Logistic regression", "4 habits in every [[turn]]", "1 weight per habit, turn and driver"],
      ["Random forest", "The same habits", "The vote of many separate decision trees"],
      ["XGBoost", "The same habits", "Small trees, each correcting the ones before"],
      ["Closest profile", "The same habits", "The driver whose usual habits are nearest"],
      ["CNN, mixed names", "The same signals as the CNN", "Learned from wrong names on purpose, so it should only guess. It does"]] }) });

  return { update() {
    const list = kept(), all = namedShare(list), { driver, model } = app.state, own = namedShare(list.filter(r => r[1] === driver)), [before, fresh] = [0, 1].map(k => namedShare(list.filter(r => r[4] === k)));
    choices(modelBox, Object.entries(Q2_MODELS), model, m => app.set({ model: m }));
    const name = inText(model), who = name[0].toUpperCase() + name.slice(1), guess = `Guessing gets ${percent(chanceOf(app, list), 1)}.`, everyone = `All drivers: ${percent(all.share, 1)} of ${count(all.n, "lap")}. ${guess}`;
    if (driver) top.answer(own.n ? `${who} names ${percent(own.share, 1)} of the laps by ${drivers[driver].name}.` : `${drivers[driver].name} has no test lap here.`, own.n ? everyone : `That needs laps in ${TESTED_YEAR} and enough earlier ones. ${everyone}`);
    else top.answer(`${app.tested() ? `Partly: ${name}` : who} names ${percent(all.share, 1)} of ${count(all.n, "lap")}. ${guess}`,
      before.n && fresh.n ? `In a team the driver knew: ${percent(before.share, 1)}. In a new team: ${percent(fresh.share, 1)}.${model === "cnn" ? " So it partly recognises the car." : ""}` : "");
    [each, how, instead, methods].forEach(p => p.update());
  } };
}

// The method in 3 pictures of one real lap: what the model reads, what it looks for, how it decides.
const SIGNALS = [["Speed", 2.2], ["Throttle", 1], ["Brake", .6], ["Gear", 1], ["Engine", 1]];     // name and height in the picture
const FILTER = { step: 8, sees: 18 };                      // a filter of the last layer moves 8 points at a time and sees 18 to each side

function howPanel(app, view) {
  const { q1, q2, drivers } = app.data, lap = q2.example, { cnn } = lap, last = cnn.signals[0].length - 1, parts = cnn.patterns[0].length;
  const isCnn = () => app.state.model === "cnn", ranked = () => ({ cnn: cnn.share, logistic: lap.logistic.share, forest: lap.forest.share, xgboost: lap.xgboost.share, profile: lap.distance })[app.state.model], name = id => drivers[id].name, seconds = points => points / last * cnn.seconds;
  const points = (t, i) => lap.logistic.weight[t][i] == null ? null : lap.logistic.weight[t][i] * lap.logistic.scaled[t][i];     // what 1 number adds to the score
  const most = Math.max(...q1.habits.flatMap((_, t) => lap.corners.map((_, i) => Math.abs(points(t, i) ?? 0))));
  const busy = cnn.patterns[0].map((_, i) => cnn.patterns.reduce((sum, row) => sum + row[i], 0)), strongest = busy.indexOf(Math.max(...busy));

  return panel(app, view, { id: "how-it-works", title: "How the CNN names a lap", tall: 420, everyone: true, example: true, draw(box, scope, title) {
    const holder = make("div", { class: "steps" }, box), marks = [];
    const steps = [1, 2, 3].map(n => { const step = make("div", { class: "step" }, holder); return { n, head: make("h4", {}, step), plot: make("div", { class: "plot" }, step), text: make("p", {}, step) }; });
    const describe = (step, head, text) => { step.head.replaceChildren(); make("i", {}, step.head, step.n); step.head.append(head); write(app, step.text, text); };
    const mark = i => marks.forEach(move => move(i));

    function follow(svg, w, h, find, words) {              // the pointer marks the same part of the lap in both pictures
      const area = make("rect", { width: w, height: h, fill: "transparent" }, svg), rest = isCnn() ? strongest : null;
      area.addEventListener("pointermove", e => { const r = svg.getBoundingClientRect(), i = find(e.clientX - r.left); mark(i); say(app, e.clientX, r.top, words(i)); });
      area.addEventListener("pointerleave", () => { mark(rest); say(app, 0, 0, ""); });
      mark(rest);
    }
    function overTime(svg, w, h, x) {
      for (const t of ticks(0, cnn.seconds, 3)) make("text", { x: x(t / cnn.seconds * last), y: h - 3, "text-anchor": t ? "middle" : "start" }, svg, `${t} s`);
      follow(svg, w, h, px => clamp(Math.round((px - x(0)) / (x(FILTER.step) - x(0))), 0, parts - 1), i => {
        const from = seconds(Math.max(0, i * FILTER.step - FILTER.sees)), to = seconds(Math.min(last, i * FILTER.step + FILTER.sees));
        return `${from.toFixed(0)} to ${to.toFixed(0)} s\nWhat the filters see for the marked column`;
      });
    }

    function signals(svg, w, h) {
      const x = scale(0, last, 62, w - 1), frame = make("rect", { y: 0, height: h - 22, class: "race-mark" }, svg), tall = (h - 24 - 4 * 9) / SIGNALS.reduce((sum, [, k]) => sum + k, 0);
      let top = 2;
      SIGNALS.forEach(([text, high], k) => {
        const values = cnn.signals[k], y = scale(k === 4 ? Math.min(...values) : 0, Math.max(...values), top + high * tall, top);
        make("text", { x: 0, y: top + high * tall / 2 + 4.5 }, svg, text);
        make("path", { d: line(values.map((_, i) => x(i)), values.map(y)), fill: "none", stroke: INK, "stroke-width": 1.5, "stroke-linejoin": "round" }, svg);
        top += high * tall + 9;
      });
      marks[0] = i => { const from = x(Math.max(0, i * FILTER.step - FILTER.sees)); frame.setAttribute("x", from); frame.setAttribute("width", x(Math.min(last, i * FILTER.step + FILTER.sees)) - from); };
      overTime(svg, w, h, x);
    }

    function patterns(svg, w, h) {
      const x = scale(0, last, 0, w), tall = (h - 24) / cnn.patterns.length, shades = 6, all = cnn.patterns.flat().sort((a, b) => a - b), bright = all[Math.floor(all.length * .98)], cells = Array(shades).fill("");
      const from = i => x(Math.max(0, (i - .5) * FILTER.step)), to = i => i === parts - 1 ? w : x((i + .5) * FILTER.step);
      make("rect", { width: w, height: h - 24, fill: "#1f2329" }, svg);
      cnn.patterns.forEach((row, k) => row.forEach((v, i) => {
        const shade = Math.min(shades, Math.round(v / bright * shades));
        if (shade) cells[shade - 1] += `M${from(i).toFixed(1)} ${(k * tall).toFixed(2)}H${to(i).toFixed(1)}v${tall.toFixed(2)}H${from(i).toFixed(1)}z`;
      }));
      cells.forEach((d, k) => { if (d) make("path", { d, fill: mix("#1f2329", MARK, (k + 1) / shades), "shape-rendering": "crispEdges" }, svg); });
      const frame = make("rect", { y: -1, height: h - 22, fill: "none", stroke: INK, "stroke-width": 1.5 }, svg);
      marks[1] = i => { frame.setAttribute("x", from(i)); frame.setAttribute("width", to(i) - from(i)); };
      overTime(svg, w, h, x);
    }

    function rounds(svg, w, h) {                           // the score of the first 5 drivers after every 5 rounds
      const { rounds: after, path } = lap.xgboost, left = 40, bottom = h - 24, x = scale(0, after.at(-1), left, w - 4), high = Math.max(...path.flatMap(p => p[1])) * 1.08, y = scale(high, 0, 8, bottom);
      yAxis(svg, y, ticks(0, high, 3), left, w, v => percent(v));
      for (const k of [0, 50, 100, 150, 200]) make("text", { x: x(k), y: h - 3, "text-anchor": k === 200 ? "end" : k ? "middle" : "start" }, svg, k || "0 rounds");
      [...path].reverse().forEach(([id, values]) => make("path", { d: line(after.map(x), values.map(y)), fill: "none", stroke: id === ranked()[0][0] ? MARK : GREY, "stroke-width": id === ranked()[0][0] ? 3 : 1.5, "stroke-linejoin": "round" }, svg));
      const rule = make("line", { y1: 8, y2: bottom, stroke: INK, "stroke-width": 1, visibility: "hidden" }, svg), area = make("rect", { width: w, height: h, fill: "transparent" }, svg);
      area.addEventListener("pointermove", e => { const r = svg.getBoundingClientRect(), i = clamp(Math.round((e.clientX - r.left - left) / (x(after[1]) - left)), 0, after.length - 1); rule.setAttribute("x1", x(after[i])); rule.setAttribute("x2", x(after[i])); rule.setAttribute("visibility", "visible"); say(app, e.clientX, r.top, `After ${count(after[i], "round")}\n${path.map(([id, v]) => `${percent(v[i])} ${name(id)}`).join("\n")}`); });
      area.addEventListener("pointerleave", () => { rule.setAttribute("visibility", "hidden"); say(app, 0, 0, ""); });
    }

    function trees(svg, w, h) {                            // one square per tree, coloured by the driver it names
      const all = lap.forest.votes.flatMap(([id, n]) => Array(n).fill(id)), room = h - 24, columns = Math.ceil(Math.sqrt(all.length * w / room)), size = Math.min(w / columns, room / Math.ceil(all.length / columns));
      all.forEach((id, i) => make("rect", { x: i % columns * size + 1, y: Math.floor(i / columns) * size + 1, width: size - 2, height: size - 2, rx: 2, fill: id === ranked()[0][0] ? MARK : GREY }, svg));
      const area = make("rect", { width: w, height: h, fill: "transparent" }, svg);
      area.addEventListener("pointermove", e => { const r = svg.getBoundingClientRect(), column = Math.floor((e.clientX - r.left) / size), id = column < columns ? all[Math.floor((e.clientY - r.top) / size) * columns + column] : null; say(app, e.clientX, r.top, id ? `This tree says ${name(id)}\n${count(lap.forest.votes.find(v => v[0] === id)[1], "tree")} of ${all.length} say so` : ""); });
      area.addEventListener("pointerleave", () => say(app, 0, 0, ""));
    }

    function habits(svg, w, h, k, compare, weighed = false) {       // one dot per turn, in units of the usual spread there, or one bar per turn with its points
      const left = 92, turns = lap.corners, x = scale(-.5, turns.length - .5, left, w), row = (h - 24) / 4, wide = (w - left) / turns.length;
      const frame = make("rect", { y: 0, height: h - 22, width: wide, class: "race-mark", visibility: "hidden" }, svg);
      q1.habits.forEach(([habit], t) => {
        const middle = (t + .5) * row, y = v => middle - clamp(v, -2.5, 2.5) / 2.5 * row * .46;
        make("text", { x: 0, y: middle + 4.5 }, svg, habit);
        make("line", { x1: left, x2: w, y1: middle, y2: middle, class: "axis" }, svg);
        turns.forEach((_, i) => {
          if (weighed) {
            const v = points(t, i), high = Math.abs(v ?? 0) / most * row * .46;
            if (v) make("rect", { x: x(i) - wide * .32, width: wide * .64, y: v > 0 ? middle - high : middle, height: Math.max(high, 1), fill: v > 0 ? MARK : GREY }, svg);
            return;
          }
          const [own, usual, spread] = [lap.lap, lap.profile, lap.spread].map(all => all[t][i]);
          if (own == null || !spread || (compare && usual == null)) return;
          make("line", { x1: x(i), x2: x(i), y1: y(compare ? usual / spread : 0), y2: y(own / spread), stroke: GREY, "stroke-width": 1.5 }, svg);
          if (compare) make("line", { x1: x(i) - wide * .36, x2: x(i) + wide * .36, y1: y(usual / spread), y2: y(usual / spread), stroke: MARK, "stroke-width": 2.5 }, svg);
          make("circle", { cx: x(i), cy: y(own / spread), r: 3, fill: INK }, svg);
        });
      });
      turns.forEach((turn, i) => { if (!i || (i + 1) % 5 === 0) make("text", { x: x(i) + (i ? 0 : -wide / 2), y: h - 3, "text-anchor": i ? "middle" : "start" }, svg, i ? turn : `Turn ${turn}`); });
      marks[k] = i => { frame.setAttribute("visibility", i == null ? "hidden" : "visible"); if (i != null) frame.setAttribute("x", x(i) - wide / 2); };
      follow(svg, w, h, px => clamp(Math.round((px - left) / wide - .5), 0, turns.length - 1), i => weighed ? `Turn ${turns[i]}, points for ${name(ranked()[0][0])}\n` + q1.habits.map(([habit], t) => `${habit}: ${points(t, i) == null ? "not used" : signed(points(t, i), 2)}`).join("\n")
        : `Turn ${turns[i]}, this lap${compare ? ` (usual for ${name(ranked()[0][0])})` : ""}\n` + q1.habits.map(([habit], t) =>
        `${habit}: ${lap.lap[t][i] == null ? "not measured" : `${signed(lap.lap[t][i])} ${HABIT_UNITS[t]}${!compare || lap.profile[t][i] == null ? "" : ` (${signed(lap.profile[t][i])})`}`}`).join("\n"));
    }

    const redraw = [
      chart(steps[0].plot, (svg, w, h) => isCnn() ? signals(svg, w, h) : habits(svg, w, h, 0, false)),
      chart(steps[1].plot, (svg, w, h) => ({ cnn: patterns, logistic: () => habits(svg, w, h, 1, false, true), forest: trees, xgboost: rounds, profile: () => habits(svg, w, h, 1, true) })[app.state.model](svg, w, h)),
      chart(steps[2].plot, (svg, w, h) => barRows(svg, w, h, ranked().slice(0, 5).map(([id, v], i) => [name(id), v, i ? GREY : MARK]), app.state.model === "profile" ? v => v.toFixed(2) : v => percent(v)))];

    return () => {
      const [[first, best], [second, next]] = ranked(), { model } = app.state;
      marks.length = 0;
      title(`How ${inText(model)} names a lap`);
      scope(`Example: one lap by ${drivers[lap.driver_id].full}, ${app.raceName(lap.session_id)}, lap ${lap.lap_number}.\nChosen at random from the laps that all 5 models name correctly.`);
      if (isCnn()) {
        describe(steps[0], "Reads the whole lap", `${cnn.signals.length} signals from the car, ${last + 1} points each.\nA filter sees ${seconds(2 * FILTER.sees).toFixed(0)} seconds at a time, like the marked part.`);
        describe(steps[1], "Looks for patterns", `1 row is 1 of ${cnn.patterns.length} filters. Yellow: it found its pattern.\nThe filters were learned from ${learnedRaces(app)} races.`);
        describe(steps[2], "Scores every driver", `The highest score gives the name: ${name(first)}, who drove this lap.`);
      } else {
        describe(steps[0], "Reads 4 habits at every turn", "1 dot is 1 [[turn]]. Above the line: later, faster or in a higher gear than the average of this race.");
        make("button", { type: "button", class: "plain" }, steps[0].text, "How is this measured?").onclick = () => app.measure();
      }
      if (model === "logistic") {
        describe(steps[1], "Turns each habit into points", `Yellow bars speak for ${name(first)}, grey bars against.\nThe model learned how much every habit counts in every turn.`);
        describe(steps[2], "Adds up the points", `Every driver gets a sum, turned into a chance.\nThe highest gives the name: ${name(first)}, who drove this lap.`);
      } else if (model === "forest") {
        const votes = lap.forest.votes, all = votes.reduce((sum, v) => sum + v[1], 0);
        describe(steps[1], `Asks ${all} decision trees`, `1 square is 1 tree. Yellow: the ${votes.find(v => v[0] === first)[1]} trees that say ${name(first)}.\nEach tree learned from a random part of the earlier laps.`);
        describe(steps[2], "Averages their answers", `A tree can also split its answer between drivers.\nThe highest average gives the name: ${name(first)}, who drove this lap.`);
      } else if (model === "xgboost") {
        describe(steps[1], "Adds small trees, round by round", `New trees correct the mistakes of the ones before.\nYellow: the score of ${name(first)} after each round.`);
        describe(steps[2], "Scores every driver", `The highest score after ${lap.xgboost.rounds.at(-1)} rounds gives the name: ${name(first)}, who drove this lap.`);
      } else if (model === "profile") {
        describe(steps[1], "Compares them with every driver", `Yellow: what ${name(first)} usually did here in 2021 to 2024.\nThe grey lines are the gaps to this lap.`);
        describe(steps[2], "Picks the smallest distance", `The distance is the average squared gap.\n${name(first)} drove this lap, ${name(second)} is ${percent(next / best - 1)} further away.`);
      }
      redraw.forEach(draw => draw());
    };
  },
  table: () => ({ columns: ["model", "rank", "driver", app.state.model === "profile" ? "distance" : "score"], rows: ranked().map(([id, v], i) => [Q2_MODELS[app.state.model], i + 1, name(id), v]) }),
  method: () => {
    if (isCnn()) return { idea: "The network makes the lap shorter and richer step by step, until one score per driver is left.",
      steps: [
        { value: `${cnn.signals.length} × ${last + 1}`, title: "The lap", text: "5 signals, 256 points each." },
        { sign: "→", value: `${cnn.patterns.length} × ${parts}`, title: "3 convolution layers", text: "With 24, 40 and 64 filters, batch normalisation and ReLU. Each layer halves the number of points." },
        { sign: "→", value: `${cnn.patterns.length} × 8`, title: "Average in 8 parts", text: "What every filter found in each eighth of the lap." },
        { sign: "→", value: percent(cnn.share[0][1]), title: `Score of ${name(cnn.share[0][0])}`, text: "1 linear layer scores every driver. Softmax makes the scores add up to 100%." }],
      limits: ["Trained with 12 passes over all laps. A lap counts more if its driver has few laps.", "We did not test the scores as probabilities.", `The example was drawn once at random from ${lap.right_laps.toLocaleString("en")} laps.`] };
    const drawn = `The example was drawn once at random from ${lap.right_laps.toLocaleString("en")} laps. The chart above shows how often the models are right.`, empty = "A habit that was not measured counts as the average of the race.", { model } = app.state;
    if (model === "logistic") {
      const { weight, scaled, start } = lap.logistic, cells = weight.flatMap((row, t) => row.map((v, i) => [t, i, points(t, i)])).filter(([t, i, v]) => v != null && lap.lap[t][i] != null);
      const [t, i, v] = cells.reduce((a, b) => b[2] > a[2] ? b : a), sum = start + weight.flatMap((row, t) => row.map((_, i) => points(t, i) ?? 0)).reduce((a, b) => a + b, 0);
      return { idea: "Every habit in every turn speaks for or against a driver. The points are added up.",
        steps: [
          { value: signed(scaled[t][i], 2), title: `${q1.habits[t][0]}, turn ${lap.corners[i]}`, text: `This lap: ${signed(lap.lap[t][i])} ${HABIT_UNITS[t]} from the average of the race. Divided by the usual spread, it has no unit.` },
          { sign: "×", value: signed(weight[t][i], 2), title: `Weight for ${name(ranked()[0][0])}`, text: "Learned from earlier laps on this track." },
          { sign: "=", value: signed(v, 2), title: "Points", text: "The largest of all bars in the picture." },
          { sign: "→", value: signed(sum, 2), title: "The sum of all points", text: `Softmax turns the sums of all drivers into chances: ${percent(ranked()[0][1])} for ${name(ranked()[0][0])}.` }],
        limits: [empty, "The settings were fixed before the test and not tuned. We did not test the chances as probabilities.", drawn] };
    }
    if (model === "xgboost") {
      const { path, uses, rounds } = lap.xgboost, own = path[0][1], middle = Math.floor(rounds.length / 10), order = uses.map((v, t) => [v, q1.habits[t][0].toLowerCase()]).sort((a, b) => b[0] - a[0]);
      return { idea: "Many small trees in a row. Every new one works on what the ones before got wrong.",
        steps: [
          { value: percent(own[0]), title: "Before the first tree", text: `All ${lap.xgboost.share.length} drivers who know this track are equally likely.` },
          { sign: "→", value: percent(own[middle]), title: `After ${rounds[middle]} rounds`, text: `The score of ${name(path[0][0])}. In every round each driver gets 1 small tree.` },
          { sign: "→", value: percent(own.at(-1)), title: `After all ${rounds.at(-1)} rounds`, text: "The highest score gives the name." },
          { value: percent(order[0][0]), title: `Leans most on ${order[0][1]}`, text: `Its share of what the trees use, over all tracks. Then ${order.slice(1).map(([v, habit]) => `${habit} ${percent(v)}`).join(", ")}.` }],
        limits: ["A habit that was not measured stays empty: every tree learns which way to send an empty value.", "The settings were fixed before the test and not tuned. We did not test the scores as probabilities.", drawn] };
    }
    if (model === "forest") {
      const { votes } = lap.forest, all = votes.reduce((sum, v) => sum + v[1], 0), first = ranked()[0];
      return { idea: "One decision tree is easily wrong. The average of many different trees is steadier.",
        steps: [
          { value: `${all}`, title: "Decision trees", text: "Each learns from a random draw of the earlier laps on this track." },
          { sign: "→", value: "Yes / no", title: "Questions in every tree", text: "Such as “was the slowest speed in turn 3 above the average?” Each question picks from a few random habits." },
          { sign: "→", value: `${votes.find(v => v[0] === first[0])[1]} of ${all}`, title: `Trees that say ${name(first[0])}`, text: "The driver with the largest share where the lap ends up in the tree." },
          { sign: "→", value: percent(first[1]), title: `Score of ${name(first[0])}`, text: "The average share over all trees." }],
        limits: [empty, "The settings were fixed before the test and not tuned. We did not test the scores as probabilities.", drawn] };
    }
    const t = 0, i = lap.lap[t].findIndex((v, i) => v != null && lap.profile[t][i] != null && lap.spread[t][i]), [own, usual, spread] = [lap.lap, lap.profile, lap.spread].map(all => all[t][i]);
    return { idea: "How far is this lap from the usual habits of a driver? The nearest driver gives the name.",
      steps: [
        { value: signed(own - usual), unit: "m", title: `Braking gap in turn ${lap.corners[i]}`, text: `This lap ${signed(own)} m from the average of the race, ${name(ranked()[0][0])} usually ${signed(usual)} m.` },
        { sign: "÷", value: spread.toFixed(1), unit: "m", title: "The usual spread there", text: "How much this habit differs between laps in this [[turn]]." },
        { sign: "=", value: signed((own - usual) / spread, 2), title: "A gap without a unit", text: "Now metres, km/h and [[gears|gear]] can be added." },
        { sign: "→", value: ranked()[0][1].toFixed(2), title: "The distance", text: "The average of the squared gaps, over all turns and all 4 habits." }],
      limits: [drawn] };
  } });
}
