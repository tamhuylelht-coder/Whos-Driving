// Q2b: Phuong's experiment. One CNN per season learns from the early races and names the drivers of the last 8 rounds.

function lapShare(rows, right = 3, all = 2) {              // rows start with the race; right and all say where the counts are
  const groups = perRace(rows.map(r => [r[0], r[right], r[all]])), n = groups.reduce((t, g) => t + g[1], 0), span = n ? raceInterval(groups) : null;
  return { n, share: n ? groups.reduce((t, g) => t + g[0], 0) / n : null, low: span && clamp(span[0], 0, 1), high: span && clamp(span[1], 0, 1) };
}

// The 19 numbers that the 3 simpler methods read of a lap. true: it comes from the 2 pedals
const LAP_NUMBERS = { pedal_overlap: ["Both pedals at once", true], coast: ["No pedal pressed", true], shift_rate: ["Gear changes per minute"], partial_throttle: ["Throttle half pressed", true], mean_gear: ["Average gear"], mean_rpm: ["Average engine speed"],
  lift_before_brake: ["Lifting before braking", true], rpm_sd: ["Change in engine speed"], brake_share: ["Time on the brake", true], throttle_variation: ["Change in throttle", true], full_throttle: ["Time on full throttle", true], brake_starts_min: ["Brake presses per minute", true],
  top_gear_share: ["Time in top gear"], short_brakes: ["Short brake presses", true], brake_lead_m: ["Braking point"], exit_throttle: ["Throttle after the turn"], speed_sd: ["Change in speed"], mean_speed: ["Average speed"], corner_min_kph: ["Slowest speed in turns"] };
const SPLIT_METHODS = { cnn: "CNN", logistic: "Logistic regression", xgboost: "XGBoost", forest: "Random forest" };

function sameSeason(app, view) {
  const { split, q2, races, drivers } = app.data, YEARS = Object.keys(split.races).filter(k => k !== "notebook"), FIRST = 2021, LAST = 2025, LEARNED = "#666e7b", UNUSED = "#2a2f37";
  const top = heading(app, view, "Is the driver easier to name within one season?"), grid = make("div", { class: "grid" }, view);
  const here = s => !app.state.track || races[s].track === app.state.track, kept = (model = "cnn") => split.named[model].filter(r => app.keep(r[0]));
  const guess = list => list.reduce((t, r) => t + r[2] / r[6], 0) / lapShare(list).n;   // 1 of the drivers the model knows
  const words = (e, name) => `${percent(e.share)} ${name}\n${count(e.n, "lap")}${e.low == null ? "" : `, 95% interval ${percent(e.low)} to ${percent(e.high)}`}`;
  const over = (el, svg, x, y, text) => {                  // a tooltip at a place in the drawing
    const on = () => { const r = svg.getBoundingClientRect(); say(app, r.left + x, r.top + y, text); }, off = () => say(app, 0, 0, "");
    el.addEventListener("pointerenter", on); el.addEventListener("pointerleave", off); el.addEventListener("focus", () => el.matches(":focus-visible") && on()); el.addEventListener("blur", off);
  };
  const button = (g, pick) => { g.addEventListener("click", pick); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } }); };

  // The same laps, named by the model from earlier seasons and by the model of this season
  const GROUPS = [0, 1].map(isNew => [...new Set(split.same.filter(r => r[5] === isNew).map(r => r[1]))].map(id => ({ id, share: lapShare(split.same.filter(r => r[1] === id)).share })).sort((a, b) => b.share - a.share).map(d => d.id));
  const pair = rows => ({ old: lapShare(rows, 3), now: lapShare(rows, 4), gain: lapShare(rows.map(r => [r[0], r[1], r[2], r[4] - r[3]])).share, span: rows.length ? raceInterval(perRace(rows.map(r => [r[0], r[4] - r[3], r[2]]))) : null });
  const sameLaps = () => split.same.filter(r => app.keep(r[0])), points = v => signed(100 * clamp(v, -1, 1), 1), exact = v => percent(v, 1);   // 1 decimal, so that a gain fits its 2 scores
  const groupsNow = () => [0, 1].map(k => pair(sameLaps().filter(r => r[5] === k)));

  // The experiment and its result in one picture: what each model learned from, the races both were tested on, and the 2 scores
  const HELD = Object.fromEntries([...split.races.notebook, ...YEARS.flatMap(y => split.races[y])].map(r => [r[0], r[2]]));     // every race -> its name
  const TESTS = new Set(split.races[LAST].filter(r => r[1] === "test").map(r => r[0]));
  const result = panel(app, grid, { id: "split-result", title: "The same laps, named by 2 models", tall: 350, everyone: true, draw(box, scope) {
    const key = legend(box);
    let e = null, all = null, chance = 0;
    const redraw = chart(make("div", { class: "plot" }, box), (svg, w, h) => {
      const small = w < 620, right = small ? w : w * .56, slot = right / 5, gap = small ? 6 : 12, cell = (slot - gap) / 24, x = small ? scale(0, 1, 0, w - 76) : scale(0, 1, right + 36, w - 76), bottom = h - 22;
      const starts = small ? [44, 172] : [54, 134], barAt = small ? 46 : 0, thick = 30, colour = app.state.driver ? app.colour() : MARK, at = s => (Number(s.slice(0, 4)) - FIRST) * slot + (Number(s.slice(5, 7)) - 1) * cell;
      for (let y = FIRST; y <= LAST; y++) make("text", { x: (y - FIRST) * slot, y: 12 }, svg, y);
      if (!small) make("text", { x: x(0), y: 12 }, svg, "Laps with the right name");
      const top = small ? starts[1] + barAt - 6 : 30;
      for (const v of [0, .25, .5, .75, 1]) {
        if (!small) make("line", { x1: x(v), x2: x(v), y1: top, y2: bottom, class: v ? "axis" : "zero" }, svg);
        make("text", { x: x(v), y: h - 4, "text-anchor": v === 1 ? "end" : v || !small ? "middle" : "start" }, svg, percent(v));
      }
      starts.forEach((y, k) => {
        const learned = new Set((k ? split.races[LAST] : split.races.notebook).filter(r => r[1] !== "test").map(r => r[0]));
        make("text", { x: 0, y: y - 9, class: "ink", style: "font-size:15px;font-weight:600" }, svg, k ? `Learned from ${learned.size} early races of ${LAST}` : `Learned from ${learned.size} races, 2021 to 2024`);
        for (const [s, name] of Object.entries(HELD)) {
          const test = TESTS.has(s), x1 = Math.round(at(s)), fill = test ? MARK : learned.has(s) ? LEARNED : UNUSED;
          const block = make("rect", { x: x1, y, width: Math.max(1, Math.round(at(s) + cell) - x1 - (cell < 3 ? 0 : 1)), height: thick, fill }, svg);
          over(block, svg, at(s) + cell / 2, y, `${s.slice(0, 4)} ${name.replace("Grand Prix", "GP")}\n${test ? "Both models were tested on this race" : learned.has(s) ? "Learned from this race" : "Not used by this model"}`);
        }
        const score = k ? e.now : e.old, [low, high] = [Math.min(e.old.share, score.share), Math.max(e.old.share, score.share)], y0 = y + barAt;
        const bar = make("g", {}, svg);
        make("rect", { x: x(0), y: y0, width: Math.max(2, x(k ? low === score.share ? score.share : e.old.share : score.share) - x(0)), height: thick, fill: LEARNED }, bar);
        if (k && high > low) make("rect", { x: x(low), y: y0, width: x(high) - x(low), height: thick, ...(score.share > e.old.share ? { fill: colour } : { fill: "none", stroke: GREY, "stroke-dasharray": "4 4" }) }, bar);
        make("text", { x: x(1) + 12, y: y0 + 23, class: "strong", style: "font:600 24px var(--narrow)" }, bar, exact(score.share));
        if (k) {
          const text = make("text", { x: x(0), y: y0 + thick + 27, class: "halo" }, bar);
          make("tspan", { class: "gain", style: `fill:${colour}` }, text, `${points(e.gain)} points`);
          if (e.span) make("tspan", { dx: 8 }, text, `95% interval ${points(e.span[0])} to ${points(e.span[1])}`);
        }
        if (all) make("line", { x1: x((k ? all.now : all.old).share), x2: x((k ? all.now : all.old).share), y1: y0 - 5, y2: y0 + thick + 5, stroke: INK, "stroke-width": 2.5 }, bar);
        over(bar, svg, x(score.share), y0, words(score, "of the laps get the right name"));
      });
      if (!small) {
        make("line", { x1: x(chance), x2: x(chance), y1: top, y2: starts[1] + thick + 4, stroke: INK, "stroke-width": 1.2, "stroke-dasharray": "3 4", "pointer-events": "none" }, svg);
        make("text", { x: x(chance) + 7, y: starts[0] + thick + 30, class: "halo" }, svg, `Guessing ${percent(chance)}`);
      }
      // one frame around the tested races of both rows: it is the same test
      const from = Math.min(...[...TESTS].map(at)), to = Math.max(...[...TESTS].map(at)) + cell, y1 = starts[0] - 5, y2 = starts[1] + thick + 5;
      if (!small) {
        make("rect", { x: from - 5, y: y1, width: to - from + 9, height: y2 - y1, rx: 5, fill: "none", stroke: MARK, "stroke-width": 1.5, "pointer-events": "none" }, svg);
        make("text", { x: to + 4, y: y2 + 20, "text-anchor": "end", class: "ink" }, svg, `Both tested on the same ${TESTS.size} races`);
      }
    });
    return () => {
      const { driver } = app.state, list = sameLaps(), mine = list.filter(r => r[1] === driver);
      e = pair(mine.length ? mine : list); all = mine.length ? pair(list) : null; chance = guess(kept().filter(r => races[r[0]].season === LAST));
      key([["block", LEARNED, "Learned from this race"], ["block", MARK, "Tested on this race"], ...(all ? [["bar", INK, "All drivers (short line)"]] : [])]);
      scope(`${mine.length ? `${count(e.old.n, "lap")} by ${drivers[driver].name}` : count(e.old.n, "lap")} from the last ${TESTS.size} races of ${LAST}. Only the races that each model learned from differ.`);
      redraw();
    };
  },
  table: () => ({ columns: ["group", "laps", "learned from 2021 to 2024", "learned from early 2025", "gain", "low 95%", "high 95%"], rows: [["all drivers", null], ["new team", 1], ["stayed", 0]].map(([name, k]) => [name, pair(sameLaps().filter(r => k == null || r[5] === k))]).filter(([, e]) => e.old.n).map(([name, e]) => [name, e.old.n, e.old.share, e.now.share, e.gain, e.span?.[0], e.span?.[1]]) }),
  method: () => ({ idea: "Both models name the same laps. So the drivers, the tracks and the laps cannot explain the difference between the scores.",
    limits: ["The 2 networks are similar, not identical: they read 256 and 384 points of a lap.", "Two things differ at once: the second model saw the same season, but also far fewer races.", "The interval is a 95% t-interval over races."] }) });

  const same = panel(app, grid, { id: "same-laps", title: "Who is easier to name now?", tall: 372, everyone: true, draw(box, scope) {
    legend(box)([["open", GREY, "Learned from 2021 to 2024"], ["full", MARK, "Learned from early 2025"]]);
    const plot = wideBox(box);
    let groups = [];
    const redraw = chart(plot, (svg, w, h) => {
      const { driver } = app.state, left = 44, between = 26, bottom = h - 24, y = scale(1, 0, 34, bottom), wide = (w - left - between) / (GROUPS[0].length + GROUPS[1].length);
      yAxis(svg, y, [0, .25, .5, .75, 1], left, w, v => percent(v));
      let from = left;
      groups.forEach(({ rows, all }, k) => {
        const to = from + rows.length * wide;
        make("text", { x: from + 4, y: 13, class: "ink" }, svg, `${k ? "New in the team" : "Stayed in the team"}${all.old.n ? `: ${exact(all.old.share)} to ${exact(all.now.share)}` : ""}`);
        rows.forEach((e, i) => {
          const x = from + (i + .5) * wide, own = e.id === driver, g = make("g", { class: `column${driver && !own ? " other" : ""}`, role: "button", tabindex: 0, "aria-label": `${drivers[e.id].full}, ${e.old.n ? `${percent(e.old.share)} to ${percent(e.now.share)}` : "no test lap"}` }, svg);
          make("rect", { x: x - wide / 2, y: 22, width: wide, height: h - 22, class: "row", rx: 3 }, g);
          if (e.old.n) {
            const [a, b] = [y(e.old.share), y(e.now.share)];
            if (Math.abs(a - b) > 12) make("line", { x1: x, x2: x, y1: a + Math.sign(b - a) * 5.5, y2: b, stroke: MARK, "stroke-width": 2, opacity: .55 }, g);
            make("circle", { cx: x, cy: a, r: 5, fill: PANEL, stroke: GREY, "stroke-width": 2 }, g);
            make("circle", { cx: x, cy: b, r: own ? 6.5 : 5, fill: MARK, stroke: PANEL, "stroke-width": 1.5 }, g);
          }
          make("text", { x, y: h - 5, "text-anchor": "middle", class: `code${own ? " strong" : ""}` }, g, wide > 62 ? drivers[e.id].name : drivers[e.id].code);
          over(g, svg, x, e.old.n ? Math.min(y(e.old.share), y(e.now.share)) : bottom, e.old.n ? `${drivers[e.id].name}, ${count(e.old.n, "lap")}\n${percent(e.old.share)} learned from 2021 to 2024\n${percent(e.now.share)} learned from early 2025` : `${drivers[e.id].name}\nNo test lap`);
          button(g, () => app.set({ driver: own ? "" : e.id }));
        });
        from = to + between;
      });
    });
    return () => {
      const list = sameLaps();
      const both = groupsNow();
      groups = GROUPS.map((ids, k) => ({ all: both[k], rows: ids.map(id => ({ id, ...pair(list.filter(r => r[1] === id)) })) }));
      const [stayed, fresh] = both, more = fresh.old.n && stayed.old.n ? fresh.gain - stayed.gain : null, sure = stayed.span && fresh.span && fresh.span[0] > stayed.span[1];
      scope(`${more == null ? "1 column is 1 driver." : `Drivers in a new team gain ${points(fresh.gain)} points, the others ${points(stayed.gain)}. ${sure ? "So the model partly learns the car." : "Too few laps here to be sure of the difference."}`}\nClick a driver to follow them.`);
      redraw();
    };
  },
  table: () => ({ columns: ["race", "driver", "new in the team", "laps", "right: learned 2021 to 2024", "right: learned early 2025"], rows: sameLaps().map(r => [races[r[0]].event, drivers[r[1]].name, r[5] ? "yes" : "no", r[2], r[3], r[4]]) }),
  method: () => {
    const [stayed, fresh] = groupsNow(), idea = "Drivers who stayed show what laps from the same season change. Drivers in a new team were also learned in their new car. The extra gain comes from that.";
    const limits = ["The extra can be the car itself, or how the driver adapts to it. This test cannot separate the two."];
    if (!stayed.old.n || !fresh.old.n) return { idea, limits: ["This selection has only one of the 2 groups.", ...limits] };
    return { idea, limits, steps: [
      { value: points(fresh.gain), unit: "points", title: "Gain in a new team", text: `From ${exact(fresh.old.share)} to ${exact(fresh.now.share)} of ${count(fresh.old.n, "lap")}.` },
      { sign: "−", value: points(stayed.gain), unit: "points", title: "Gain of those who stayed", text: `From ${exact(stayed.old.share)} to ${exact(stayed.now.share)} of ${count(stayed.old.n, "lap")}.` },
      { sign: "=", value: points(fresh.gain - stayed.gain), unit: "points", title: "What the new car adds", text: "If the model knew only the driver, this would be about 0." }] };
  } });

  // One row per season: the races it learned from, the races it was tested on, and 2 scores
  const rowsNow = () => YEARS.map(year => {
    const season = Number(year), laps = split.named.cnn.filter(r => races[r[0]].season === season && here(r[0])), own = laps.filter(r => r[1] === app.state.driver), two = list => lapShare(list.filter(r => r[4]), 5, 4);
    return { year, season, laps, scores: [lapShare(laps), two(laps)], own: [lapShare(own), two(own)], on: !app.state.seasons.length || app.state.seasons.includes(season) };
  });
  const plan = panel(app, grid, { id: "split-plan", title: "The same test in each season", tall: 312, everyone: true, draw(box, scope) {
    const key = legend(box);
    const redraw = chart(make("div", { class: "plot" }, box), (svg, w, h) => {
      const small = w < 700, left = 52, blocks = small ? w - left - 108 : (w - left) * .36, cell = blocks / 24, topRow = 28, bottom = small ? h : h - 22, tall = (bottom - topRow) / YEARS.length, { driver } = app.state;
      const from = left + blocks + 44, wide = (w - from) / 2, axes = [0, 1].map(k => scale(0, 1, from + k * wide, from + (k + 1) * wide - 62));
      const heads = small ? ["Name", "Mate"] : ["The right name", "The right one of 2 teammates"];
      make("text", { x: left, y: 12 }, svg, "Races in order");
      heads.forEach((text, k) => make("text", small ? { x: w - (k ? 0 : 54), y: 12, "text-anchor": "end" } : { x: axes[k](0), y: 12, class: "ink" }, svg, text));
      if (!small) axes.forEach((x, k) => { for (const v of [0, .5, 1]) { make("line", { x1: x(v), x2: x(v), y1: topRow - 6, y2: bottom, class: v === (k ? .5 : 0) ? "zero" : "axis" }, svg); make("text", { x: x(v), y: h - 5, "text-anchor": "middle", class: k && v === .5 ? "ink" : null }, svg, k && v === .5 ? "50%, guessing" : percent(v)); } });
      rowsNow().forEach((row, i) => {
        const y = topRow + (i + .5) * tall, only = String(app.state.seasons) === row.year;
        const g = make("g", { class: `column${row.on ? "" : " other"}`, role: "button", tabindex: 0, "aria-label": `${row.year}, ${row.scores[0].n ? percent(row.scores[0].share) : "no test lap"}`, "aria-pressed": only }, svg);
        make("rect", { x: 0, y: y - tall / 2 + 2, width: w, height: tall - 4, rx: 4, class: "row" }, g);
        make("text", { x: 6, y: y + 5, class: "strong" }, g, row.year);
        for (const [session, set, event] of split.races[row.year]) {
          const at = left + (Number(session.slice(5, 7)) - 1) * cell, test = set === "test", laps = test ? lapShare(row.laps.filter(r => r[0] === session)) : null, x1 = Math.round(at), x2 = Math.round(at + cell);
          make("rect", { x: x1, y: Math.round(y - 11), width: x2 - x1 - (cell < 4 ? .5 : 2), height: 22, fill: test ? MARK : LEARNED, opacity: test && !laps.n ? .25 : 1 }, g);
          over(make("rect", { x: at, y: y - tall / 2, width: cell, height: tall, fill: "transparent" }, g), svg, at + cell / 2, y - 12, `${row.year} ${event.replace("Grand Prix", "GP")}\n${!test ? "Learned from this race" : laps.n ? `Tested: ${percent(laps.share)} of ${count(laps.n, "lap")}` : "Tested, outside this selection"}`);
        }
        row.scores.forEach((all, k) => {
          const own = row.own[k], x = axes[k], shift = own.n && !small ? 9 : 0;
          if (small) {
            const end = w - (k ? 0 : 54);
            make("text", { x: end, y: y + (own.n ? -4 : 5), "text-anchor": "end", class: "strong" }, g, all.n ? percent(all.share) : "–");
            if (own.n) make("text", { x: end, y: y + 14, "text-anchor": "end", style: `fill:${app.colour()};font-weight:600` }, g, percent(own.share));
            return;
          }
          if (!all.n) { make("text", { x: x(0) + 8, y: y + 5 }, g, "No test lap"); return; }
          const dot = (e, dy, colour) => estimate(g, { x: x(e.share), y: y + dy, low: e.low == null ? null : x(e.low), high: e.low == null ? null : x(e.high), colour, filled: true, across: true, r: 5.5 });
          dot(all, -shift, INK);
          if (own.n) dot(own, shift, app.colour());
          make("text", { x: x(1) + 12, y: y - shift + 5, class: "strong" }, g, percent(all.share));
          if (own.n) make("text", { x: x(1) + 12, y: y + shift + 5, style: `fill:${app.colour()};font-weight:600` }, g, percent(own.share));
          over(make("rect", { x: x(0) - 8, y: y - tall / 2, width: wide - 8, height: tall, fill: "transparent" }, g), svg, x(all.share), y - 12, words(all, k ? "of the choices are right" : "of the laps get the right name") + (own.n ? `\n${percent(own.share)} for ${drivers[driver].name}` : ""));
        });
        button(g, () => app.set({ seasons: only ? [] : [row.season] }));
      });
    });
    return () => {
      const { driver } = app.state;
      key([["block", LEARNED, "Learned from this race"], ["block", MARK, "Tested on this race"], ["full", INK, driver ? "All drivers" : "Score"], ...(driver ? [["full", app.colour(), drivers[driver].name]] : []), ["across", INK, "95% interval"]]);
      scope("Two [[teammates]] drive the same car. A model that knew only the car would pick the right one half of the time.\nClick a season to keep only that one.");
      redraw();
    };
  },
  table: () => ({ columns: ["season", "race", "used for", "laps", "right names", "laps with 2 teammates", "right teammate"], rows: rowsNow().flatMap(row => split.races[row.year].map(([s, set, event]) => { const mine = row.laps.filter(r => r[0] === s), e = lapShare(mine), t = lapShare(mine, 5, 4), test = set === "test"; return [row.year, event, test ? "test" : "learning", test ? e.n : "", test && e.n ? Math.round(e.share * e.n) : "", test ? t.n : "", test && t.n ? Math.round(t.share * t.n) : ""]; })) }),
  method: () => ({ idea: "Every season gets a new CNN. It learns from the early races and names every [[clean lap]] of the last 8.",
    limits: [`The scores here count laps. The notebook counts every race the same and gets ${percent(split.saved.cnn.accuracy, 1)} over all 3 seasons.`, "Training the CNN again moves its score by 1 to 2 points.",
      `Left out: ${Object.entries(split.unknown).map(([y, n]) => `${count(n, "lap")} in ${y}`).join(", ")}, by drivers without an early race that season. The model cannot know their names.`, "São Paulo 2024 has no usable dry lap."] }) });

  const methods = panel(app, grid, { id: "season-methods", title: "Compared with other methods", tall: 318, wide: 6, everyone: true, draw(box, scope) {
    let bars = [];
    const redraw = chart(make("div", { class: "plot" }, box), (svg, w, h) => barRows(svg, w, h, bars));
    return () => {
      const list = kept();
      bars = [...Object.entries(SPLIT_METHODS).map(([id, name]) => [name, lapShare(kept(id)).share, id === "cnn" ? MARK : GREY]), ["Guessing", guess(list), FAINT]];
      scope(`The same ${count(lapShare(list).n, "lap")}.\nEvery method learned from the same races.`);
      redraw();
    };
  },
  method: () => ({ idea: "Every method learned from the same races. They differ in what they read.",
    table: [["Method", "What it reads of a lap", "How it decides"],
      ["CNN", "5 signals from the car, at 384 points", "Patterns that it learned from the signals"],
      ["Logistic regression", "19 numbers, such as the time on the brake", "1 weight per number and driver"],
      ["XGBoost", "The same 19 numbers", "Small trees, each correcting the ones before"],
      ["Random forest", "The same 19 numbers", "The vote of many separate decision trees"]] }) });

  // Which numbers give a driver away: how far XGBoost falls when one of them is mixed up
  const drops = () => { const by = new Map(); for (const [s, name, v] of split.features) if (app.keep(s)) by.set(name, [...(by.get(name) ?? []), v]); return [...by].map(([name, all]) => ({ name, n: all.length, drop: meanOf(all) })).sort((a, b) => b.drop - a.drop); };
  const features = panel(app, grid, { id: "season-features", title: "What gives a driver away", tall: 318, wide: 6, everyone: true, draw(box, scope) {
    legend(box)([["block", MARK, "From the 2 pedals"], ["block", GREY, "Other numbers"]]);
    let bars = [];
    const redraw = chart(make("div", { class: "plot" }, box), (svg, w, h) => bars.length ? barRows(svg, w, h, bars, v => signed(-100 * v, 1), 168) : note(svg, w, h, "No tested race in this selection."));
    return () => {
      bars = drops().filter(d => d.drop > 0).slice(0, 6).map(d => [LAP_NUMBERS[d.name][0], d.drop, LAP_NUMBERS[d.name][1] ? MARK : GREY]);
      scope("Points that XGBoost loses when one of its 19 numbers is mixed up between laps.");
      redraw();
    };
  },
  table: () => ({ columns: ["number", "from the pedals", "races", "points lost"], rows: drops().map(d => [LAP_NUMBERS[d.name][0], LAP_NUMBERS[d.name][1] ? "yes" : "no", d.n, 100 * d.drop]) }),
  method: () => ({ idea: "Mix up one number between the laps of the same race and name them again. The more the score falls, the more the model needed it.",
    limits: [`The pedals alone are not enough: a logistic regression gets ${percent(split.pedals["Pedals only"])} with the 9 pedal numbers and ${percent(split.pedals["All features"])} with all 19.`, "Numbers that say almost the same share their loss, so a short bar does not prove that a number is useless.", "Every race counts the same."] }) });

  return { update() {
    const { driver } = app.state, list = kept(), all = lapShare(list), own = lapShare(list.filter(r => r[1] === driver)), both = sameLaps(), every = pair(both), his = pair(both.filter(r => r[1] === driver));
    const moved = e => `from ${exact(e.old.share)} to ${exact(e.now.share)}`, scored = e => `${exact(e.share)} of ${count(e.n, "lap")}`;
    if (driver) top.answer(!own.n ? `${drivers[driver].name} has no test lap here.` : his.old.n ? `${drivers[driver].name}: ${moved(his)} of the same laps, when the model learns in the same season.` : `The CNN names ${scored(own)} by ${drivers[driver].name}.`, his.old.n ? `All drivers: ${moved(every)}.` : `All drivers: ${scored(all)}. Guessing gets ${percent(guess(list), 1)}.`);
    else if (every.old.n) top.answer(`${every.now.share > every.old.share ? app.tested() ? "Yes: the" : "The" : "Not here: the"} CNN goes ${moved(every)} on the same laps.`, `First it had learned from earlier seasons, then from the same season. Guessing gets ${percent(guess(list.filter(r => races[r[0]].season === LAST)), 1)}.`);
    else top.answer(`The CNN names ${scored(all)} when it learns in the same season. Guessing gets ${percent(guess(list), 1)}.`, "Only 2025 was named by both models, so there is nothing to compare here.");
    result.box.hidden = same.box.hidden = !both.length;
    [...(both.length ? [result, same] : []), plan, methods, features].forEach(p => p.update());
  } };
}
