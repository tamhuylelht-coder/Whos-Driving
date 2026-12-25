// Q1: every pair for one habit, then the chosen driver: against each teammate, race by race, and through one turn.

// For each habit: what a higher value means, and what the habit is
const HABIT_WORDS = [["brakes later", "Where the driver starts to brake"], ["is faster in corners", "The slowest speed in a turn"], ["is back on full throttle later", "Where the car is at full power again"], ["uses the higher gear", "The gear at the slowest point"]];

// The notebook's result for each pair, or the same calculation on the chosen races
function measurePairs(app) {
  const { pairs, habits } = app.data.q1;
  return pairs.map(p => ({ p, races: p.races.filter(r => app.keep(r[0])) })).filter(x => x.races.length).map(({ p, races }) => ({ p, n: races.length,
    gaps: habits.map((_, h) => { const values = races.map(r => r[h + 1]).filter(v => v != null); return app.tested() ? { ...p.habits[h], n: values.length } : gapOver(values); }) }));
}

function teammates(app, view) {
  const { q1, drivers } = app.data, top = heading(app, view, "Do teammates drive differently in the same car?"), habitBox = make("div", { class: "switch", role: "group", "aria-label": "Driving habit" }, top.tools);
  make("button", { type: "button", class: "plain" }, top.tools, "How is this measured?").onclick = () => app.measure();
  const grid = make("div", { class: "grid" }, view), stable = [pairsPanel(app, grid), stablePanel(app, grid)], panels = [matesPanel(app, grid), racesPanel(app, grid), turnPanel(app, grid)], invite = make("section", { class: "panel invite", "aria-label": "Choose a driver" }, grid);
  make("h3", {}, invite, "Choose a driver to see every teammate, race and turn");
  const faces = make("div", { class: "faces" }, invite);
  for (const id of [...new Set(q1.pairs.flatMap(p => [p.a, p.b]))].sort((a, b) => drivers[a].name.localeCompare(drivers[b].name))) {
    const b = make("button", { type: "button", "data-driver": id, "aria-label": drivers[id].full }, faces);
    photo(app, id, b);
    make("span", {}, b, drivers[id].name);
    b.onclick = () => { if (b.getAttribute("aria-disabled") !== "true") app.set({ driver: id }); };
  }

  // Always the same 2 sentences: the result, and what one comparison is or how sure we are
  function answer() {
    const { driver, mate, habit } = app.state, all = measurePairs(app).flatMap(r => r.gaps).filter(g => g.low != null), clear = list => list.filter(g => g.clear).length;
    const luck = `Luck alone would make about ${Math.round(.05 * all.length)} of ${all.length} look clear.`, tests = "One comparison is one pair of [[teammates]] and one driving habit.";
    if (!driver) return all.length ? [`${app.tested() ? "Often: " : ""}${clear(all)} of ${all.length} comparisons show a clear gap.`, `${tests} ${luck}`] : ["Too few races to test.", `A test needs ${MIN_RACES} races of the same two teammates.`];
    const name = drivers[driver].name, own = matesNow(app);
    if (!mate) {
      const tested = own.flatMap(x => x.gaps).filter(g => g.low != null);
      return tested.length ? [`${name} differs clearly from teammates in ${clear(tested)} of ${tested.length} comparisons.`, `${tests}`] : [`Too few races to test ${name}.`, `A test needs ${MIN_RACES} races with the same teammate.`];
    }
    const [title, low, high, sentence, digits] = q1.habits[habit], parts = sentence.split("{}"), other = drivers[mate].name;
    const found = own.map(({ p, gaps }) => {
      const g = gaps[habit], era = own.length > 1 ? `${p.era === "2026" ? "2026 cars" : "Until 2025"}: ` : "";
      if (g.mean == null) return [`${era}no data for this habit.`];
      if (g.low == null) return [`${era}only ${count(g.n, "race")}, too few to test.`];
      const words = g.clear ? `${name} ${parts[0]}${Math.abs(g.mean).toFixed(digits)}${parts[1]}${g.mean > 0 ? high : low}${parts[2]} ${other}.` : `${era ? "no" : "No"} clear gap in ${title.toLowerCase()} between ${name} and ${other}.`;
      return [`${era}${words}`, `Average of ${count(g.n, "race")}, 95% interval ${span95(g.low, g.high, digits)} ${HABIT_UNITS[habit]}.`];
    });
    return found.length === 1 ? [found[0][0][0].toUpperCase() + found[0][0].slice(1), found[0][1]] : found.length ? [found[0][0], found[1][0]] : ["No data in this selection.", ""];
  }

  return { update() {
    choices(habitBox, q1.habits.map((t, h) => [h, t[0]]), app.state.habit, h => app.set({ habit: h }));
    top.answer(...answer());
    const chosen = Boolean(app.state.driver);
    panels.forEach(p => { p.box.hidden = !chosen; });
    invite.hidden = chosen;
    for (const b of faces.children) b.setAttribute("aria-disabled", !app.filters.matching({ driver: b.dataset.driver, mate: "" }).length);
    [...stable, ...(chosen ? panels : [])].forEach(p => p.update());
  } };
}

const missingWords = q1 => `In ${percent(q1.missing[0])} of all turns driven the braking point could not be read, and in ${percent(q1.missing[2])} the throttle. These 2 habits rest on fewer turns.`;

// Does a driver keep the same habits? The odd races of every driver against the even ones, with the car taken out.
function stablePanel(app, view) {
  const { q1, drivers } = app.data, n = q1.stable[0].drivers.length, order = q1.stable.map((s, k) => [s.without_car, q1.habits[k][0]]).sort((a, b) => b[0] - a[0]);
  return panel(app, view, { id: "stable", title: "Does a driver keep the same style?", tall: 392, everyone: true, draw(body, scope) {
    const redraw = chart(wideBox(body), (svg, w, h) => {
      const between = 30, wide = (w - 3 * between) / 4, top = 34, bottom = h - 46;
      q1.stable.forEach((s, k) => {
        const from = k * (wide + between), left = from + 34, digits = k === 3 ? 1 : 0, reach = 1.08 * Math.max(...s.drivers.flatMap(d => [Math.abs(d[1]), Math.abs(d[2])])), x = scale(-reach, reach, left, from + wide), y = scale(reach, -reach, top, bottom), colour = app.colour();
        make("text", { x: from, y: 14, class: "ink" }, svg, k === 3 ? "Gear" : `${q1.habits[k][0]}, ${HABIT_UNITS[k]}`);
        make("text", { x: from + wide, y: 14, "text-anchor": "end", class: "strong" }, svg, s.without_car.toFixed(2));
        make("rect", { x: left, y: top, width: from + wide - left, height: bottom - top, class: "band", rx: 4 }, svg);
        for (const v of ticks(-reach, reach, 3)) {
          const text = v ? signed(v, digits) : "0";
          make("line", { x1: x(v), x2: x(v), y1: top, y2: bottom, class: "axis" }, svg); make("line", { x1: left, x2: from + wide, y1: y(v), y2: y(v), class: "axis" }, svg);
          make("text", { x: x(v), y: bottom + 17, "text-anchor": "middle" }, svg, text); make("text", { x: left - 6, y: y(v) + 4.5, "text-anchor": "end" }, svg, text);
        }
        make("line", { x1: x(-reach), y1: y(-reach), x2: x(reach), y2: y(reach), stroke: GREY, "stroke-width": 1.5, "stroke-dasharray": "4 5" }, svg);
        [...s.drivers].sort((a, b) => (a[0] === app.state.driver) - (b[0] === app.state.driver)).forEach(([id, odd, even]) => {
          const own = id === app.state.driver, dot = make("circle", { cx: x(odd), cy: y(even), r: own ? 6.5 : 4.5, fill: own ? colour : INK, "fill-opacity": own ? 1 : app.state.driver ? .3 : .75, stroke: PANEL, "stroke-width": 1 }, svg);
          hint(app, dot, `${drivers[id].name}\nOdd races ${signed(odd, q1.habits[k][4])} ${HABIT_UNITS[k]}, even races ${signed(even, q1.habits[k][4])} ${HABIT_UNITS[k]}`);
        });
        make("text", { x: (left + from + wide) / 2, y: h - 6, "text-anchor": "middle" }, svg, "Odd races →");
        make("text", { x: from, y: top - 5 }, svg, "Even ↑");
      });
    });
    return () => { scope(`${order[0][1]} comes back most clearly in other races (correlation ${order[0][0].toFixed(2)}), ${order.at(-1)[1].toLowerCase()} least (${order.at(-1)[0].toFixed(2)}).\n1 dot is 1 driver, measured from the average of both [[teammates]]. On the dashed line, odd and even races agree.\n${count(n, "driver")}, 2021 to 2025.`); redraw(); };
  },
  table: () => ({ columns: ["habit", "unit", "driver", "odd races", "even races"], rows: q1.stable.flatMap((s, k) => s.drivers.map(([id, odd, even]) => [q1.habits[k][0], HABIT_UNITS[k], drivers[id].name, odd, even])) }),
  method: () => ({ idea: "A style belongs to the driver only if it comes back in other races. So we split every driver's races in 2 halves and compare them.",
    table: [["Correlation of the halves", "Car left in", "Car taken out"], ...q1.stable.map((s, k) => [q1.habits[k][0], s.with_car.toFixed(2), s.without_car.toFixed(2)])],
    limits: ["With the car left in, the halves also agree because the car stays alike. So the chart takes it out, by subtracting the average of the two teammates.", "Teammates mirror each other: one is ahead by what the other is behind. So there are fewer independent drivers than dots.", missingWords(q1), "Only drivers with at least 8 races. The track and season filters do not change this chart."] }) });
}

function pairsPanel(app, view) {
  const { q1, drivers } = app.data, UPWARD = ["Later", "Faster", "Later", "Higher"];
  // Each gap is turned so that it is above 0. The first name is the driver who is later, faster or in the higher gear.
  const shown = () => measurePairs(app).map(({ p, n, gaps }) => { const g = gaps[app.state.habit]; return g.mean == null ? null : g.mean < 0 ? { p, n, g: { ...g, mean: -g.mean, low: g.low == null ? null : -g.high, high: g.low == null ? null : -g.low }, first: p.b, second: p.a } : { p, n, g, first: p.a, second: p.b }; })
    .filter(Boolean).sort((a, b) => a.p.era.localeCompare(b.p.era) || b.g.mean - a.g.mean);

  return panel(app, view, { id: "pairs", title: "Every pair of teammates", tall: 344, everyone: true, draw(box, scope) {
    legend(box)([["full", INK, "Clear gap"], ["open", GREY, "No clear gap"], ["bar", GREY, "95% interval"]]);
    const plot = wideBox(box, { role: "group", "aria-label": "Pairs" });
    let rows = [];
    const redraw = chart(plot, (svg, w, h) => {
      const { driver, mate, habit } = app.state, [, , , , digits] = q1.habits[habit], eras = [...new Set(rows.map(r => r.p.era))], left = 44, between = eras.length > 1 ? 30 : 0;
      const wide = Math.min(64, (w - left - between) / rows.length), ends = rows.map(r => r.g.high ?? r.g.mean).sort((a, b) => a - b), top = ends.at(-1) * 1.04, bottom = Math.min(0, ...rows.map(r => r.g.low ?? 0)), y = scale(top, bottom - (top - bottom) * .03, 22, h - 54);
      yAxis(svg, y, ticks(bottom, top, 4), left, w, (v, d) => v.toFixed(d).replace("-", "−"));
      make("text", { x: 0, y: 11 }, svg, `${HABIT_UNITS[habit]} ${UPWARD[habit].toLowerCase()} than the teammate`);
      rows.forEach((r, i) => {
        const own = driver && [r.first, r.second].includes(driver) && (!mate || [r.first, r.second].includes(mate)), x = left + (r.p.era === eras[0] ? 0 : between) + (i + .5) * wide, colour = own ? app.colour(r.p.team) : r.g.clear ? INK : GREY, slim = wide < 20;
        const g = make("g", { class: `pair${own ? " mine" : driver ? " other" : ""}`, role: "button", tabindex: i ? -1 : 0, "aria-label": `${drivers[r.first].name} and ${drivers[r.second].name}` }, svg);
        make("rect", { x: x - wide / 2, y: 18, width: wide, height: h - 31, class: "row", rx: 3 }, g);
        estimate(g, { x, y: y(r.g.mean), low: r.g.low == null ? null : y(r.g.low), high: r.g.low == null ? null : y(r.g.high), colour, filled: Boolean(r.g.clear), across: false, r: own ? 5.5 : 4.5 });
        if (slim) make("text", { x: 0, y: 0, transform: `translate(${x + 4} ${h - 17}) rotate(-90)`, class: `code${own ? " strong" : ""}`, style: "font-size:11.5px" }, g, `${drivers[r.first].code} ${drivers[r.second].code}`);
        else {
          make("text", { x, y: h - 33, "text-anchor": "middle", class: `code${own ? " strong" : ""}` }, g, drivers[r.first].code);
          make("text", { x, y: h - 19, "text-anchor": "middle", class: "code quiet" }, g, drivers[r.second].code);
        }
        const words = `${r.g.mean.toFixed(digits)} ${HABIT_UNITS[habit]}\n${drivers[r.first].name} ${UPWARD[habit].toLowerCase()} than ${drivers[r.second].name}\n${count(r.n, "race")}${r.g.low == null ? ", too few for an interval" : `, 95% interval ${span95(r.g.low, r.g.high, digits)}`}`;
        const on = () => { const at = svg.getBoundingClientRect(); say(app, at.left + x, at.top + y(r.g.high ?? r.g.mean), words); }, off = () => say(app, 0, 0, "");
        g.addEventListener("pointerenter", on); g.addEventListener("pointerleave", off); g.addEventListener("focus", () => g.matches(":focus-visible") && on()); g.addEventListener("blur", off);
        g.addEventListener("click", () => { const lead = driver === r.second ? r.second : r.first; app.set(own && mate ? { mate: "" } : { driver: lead, mate: lead === r.first ? r.second : r.first }); });
        g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); g.dispatchEvent(new MouseEvent("click")); } });
      });
      eras.forEach((era, k) => { const at = rows.findIndex(r => r.p.era === era); make("text", { x: left + (k ? between : 0) + at * wide + 4, y: h }, svg, era === "2026" ? "2026 cars" : "2021 to 2025"); });
    });
    plot.addEventListener("keydown", e => {                // arrow keys walk along the pairs, Enter chooses
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key], all = [...plot.querySelectorAll(".pair")], at = all.indexOf(e.target);
      if (step && at >= 0) { e.preventDefault(); all[clamp(at + step, 0, all.length - 1)].focus(); }
    });
    return () => {
      rows = shown();
      scope(`1 dot is 1 pair. The driver named first ${HABIT_WORDS[app.state.habit][0]}.\nClick a pair to follow it.`);
      redraw();
    };
  },
  table: () => ({ columns: ["driver", "teammate", "cars", "habit", "unit", "races", "mean gap", "low 95%", "high 95%", "clear"],
    rows: measurePairs(app).flatMap(({ p, gaps }) => gaps.map((s, k) => [drivers[p.a].name, drivers[p.b].name, p.era, q1.habits[k][0], HABIT_UNITS[k], s.n, s.mean, s.low, s.high, s.low == null ? "" : s.clear ? "yes" : "no"])) }),
  method: () => {
    const { driver, mate, habit } = app.state, [, , , , digits] = q1.habits[habit], unit = HABIT_UNITS[habit], all = shown().filter(r => r.g.low != null);
    // the pair that is chosen, or the clear one with the most races
    const r = all.find(r => driver && mate && [r.first, r.second].includes(driver) && [r.first, r.second].includes(mate)) ?? all.filter(r => r.g.clear && (!driver || [r.first, r.second].includes(driver))).sort((a, b) => b.n - a.n)[0] ?? all.sort((a, b) => b.n - a.n)[0];
    const limits = ["Teammates can choose different [[setups|setup]], so a gap is not only driving style.", "A gap is clear if its interval leaves out 0 and most races agree. By luck, about 5 in 100 would pass.", "[[2026 cars|new cars]] are a separate group.", missingWords(q1)];
    const idea = "Two [[teammates]] drive cars of the same design. A gap between them that lasts over many races points to the driver.";
    if (!r) return { idea, limits: ["An interval needs at least 5 races. This selection has fewer for every pair.", ...limits] };
    const flip = r.first === r.p.a ? 1 : -1, list = r.p.races.filter(x => app.keep(x[0]) && x[habit + 1] != null), values = list.map(x => flip * x[habit + 1]), typical = values.map((v, i) => [Math.abs(v - r.g.mean), i]).sort((a, b) => a[0] - b[0])[0][1], names = [drivers[r.first].name, drivers[r.second].name];
    return { idea, limits, steps: [
      { value: signed(values[typical], digits), unit, title: "The gap in a typical race", text: `${app.raceName(list[typical][0])}: ${names[0]} minus ${names[1]}, over the same [[turns|turn]].` },
      { sign: "→", draw: drawDots(values, Math.max(...values.map(Math.abs)), r.g.mean), title: `The same for ${count(values.length, "race")}`, text: "1 dot is 1 race. The thin line is no gap, the yellow line the average." },
      { sign: "=", value: signed(r.g.mean, digits), unit, title: "The average gap", text: `${names[0]} ${HABIT_WORDS[habit][0]}. This is the dot of this pair in the chart.` },
      { sign: "→", value: r.g.clear ? "Clear" : "Not clear", title: `95% interval: ${span95(r.g.low, r.g.high, digits)}`, text: r.g.clear ? "It leaves out 0, so the gap is larger than the usual change from race to race." : "It includes 0, or the races do not agree, so the gap may be chance." }] };
  } });
}

// The same for the chosen driver and each teammate, or the notebook's result
const matesNow = app => app.pairs().map(p => ({ p, races: p.races.filter(r => app.keep(r[0])) })).filter(x => x.races.length)
  .map(({ p, races }) => ({ p, races, gaps: app.data.q1.habits.map((_, h) => { const values = races.map(r => r[h + 1]).filter(v => v != null); return app.tested() ? { ...p.habits[h], n: values.length } : gapOver(values); }) }));

// One row per teammate, one column per habit. Looks the same for every driver, and the scales never change.
function matesPanel(app, view) {
  const { q1, races, drivers } = app.data, reach = q1.habits.map((_, h) => Math.max(...q1.pairs.map(p => p.habits[h]).filter(g => g.low != null).map(g => Math.abs(g.mean))) * 1.25);
  return panel(app, view, { id: "mates", title: "Against each teammate", tall: 0, draw(box, scope, title) {
    const key = legend(box), table = make("div", { class: "mates" }, box);
    return () => {
      const { driver, mate, habit } = app.state, colour = app.colour(), rows = matesNow(app), name = drivers[driver].name;
      title(`${name} against each teammate`);
      scope(`The middle line is no gap. Click a result to open it in the charts.`);
      key([["full", INK, "Clear gap"], ["open", GREY, "No clear gap"], ["across", GREY, "95% interval"]]);
      keepFocus(table, () => {
        table.replaceChildren(make("span", { class: "corner" }));
        q1.habits.forEach(([habitName], h) => { const head = make("button", { type: "button", class: "habit", "aria-pressed": h === habit }, table); make("b", {}, head, habitName); make("small", {}, head, HABIT_WORDS[h][1]); head.onclick = () => app.set({ habit: h }); });
        for (const { p, races: list, gaps } of rows) {
          const who = make("div", { class: "who-row" }, table), years = [...new Set(list.map(r => races[r[0]].season))];
          if (!photo(app, p.b, who)) make("span", { class: "face" }, who);
          const text = make("div", {}, who);
          make("b", {}, text, drivers[p.b].name);
          make("small", {}, text, `${years.length > 1 ? `${years[0]} to ${years.at(-1)}` : years[0]}, ${count(list.length, "race")}`);
          gaps.forEach((g, h) => {
            const [habitName, low, high, , digits] = q1.habits[h], few = g.low == null, at = v => 50 + clamp(v / reach[h], -1, 1) * 50;
            const words = g.mean == null ? "No data" : few ? "Too few races" : g.clear ? `${Math.abs(g.mean).toFixed(digits)} ${HABIT_UNITS[h]} ${g.mean > 0 ? high : low}` : "No clear gap";
            const cell = make("button", { type: "button", class: `result${g.clear ? " clear" : ""}`, "aria-pressed": h === habit && p.b === mate, "aria-label": `${habitName} against ${drivers[p.b].name}, ${p.era === "2026" ? "2026 cars" : "until 2025"}: ${words}` }, table);
            if (h === habit) cell.classList.add("on");
            make("small", { class: "habit-name" }, cell, habitName);
            make("span", {}, cell, words);
            if (!few) {
              const plot = make("span", { class: "gap-plot" }, cell), from = at(g.low), to = at(g.high);
              make("i", { class: "span", style: `left:${from}%;width:${to - from}%;--k:${g.clear ? colour : GREY}` }, plot);
              make("i", { class: "dot", style: `left:${at(g.mean)}%;--k:${g.clear ? colour : GREY}` }, plot);
              hint(app, cell, () => `${name} against ${drivers[p.b].name}\n${habitName}: ${signed(g.mean, digits)} ${HABIT_UNITS[h]}, 95% interval ${span95(g.low, g.high, digits)}\n${name} is ${g.mean > 0 ? high : low} on average over ${count(g.n, "race")}`);
            }
            cell.onclick = () => app.set(h === habit && p.b === mate ? { mate: "" } : { mate: p.b, habit: h });
          });
        }
      });
    };
  },
  table: () => ({ columns: ["driver", "teammate", "cars", "habit", "unit", "races", "mean gap", "low 95%", "high 95%", "clear"],
    rows: matesNow(app).flatMap(({ p, gaps }) => gaps.map((s, k) => [drivers[p.a].name, drivers[p.b].name, p.era, q1.habits[k][0], HABIT_UNITS[k], s.n, s.mean, s.low, s.high, s.low == null ? "" : s.clear ? "yes" : "no"])) }) });
}

function racesPanel(app, view) {
  const { q1, races, drivers } = app.data, ROUNDS = 24;
  const chosen = () => app.pairs().map(p => ({ p, races: p.races.filter(r => app.keep(r[0])) })).filter(x => x.races.length);
  return panel(app, view, { id: "races", title: "Race by race", tall: 372, draw(box, scope, title) {
    legend(box)([["dot-only", "var(--team)", "1 race"], ["across", INK, "Average with that teammate"], ["band", INK, "95% interval"]]);
    const plot = make("div", { class: "plot" }, box), redraw = chart(plot, (svg, w, h) => {
      const { habit, race, driver } = app.state, [, low, high, , digits] = q1.habits[habit], mine = chosen(), name = drivers[driver]?.name;
      app.links.delete("races");
      const all = mine.flatMap(x => x.races.map(r => ({ session: r[0], v: r[habit + 1], p: x.p }))).filter(r => r.v != null).sort((a, b) => a.session.localeCompare(b.session));
      if (!all.length) return note(svg, w, h, "No race with data for this habit.");
      const seasons = [...new Set(all.map(r => races[r.session].season))], left = 44, bottom = h - 40, wide = (w - left) / seasons.length, few = all.length <= 12;
      const x = s => few ? left + (all.findIndex(r => r.session === s) + .5) * (w - left) / all.length : left + (seasons.indexOf(races[s].season) + (parseInt(s.slice(5, 7)) - .5) / ROUNDS) * wide;
      const reach = 1.1 * Math.max(...all.map(r => Math.abs(r.v)), .01), y = scale(reach, -reach, 24, bottom - 24);   // room for the 2 direction labels
      yAxis(svg, y, ticks(-reach, reach, 4), left, w, (v, d) => signed(v, d));
      const named = !app.state.track && all.every(r => app.raceName(r.session).length * 7.5 < (w - left) / all.length);
      if (few) all.forEach(r => make("text", { x: x(r.session), y: h - 23, "text-anchor": "middle" }, svg, named ? app.raceName(r.session) : races[r.session].season));
      else seasons.forEach((season, i) => {
        if (i) make("line", { x1: left + i * wide, x2: left + i * wide, y1: 6, y2: bottom, class: "axis" }, svg);
        make("text", { x: left + (i + .5) * wide, y: h - 23, "text-anchor": "middle" }, svg, season);
      });
      const points = [];
      for (const { p, races: list } of mine) {
        const values = list.map(r => r[habit + 1]).filter(v => v != null), s = app.tested() ? p.habits[habit] : gapOver(values), colour = app.colour(p.team), runs = [];
        for (const r of all) { if (r.p !== p) { runs.open = false; continue; } if (runs.open) runs.at(-1)[1] = r.session; else { runs.push([r.session, r.session]); runs.open = true; } }
        for (const [from, to] of runs) {                   // the stretches these two drove together
          const x1 = x(from) - 6, x2 = x(to) + 6, label = [drivers[p.b].name, drivers[p.b].code].find(t => t.length * 7 < x2 - x1);
          if (s.low != null) make("rect", { x: x1, y: y(s.high), width: x2 - x1, height: Math.max(1, y(s.low) - y(s.high)), fill: INK, opacity: .16, rx: 2 }, svg);
          if (s.mean != null && values.length > 1) make("line", { x1, x2, y1: y(s.mean), y2: y(s.mean), stroke: INK, "stroke-width": 2, opacity: s.low == null ? .4 : 1 }, svg);
          if (label) make("text", { x: (x1 + x2) / 2, y: h - 5, "text-anchor": "middle", class: "strong" }, svg, label);
        }
        for (const r of all.filter(r => r.p === p)) {
          const on = r.session === race;
          make("circle", { class: "dot", cx: x(r.session), cy: y(r.v), r: on ? 7 : few ? 6 : 4.2, fill: on ? MARK : colour, "fill-opacity": on ? 1 : .75, stroke: on ? PANEL : "none", "stroke-width": 2 }, svg);
          points.push({ x: x(r.session), y: y(r.v), race: r.session, text: `${signed(r.v, digits)} ${HABIT_UNITS[habit]}\n${app.raceName(r.session)}, with ${drivers[p.b].name}` });
        }
      }
      make("text", { x: left + 6, y: 17, class: "halo" }, svg, `${name} ${high} ↑`);
      make("text", { x: left + 6, y: bottom - 8, class: "halo" }, svg, `${name} ${low} ↓`);
      pointLayer(app, "races", "Race by race", svg, w, bottom, points);
    });
    return () => {
      const { driver, habit } = app.state;
      title(`Race by race${app.state.track ? ` at ${app.state.track}` : ""}: ${q1.habits[habit][0].toLowerCase()}`);
      scope(`Above 0, ${drivers[driver].name} ${HABIT_WORDS[habit][0]}${habit === 3 ? "" : " than the teammate"}.\nClick a race to open it in the next chart.`);
      redraw();
    };
  },
  table: () => ({ columns: ["season", "race", "driver", "teammate", ...q1.habits.map((t, k) => `${t[0].toLowerCase()} gap (${HABIT_UNITS[k]})`)],
    rows: chosen().flatMap(({ p, races: list }) => list.map(r => [String(races[r[0]].season), races[r[0]].event, drivers[p.a].name, drivers[p.b].name, ...r.slice(1)])) }) });
}

function turnPanel(app, view) {
  const { races, corners, outlines, drivers } = app.data, files = new Map();
  let turns = {}, shown = [], owner = new Map(), asked = 0, place = "", now = null, failed = [], at = () => null, spot = [], run = () => {}, stop = () => {};
  const names = () => { const pair = owner.get(shown.at(-1)), mates = new Set(shown.map(s => owner.get(s).b)); return [drivers[pair.a].name, mates.size > 1 ? "Teammates" : drivers[pair.b].name]; };

  return panel(app, view, { id: "turn", title: "Through one turn", tall: 452, draw(box, scope, title) {
    const two = make("div", { class: "two" }, box), mapBox = make("div", { class: "plot map", role: "radiogroup", "aria-label": "Turn" }, two), side = make("div", { class: "side-plot" }, two);
    const key = make("div", { class: "key" }, side), traceBox = make("div", { class: "plot" }, side), again = make("button", { type: "button", class: "quiet-button" });
    again.textContent = "▶ Drive it";
    again.onclick = () => run();

    const drawMap = chart(mapBox, (svg, w, h) => {
      if (!shown.length) return;
      const main = shown.at(-1), ours = corners[main][0][0].startsWith("M"), path = trackPath(outlines[races[main].shape], w, ours ? h - 22 : h, 32), ring = `${path.d}Z`;
      make("path", { d: ring, class: "track-line" }, svg); make("path", { d: ring, class: "track-top" }, svg);
      const middle = [meanOf(path.px), meanOf(path.py)], placed = [], here = corners[main].find(c => c[0] === app.turn);
      if (here) {
        const start = path.metresOf(here[1], here[2]), steps = [...Array(37).keys()].map(i => path.at(start - 240 + i * 10));
        make("path", { d: line(steps.map(s => s[0]), steps.map(s => s[1])), class: "stretch" }, svg);
        at = m => path.at(start + m);
      }
      const size = ours ? 13 : 11;
      for (const [name, cx, cy] of corners[main]) {
        const [px, py] = path.place(cx, cy), out = Math.atan2(py - middle[1], px - middle[0]);   // outside the track, or the nearest free place
        const spaces = [18, 27, 36].flatMap(far => [0, .7, -.7, 1.4, -1.4, 3.1].map(t => [clamp(px + far * Math.cos(out + t), size + 2, w - size - 2), clamp(py + far * Math.sin(out + t), size + 2, h - size - 2)]));
        const room = ([x, y]) => Math.min(99, ...placed.map(([qx, qy]) => Math.hypot(qx - x, qy - y))), [x, y] = spaces.find(s => room(s) > size * 2 + 2) ?? spaces.reduce((a, b) => room(b) > room(a) ? b : a);
        placed.push([x, y]);
        const on = name === app.turn, ok = Boolean(turns[name]), g = make("g", { class: `turn${ok ? "" : " off"}`, role: "radio", "aria-checked": on, "aria-label": `Turn ${name}`, tabindex: on ? 0 : -1 }, svg);
        make("circle", { cx: x, cy: y, r: 16, fill: "transparent" }, g);
        make("circle", { cx: x, cy: y, r: on ? size + 2.5 : size, class: "disc" }, g);
        make("text", { x, y: y + 1 }, g, name);
        if (ok) g.addEventListener("click", () => app.set({ turn: name })); else hint(app, g, `Turn ${name}: no speed data for both drivers`);
      }
      if (ours) make("text", { x: 0, y: h - 2 }, svg, "Our own turn numbers, not the official ones");
      spot = [1, 0].map(i => make("circle", { r: 6, fill: i ? INK : app.colour(owner.get(main).team), stroke: PANEL, "stroke-width": 2, visibility: "hidden" }, svg));
    });

    const drawTrace = chart(traceBox, (svg, w, h) => {
      if (!shown.length) return;
      if (!now) return note(svg, w, h, failed.length ? "The speeds did not load. Choose the race again." : "No speed data for both drivers here.");
      const two = now.two, speeds = two.flatMap(t => t[1]), left = 40, bottom = h - 26, x = scale(Math.min(...two.map(t => t[0][0])), Math.max(...two.map(t => t[0].at(-1))), left, w - 6);
      const y = scale(Math.max(...speeds) + 8, Math.min(...speeds) - 8, 10, bottom), pair = owner.get(shown.at(-1)), who = names(), colours = [app.colour(pair.team), INK];
      yAxis(svg, y, ticks(Math.min(...speeds), Math.max(...speeds), 4), left, w - 6, v => v);
      make("line", { x1: x(0), x2: x(0), y1: 10, y2: bottom, class: "zero" }, svg);
      for (const m of [-200, -100, 0, 100]) if (x(m) >= left && x(m) <= w - 14) make("text", { x: x(m), y: h - 6, "text-anchor": "middle", class: m ? null : "strong" }, svg, m ? `${signed(m, 0)} m` : `Turn ${app.turn}`);
      two.forEach(([m, v], i) => make("path", { d: line(m.map(x), v.map(y)), fill: "none", stroke: colours[i], "stroke-width": 2.5, "stroke-dasharray": i ? "6 5" : null, "stroke-linejoin": "round" }, svg));
      const cross = make("g", { visibility: "hidden" }, svg), rule = make("line", { y1: 10, y2: bottom, stroke: GREY }, cross), dots = colours.map(c => make("circle", { r: 5, fill: c, stroke: PANEL, "stroke-width": 2 }, cross));
      const place = (ms, words) => {                       // both drivers at these metres, on the lines and on the map
        const v = two.map((t, i) => between(t[0], t[1], ms[i]));
        cross.setAttribute("visibility", "visible");
        rule.setAttribute("x1", x(ms[0])); rule.setAttribute("x2", x(ms[0])); rule.style.display = words ? "" : "none";
        dots.forEach((d, i) => { d.setAttribute("cx", x(ms[i])); d.setAttribute("cy", y(v[i])); });
        spot.forEach((d, k) => { const p = at(ms[1 - k]); if (p) { d.setAttribute("cx", p[0]); d.setAttribute("cy", p[1]); d.setAttribute("visibility", "visible"); } });
        return v;
      };
      const hide = () => { cross.setAttribute("visibility", "hidden"); spot.forEach(d => d.setAttribute("visibility", "hidden")); say(app, 0, 0, ""); };
      const area = make("rect", { width: w, height: h, fill: "transparent" }, svg), steps = two[0][0].filter(m => two[1][0].includes(m));
      area.addEventListener("pointermove", e => {
        stop();
        const r = svg.getBoundingClientRect(), m = steps.reduce((a, b) => Math.abs(x(b) - e.clientX + r.left) < Math.abs(x(a) - e.clientX + r.left) ? b : a), v = place([m, m], true);
        say(app, r.left + x(m), r.top + 10, `${v[0].toFixed(0)} km/h ${who[0]}\n${v[1].toFixed(0)} km/h ${who[1]}\n${signed(v[0] - v[1])} km/h, ${m ? `${Math.abs(m)} m ${m < 0 ? "before" : "after"} the turn` : "at the turn"}`);
      });
      area.addEventListener("pointerleave", hide);
      run = () => {                                        // both enter the stretch together and drive at their own speed, once, in real time
        stop();
        const clocks = two.map(([m, v]) => cornerClock(m, v)), long = Math.max(...clocks.map(c => c.at(-1)));
        stop = play(long * 1000, p => place(clocks.map((c, i) => between(c, two[i][0], p * long)), false), () => setTimeout(hide, 900));
      };
    });
    arrows(mapBox, ".turn:not(.off)");

    return async () => {
      const { track, race, turn } = app.state, ask = ++asked, before = place, missing = [];
      const pairOf = new Map(app.pairs().flatMap(p => p.races.map(r => [r[0], p]))), kept = [...pairOf.keys()].filter(app.keep).sort(), found = pairOf.has(race) ? race : kept.at(-1), next = track || (found && races[found].track);
      const there = kept.filter(s => races[s].track === next), old = there.filter(s => races[s].season < 2026), wanted = pairOf.has(race) && races[race].track === next ? [race] : old.length ? old : there;
      stop();
      if (wanted.length) await Promise.all(wanted.filter(s => !files.has(s)).map(async s => files.set(s, await fetch(`${app.files}traces/${s}.json`).then(r => r.json()).catch(() => { missing.push(s); return {}; }))));
      if (ask !== asked) return;                           // something else was picked while this loaded
      [owner, shown, place, failed] = [pairOf, wanted, next, missing];   // all together: the table and the chart belong to the same races
      turns = shown.length ? turnSpeeds(shown, files, corners, owner) : {};
      missing.forEach(s => files.delete(s));               // ask for it again next time
      app.turn = turns[turn] ? turn : before === place && turns[app.turn] ? app.turn : Object.keys(turns)[0];
      now = turns[app.turn];
      if (!shown.length) return;
      title(`Through turn ${app.turn ?? "–"} at ${place}`);
      scope(`${shown.length > 1 ? `Average of ${now?.of ?? "no race"}` : app.raceName(shown[0])}. The speed of both drivers, before and after the turn.\nClick another turn on the map.`);
      const [a, b] = names();
      key.replaceChildren();
      make("span", {}, key).append(make("i", { class: "solid" }), a);
      make("span", {}, key).append(make("i", { class: "dashed" }), b);
      make("span", { class: "unit" }, key, "km/h");
      key.append(again);
      drawMap(); drawTrace();
    };
  },
  table: () => { const pair = shown.length && owner.get(shown.at(-1)); return { columns: ["track", "turn", "metres from turn", "driver", "speed (km/h)", "races"],
    rows: !now ? [] : now.two.flatMap(([m, v], i) => m.map((d, k) => [place, app.turn, d, i && new Set(shown.map(s => owner.get(s).b)).size > 1 ? "teammates" : drivers[i ? pair.b : pair.a].name, v[k], now.each?.length ?? 1])) }; },
  method: () => ({ idea: "Each line is the median speed of a driver's [[clean laps|clean lap]] in this turn, read every 20 m.",
    limits: ["Several years are averaged only where both drivers have data at the same points of the same turn.", "This is one turn. The tested gaps above use every turn of every race."] }) });
}
