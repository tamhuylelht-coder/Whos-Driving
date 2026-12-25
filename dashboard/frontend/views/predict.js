// Q3: who each method picks in every race, then one race where the grid can be changed.

const PICKS = { Pole: ["Always first on the grid", "First place"], "Without style": ["Model without style", "Without style"], "With style": ["Model with style", "With style"] };

// The races shown: the chosen years, or the tested year 2025 if none is chosen
function seasonOf(app) {
  const { q3, races } = app.data;
  return Object.keys(q3.races).filter(s => app.keep(s) && (races[s].season === TESTED_YEAR || app.state.seasons.length)).sort();
}

function predict(app, view) {
  const { q3, races, drivers } = app.data, [GRID, WITHOUT, WITH] = q3.names, top = heading(app, view, "Does driving style help predict the winner?"), box = make("div", { class: "grid" }, view);
  const one = new Map(Object.entries(q3.races).map(([session, rows]) => {
    const now = q3.models[races[session].season], chance = Object.fromEntries([WITHOUT, WITH].map(name => [name, winChances(rows, now.models[name], now)])), won = rows.findIndex(r => r.win);
    return [session, { rows, chance, won, help: Math.log(chance[WITH][won]) - Math.log(chance[WITHOUT][won]) }];
  }));
  const winner = s => drivers[one.get(s).rows[one.get(s).won].driver_id].name;
  const effect = () => {                                   // how much style lowers the log loss, above 0 is better
    const helps = seasonOf(app).map(s => one.get(s).help), span = app.tested() ? [-q3.test.high, -q3.test.low] : raceInterval(helps.map(v => [v, 1]));
    return { mean: helps.length ? meanOf(helps) : null, low: span?.[0], high: span?.[1] };
  };
  const raceNow = () => { const kept = seasonOf(app); return kept.includes(app.state.race) ? app.state.race : kept.at(-1); };

  // ---------------------------------------------------------------- every race
  const every = panel(app, box, { id: "season", title: "Every race: was the winner named?", tall: 392, everyone: true, draw(body, scope) {
    legend(body)([["full", MARK, "Winner named"], ["open", MARK, "Among the first 3 names"], ["open", FAINT, "Not among them"], ["block", INK, "Style made the forecast better"], ["block", GREY, "Style made it worse"]]);
    const redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      const kept = seasonOf(app), n = kept.length, left = w < 560 ? 92 : 172, right = w - (w < 560 ? 62 : 150), step = (right - left) / n, r = Math.min(6.5, step * .36), row = 30, now = raceNow(), x = i => left + (i + .5) * step;
      if (!n) return;
      const base = row * 3 + 34, bottom = h - 24, helps = kept.map(s => one.get(s).help), reach = Math.max(.6, ...helps.map(Math.abs)) * 1.05, y = scale(reach, -reach, base, bottom);
      const mark = make("rect", { y: 0, width: step, height: bottom, class: "race-mark", rx: 3, x: x(kept.indexOf(now)) - step / 2, visibility: kept.includes(now) ? "visible" : "hidden" }, svg), over = make("rect", { y: 0, width: step, height: bottom, class: "race-over", rx: 3, visibility: "hidden" }, svg);
      mark.setAttribute("aria-hidden", "true");
      const at = kept.indexOf(now), name = races[now].event.replace("Grand Prix", "GP"), marked = at < 0 ? null : { name, end: at > n / 2, x: x(at) + (at > n / 2 ? step / 2 : -step / 2), wide: name.length * 7 };
      Object.entries(PICKS).forEach(([key, name], k) => {
        const cy = (k + .5) * row;
        make("text", { x: 0, y: cy + 4.5, class: "ink" }, svg, w < 560 ? name[1] : name[0]);
        kept.forEach((s, i) => make("circle", { cx: x(i), cy, r, fill: q3.picks[key][s] ? MARK : "none", stroke: q3.top3[key][s] ? MARK : FAINT, "stroke-width": 1.5 }, svg));
        const total = all => kept.reduce((sum, s) => sum + all[key][s], 0);
        make("text", { x: right + 62, y: cy + 4.5, "text-anchor": "end", class: "strong" }, svg, `${total(q3.picks)} of ${n}`);
        if (w >= 560) make("text", { x: w, y: cy + 4.5, "text-anchor": "end" }, svg, `${total(q3.top3)} in first 3`);
      });
      make("line", { x1: left, x2: right, y1: y(0), y2: y(0), class: "zero" }, svg);
      make("text", { x: 0, y: y(0) - 10, class: "ink" }, svg, "Style helps ↑"); make("text", { x: 0, y: y(0) + 20 }, svg, "Style hurts ↓");
      const bar = Math.min(14, step * .6);
      helps.forEach((v, i) => make("rect", { x: x(i) - bar / 2, y: Math.min(y(0), y(v)), width: bar, height: Math.max(1.5, Math.abs(y(v) - y(0))), rx: Math.min(2, bar / 3), fill: v > 0 ? INK : GREY, opacity: v > 0 ? 1 : .7 }, svg));
      kept.forEach((s, i) => { if (!i || races[s].season !== races[kept[i - 1]].season) { if (i) make("line", { x1: x(i) - step / 2, x2: x(i) - step / 2, y1: 0, y2: bottom, class: "axis" }, svg); if (!marked || Math.abs(x(i) - step / 2 - (marked.end ? marked.x - marked.wide : marked.x)) > marked.wide + 8 || w < 560) make("text", { x: x(i) - step / 2 + 4, y: h - 5 }, svg, races[s].season); } });
      if (marked && w >= 560) make("text", { x: marked.x, y: h - 5, "text-anchor": marked.end ? "end" : "start", class: "mark" }, svg, marked.name);
      const area = make("rect", { x: left, width: right - left, height: bottom, fill: "transparent", style: "cursor:pointer" }, svg), find = e => clamp(Math.floor((e.clientX - svg.getBoundingClientRect().left - left) / step), 0, n - 1);
      const pick = i => app.set({ race: app.state.race === kept[i] ? "" : kept[i] }), show = i => {
        const s = kept[i], at = svg.getBoundingClientRect(), text = s && `${app.raceName(s)}: ${winner(s)} won\n${Object.entries(PICKS).map(([key, name]) => `${name[1]}: ${q3.picks[key][s] ? "right" : q3.top3[key][s] ? "among the first 3" : "wrong"}`).join("\n")}\nStyle ${one.get(s).help > 0 ? "raised" : "lowered"} the winner's chance`;
        over.setAttribute("visibility", s ? "visible" : "hidden");
        if (s) over.setAttribute("x", x(i) - step / 2);
        app.links.forEach(link => link(s ?? null));
        say(app, at.left + x(i ?? 0), at.top, text ?? "");
        return text;
      };
      walk(area, "Every race", n, kept.indexOf(now), show, pick);
      area.addEventListener("pointermove", e => {
        show(find(e));
      });
      area.addEventListener("pointerleave", () => show(null));
      area.addEventListener("click", e => pick(find(e)));
    });
    return () => {
      const e = effect();
      scope(`1 column is 1 race. The bars show how much [[driving style|style]] lowers the log loss: on average ${signed(e.mean, 2)}${e.low == null ? "" : `, 95% interval ${span95(e.low, e.high, 2)}`}.\nClick a race to open it below.`);
      redraw();
    };
  },
  table: () => ({ columns: ["season", "race", "winner", ...Object.values(PICKS).map(p => `${p[1].toLowerCase()} right`), ...Object.values(PICKS).map(p => `${p[1].toLowerCase()} in first 3`), "lower error with style"], rows: seasonOf(app).map(s => [String(races[s].season), races[s].event, winner(s), ...[q3.picks, q3.top3].flatMap(all => Object.keys(PICKS).map(k => all[k][s] ? "yes" : "no")), one.get(s).help]) }),
  method: () => {
    const s = raceNow(), race = one.get(s), e = effect(), [without, style] = [WITHOUT, WITH].map(k => race.chance[k][race.won]);
    return { idea: "The same model with and without [[driving style|style]]. If style matters, the second one must be less surprised by the real winner.",
      steps: [
        { value: percent(without), title: "Without style", text: `The chance it gave ${winner(s)}, who won the ${app.raceName(s)}. It knows the place on the [[grid]] and the [[team pace]].` },
        { sign: "→", value: percent(style), title: "With style", text: "The same model, which also knows the 4 habits from earlier races." },
        { sign: "=", value: signed(race.help, 2), title: "The bar of this race", text: "The fall in log loss: the logarithm of the second chance minus that of the first." },
        { sign: "→", value: signed(e.mean, 2), title: `Average of ${count(seasonOf(app).length, "race")}`, text: e.low == null ? "Too few races for an interval." : `95% interval ${span95(e.low, e.high, 2)}. ${e.low > 0 || e.high < 0 ? "It leaves out 0." : "It includes 0, so style does not clearly help."}` }],
      limits: ["A logistic regression gives every driver a chance, and the chances of one race add up to 100%. It learns only from the years before the race.", "The notebook tests 2025. For 2022 to 2024 we use the same model, and the interval is a t-interval over races."] };
  } });

  const grid = gridPanel(app, box, raceNow), chances = chancePanel(app, box, one), inputs = weightPanel(app, box, raceNow), mixed = mixedPanel(app, box), finish = finishPanel(app, box);
  return { update() {
    const kept = seasonOf(app), n = kept.length, won = key => kept.reduce((sum, s) => sum + q3.picks[key][s], 0), e = effect();
    const better = kept.filter(s => one.get(s).help > 0).length, sure = e.low > 0 || e.high < 0;
    top.answer(`${app.tested() ? "Not clearly: with" : "With"} style the model names ${won("With style")} of ${count(n, "winner")}, without it ${won("Without style")}.`,
      `Always picking the first car on the [[grid]] gets ${won("Pole")}. ${e.low == null ? "Too few races to test whether style helps." : sure ? `Here style ${e.low > 0 ? "lowers" : "raises"} the error, but ${TESTED_YEAR} alone, the year of our test, shows no clear gain.` : `Style made the forecast better in ${better} of ${count(n, "race")}.`}`);
    [every, grid, chances, inputs, mixed, finish].forEach(p => p.update());
  } };
}

const axisRoom = stage => parseFloat(getComputedStyle(stage).marginLeft);

// The starting grid of one race. Every car can be moved, and the chances follow.
function gridPanel(app, view, raceNow) {
  const { q3, races, drivers } = app.data;
  let session = "", rows = [], lanes = new Map(), moved = false;
  return panel(app, view, { id: "whatif", title: "Change the grid", tall: 486, draw(body, scope, title) {
    const bar = make("div", { class: "line" }, body), knows = make("div", { class: "switch", role: "group", "aria-label": "What the model knows" }), reset = make("button", { type: "button", class: "quiet-button", hidden: "" });
    make("span", {}, bar, "The model knows"); bar.append(knows, reset);
    reset.textContent = "Back to the real grid";
    const stage = make("div", { class: "stage" }, body), axis = make("svg", { class: "stage-axis", width: "100%", height: "100%", "aria-hidden": "true" }, stage), boxes = make("div", { class: "lanes" }, stage), places = make("div", { class: "places" }, stage);
    make("p", { class: "axis-name" }, stage, "Starting place, 1 is the front");
    const placeOf = id => [...rows].sort((a, b) => a.grid - b.grid).findIndex(r => r.driver_id === id) + 1;   // 2 cars can share the last place

    function build() {
      boxes.replaceChildren(); places.replaceChildren(); lanes = new Map();
      for (let i = 0; i < rows.length; i++) make("span", { style: `left:${i / rows.length * 100}%;width:${100 / rows.length}%` }, places, i + 1);
      for (const row of rows) {
        const d = drivers[row.driver_id], lane = make("button", { type: "button", class: "lane", style: `width:${100 / rows.length}%;--c:${q3.teams[races[session].season][row.team]}` }, boxes);
        if (row.win) make("span", { class: "won" }, lane, "Won");
        const odds = make("span", { class: "odds" }, lane), beam = make("span", { class: "beam" }, lane), was = make("span", { class: "was", hidden: "" }, lane);
        lane.insertAdjacentHTML("beforeend", CAR_FROM_ABOVE);
        make("span", { class: "code" }, lane, d.code);
        lanes.set(row.driver_id, { lane, odds, beam, was });
        hold(lane, row.driver_id);
        hint(app, lane, () => lane.classList.contains("held") ? "" : `${d.full}, starts ${placeOf(row.driver_id)}`);
      }
    }
    function hold(lane, id) {                              // drag a car sideways, or use the arrow keys
      let from = null;
      const to = place => { const next = clamp(place, 1, rows.length); if (next !== placeOf(id)) { rows = moveDriver(rows, id, next); moved = true; update(); } };
      lane.addEventListener("pointerdown", e => { from = e.clientX; lane.setPointerCapture(e.pointerId); lane.classList.add("held"); say(app, 0, 0, ""); });
      lane.addEventListener("pointermove", e => { if (from == null) return; const r = boxes.getBoundingClientRect(); to(Math.floor((e.clientX - r.left) / r.width * rows.length) + 1); });
      for (const end of ["pointerup", "pointercancel"]) lane.addEventListener(end, () => { from = null; lane.classList.remove("held"); });
      lane.addEventListener("keydown", e => { const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (step) { e.preventDefault(); to(placeOf(id) + step); } });
    }
    function update() {
      if (!session || boxes.clientHeight < 60) return;
      const now = q3.models[races[session].season], model = now.models[q3.names[app.state.knows]], real = q3.races[session], chances = winChances(rows, model, now), before = winChances(real, model, now);
      const high = Math.min(1, Math.ceil(Math.max(...chances, ...(moved ? before : [0])) * 10 + .2) / 10), best = chances.indexOf(Math.max(...chances));   // the axis ends at a full 10%
      const one = lanes.get(rows[0].driver_id).lane, foot = one.querySelector(".top-car").getBoundingClientRect().height + one.querySelector(".code").getBoundingClientRect().height + 10, room = Math.max(40, boxes.clientHeight - foot - 58), y = v => boxes.clientHeight - foot - v / high * room;
      axis.replaceChildren();
      for (const v of ticks(0, high, 4)) { make("line", { x1: 0, x2: boxes.clientWidth, y1: y(v), y2: y(v), class: v ? "axis" : "zero" }, axis); make("text", { x: -8, y: y(v) + 4, "text-anchor": "end" }, axis, percent(v)); }
      make("text", { x: 0, y: y(high) - 34, "text-anchor": "start", class: "ink", dx: -axisRoom(stage) }, axis, "Chance to win");
      rows.forEach((row, i) => {
        const { lane, odds, beam, was } = lanes.get(row.driver_id), tall = chances[i] / high * room, old = before[real.findIndex(r => r.driver_id === row.driver_id)] / high * room;
        lane.style.left = `${(placeOf(row.driver_id) - 1) / rows.length * 100}%`;
        odds.textContent = chances[i] >= .005 ? `${Math.round(chances[i] * 100)}%` : "<1%";
        beam.style.height = `${tall}px`;
        lane.classList.toggle("best", i === best); lane.classList.toggle("tiny", chances[i] < .005); lane.classList.toggle("mine", row.driver_id === app.state.driver);
        lane.setAttribute("aria-label", `${drivers[row.driver_id].full}, place ${placeOf(row.driver_id)}, win chance ${(chances[i] * 100).toFixed(1)}%. Arrow keys move the car.`);
        was.hidden = !moved || Math.abs(tall - old) < 3;
        was.style.bottom = `${old + foot}px`;
      });
      reset.hidden = !moved;
      scope(moved ? "Dashed lines: the chances on the real [[grid]]." : "What if the cars had started in another order?\nDrag a car to another place on the [[grid]], and every chance to win follows.");
    }
    reset.onclick = () => { rows = q3.races[session].map(r => ({ ...r })); moved = false; update(); };
    new ResizeObserver(update).observe(boxes);
    return () => {
      choices(knows, [[0, "Grid"], [1, "+ Team pace"], [2, "+ Driving style"]], app.state.knows, k => app.set({ knows: k }));
      const wanted = raceNow();
      if (wanted && wanted !== session) { session = wanted; moved = false; rows = q3.races[session].map(r => ({ ...r })); build(); }
      title(`Change the grid: ${app.raceName(session)}`);
      update();
    };
  } });
}

function chancePanel(app, view, one) {
  const { q3, races, drivers } = app.data, [, WITHOUT, WITH] = q3.names;
  const mine = () => seasonOf(app).map(s => ({ s, i: app.state.driver ? one.get(s).rows.findIndex(r => r.driver_id === app.state.driver) : one.get(s).won })).filter(x => x.i >= 0);
  return panel(app, view, { id: "chances", title: "The chance each winner had", tall: 344, wide: 7, draw(body, scope, title) {
    const key = legend(body), redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      app.links.delete("chances");
      const list = mine();
      if (!list.length) return note(svg, w, h, `${drivers[app.state.driver]?.name} is not in these races.`);
      // Every chosen year has its place on the axis: as many steps as that year has races, and room for 2 words if there was none
      const years = app.state.seasons.length ? [...app.state.seasons] : [TESTED_YEAR], held = seasonOf(app), groups = years.map(year => ({ year, own: held.filter(s => races[s].season === year) }));
      const at = (x, name) => one.get(x.s).chance[name][x.i], left = 44, bottom = h - 24, high = Math.min(1, Math.max(.1, ...list.map(x => Math.max(at(x, WITH), at(x, WITHOUT)))) * 1.1), y = scale(high, 0, 8, bottom), blank = Math.min(56, (w - left) / years.length), step = (w - left - blank * groups.filter(g => !g.own.length).length) / held.length, colour = app.state.driver ? app.colour() : INK, points = [];
      yAxis(svg, y, ticks(0, high, 3), left, w, v => percent(v));
      const place = new Map();
      let from = left;
      groups.forEach(({ year, own }, k) => {
        const wide = own.length ? own.length * step : blank;
        own.forEach((s, i) => place.set(s, from + (i + .5) * step));
        if (k) make("line", { x1: from, x2: from, y1: 0, y2: h - 6, class: "axis" }, svg);
        make("text", { x: from + wide / 2, y: h - 5, "text-anchor": "middle", class: "ink" }, svg, year);
        if (!own.length) make("text", { x: from + wide / 2, y: bottom - 10, "text-anchor": "middle" }, svg, "No race");
        from += wide;
      });
      list.forEach(x => {
        const px = place.get(x.s), a = at(x, WITHOUT), b = at(x, WITH), won = one.get(x.s).won === x.i, on = x.s === app.state.race;
        if (won && app.state.driver) make("rect", { x: px - Math.min(9, step * .4), y: 8, width: Math.min(18, step * .8), height: bottom - 8, fill: MARK, opacity: .16, rx: 3 }, svg);
        make("line", { x1: px, x2: px, y1: y(a), y2: y(b), stroke: colour, "stroke-width": 1.5 }, svg);
        make("circle", { cx: px, cy: y(a), r: Math.min(4, step * .3), fill: PANEL, stroke: GREY, "stroke-width": 1.5 }, svg);
        make("circle", { cx: px, cy: y(b), r: Math.min(5, step * .36), fill: on ? MARK : colour }, svg);
        points.push({ x: px, y: y(b), race: x.s, text: `${percent(b)} with style, ${percent(a)} without\n${app.raceName(x.s)}: ${drivers[one.get(x.s).rows[one.get(x.s).won].driver_id].name} won` });
      });
      pointLayer(app, "chances", "Win chances", svg, w, bottom, points);
    });
    return () => {
      const { driver, track } = app.state, place = track ? ` at ${track}` : "";
      title(driver ? `Win chance of ${drivers[driver].name}${place}` : `The chance each winner had${place}`);
      scope(driver ? "What the model said before each race." : "What the model said before each race, for the driver who then won it.");
      key([["full", driver ? app.colour() : INK, "With style"], ["open", GREY, "Without style"], ...(driver ? [["glow", MARK, `Won by ${drivers[driver].name}`]] : [])]);
      redraw();
    };
  },
  table: () => ({ columns: ["race", "driver", "chance without style", "chance with style", "won"], rows: mine().map(x => [app.raceName(x.s), drivers[one.get(x.s).rows[x.i].driver_id].name, one.get(x.s).chance[WITHOUT][x.i], one.get(x.s).chance[WITH][x.i], one.get(x.s).won === x.i ? "yes" : "no"]) }) });
}

function weightPanel(app, view, raceNow) {
  const { q3, races } = app.data, NAMES = { grid: "Starting place", team_pace: "Team pace", brake_start_m_rel: "Braking", min_speed_kph_rel: "Corner speed", throttle_on_m_rel: "Throttle", apex_gear_rel: "Gear" };
  return panel(app, view, { id: "weights", title: "What moves the chance", tall: 344, wide: 5, draw(body, scope) {
    legend(body)([["block", GREY, "Start and team"], ["block", MARK, "Driving style"]]);
    const redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      const session = raceNow();
      if (!session) return;
      const models = q3.models[races[session].season].models, model = models[q3.names[app.state.knows]], top = Math.max(...q3.names.flatMap(n => models[n].coef.map(Math.abs))), row = Math.min(34, h / q3.inputs.length), left = 118;
      q3.inputs.forEach((input, i) => {
        const k = model.inputs.indexOf(input), y = (i + .5) * row, on = k >= 0;
        make("text", { x: 0, y: y + 4.5, class: on ? "ink" : null, opacity: on ? 1 : .55 }, svg, NAMES[input]);
        if (on) make("rect", { x: left, y: y - 5, width: Math.max(2, Math.abs(model.coef[k]) / top * (w - left - 8)), height: 10, rx: 2, fill: i > 1 ? MARK : GREY }, svg);
        else make("text", { x: left, y: y + 4.5, opacity: .55 }, svg, "not used");
      });
    });
    return () => { const s = raceNow(); scope(s ? `The longer the bar, the more it counts in the ${races[s].season} model.\nWith corner speed as the only habit it names ${q3.alone.speed} winners of ${TESTED_YEAR}, with the other 3 habits ${q3.alone.others}.` : ""); redraw(); };
  },
  method: () => ({ idea: "All inputs are put on the same scale, so a longer bar is a larger weight in the logistic regression.",
    limits: ["Corner speed is also linked to how fast the car is. So what helps looks more like speed than driving style (section 7.4 of the notebook on Q3)."] }) });
}

// The check of the notebook: styles that belong to other drivers must not help.
function mixedPanel(app, view) {
  const { error } = app.data.q3, best = Math.min(...error.mixed), beaten = error.mixed.filter(v => v > error.real).length, all = error.mixed.length;
  return panel(app, view, { id: "mixed", title: "Would any driver's style do?", tall: 344, wide: 6, everyone: true, draw(body, scope) {
    const redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      const values = [error.real, error.without, ...error.mixed], left = 104, room = .02, x = scale(Math.min(...values) - room, Math.max(...values) + room, left, w - 8), row = Math.min(58, (h - 44) / 3), low = row * 3;
      for (const v of ticks(Math.min(...values) - room, Math.max(...values) + room, 4)) { make("line", { x1: x(v), x2: x(v), y1: 0, y2: low, class: "axis" }, svg); make("text", { x: x(v), y: low + 18, "text-anchor": "middle" }, svg, v.toFixed(2)); }
      make("text", { x: left, y: low + 38 }, svg, "← Smaller error"); make("text", { x: w - 8, y: low + 38, "text-anchor": "end" }, svg, "Log loss");
      [["Real style", [error.real]], ["Mixed-up style", error.mixed], ["Without style", [error.without]]].forEach(([name, list, ], i) => {
        const y = (i + .5) * row;
        make("text", { x: 0, y: y + 4.5, class: "ink" }, svg, name);
        list.forEach((v, k) => hint(app, make("circle", { cx: x(v), cy: y + (list.length > 1 ? scatter(k) * row * .6 : 0), r: list.length > 1 ? 4.5 : 7, fill: i ? GREY : MARK, "fill-opacity": list.length > 1 ? .75 : 1 }, svg), `${name}\nLog loss ${v.toFixed(3)}`));
        if (list.length === 1) make("text", i ? { x: x(list[0]) - 13, y: y + 4.5, "text-anchor": "end", class: "strong" } : { x: x(list[0]) + 13, y: y + 4.5, class: "strong" }, svg, list[0].toFixed(2));
      });
    });
    return () => { scope(`No: real [[style]] has a smaller error than ${beaten === all ? `all ${all}` : `${beaten} of ${all}`} models with the styles mixed up.\nAll races of ${TESTED_YEAR}.`); redraw(); };
  },
  table: () => ({ columns: ["model", "log loss"], rows: [["real style", error.real], ["without style", error.without], ...error.mixed.map((v, i) => [`mixed-up style ${i + 1}`, v])] }),
  method: () => ({ idea: "If style meant nothing, the style of another driver would work just as well.",
    steps: [
      { value: error.without.toFixed(2), title: "Error without style", text: "Log loss: how surprised the model is by the real winner. Smaller is better." },
      { sign: "→", value: meanOf(error.mixed).toFixed(2), title: "With mixed-up style", text: `The average of ${all} runs. The best of them gets ${best.toFixed(2)}.` },
      { sign: "→", value: error.real.toFixed(2), title: "With real style", text: beaten === all ? "Smaller than in every mixed-up run, so the model did learn something from style." : "Some mixed-up runs do as well." }],
    limits: ["This does not make the gain certain. With other races the result could turn: the interval in the first chart includes 0.", "The filters do not change this chart.", "What the model learned may still be the speed of the car. See the chart “What moves the chance”."] }) });
}

// Why the first place on the grid is so hard to beat
function finishPanel(app, view) {
  const { finish } = app.data.q3, places = finish.places, last = Math.max(...places.map(p => p[0]));
  return panel(app, view, { id: "finish", title: "Where cars finish, by starting place", tall: 344, wide: 6, everyone: true, draw(body, scope) {
    const redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      const left = 44, bottom = h - 44, x = scale(1, last, left + 12, w - 12), y = scale(1, last, 12, bottom - 8);
      for (const v of [1, 5, 10, 15, 20].filter(v => v <= last)) { make("line", { x1: left, x2: w, y1: y(v), y2: y(v), class: "axis" }, svg); make("text", { x: left - 10, y: y(v) + 4.5, "text-anchor": "end" }, svg, v); make("text", { x: x(v), y: bottom + 16, "text-anchor": "middle" }, svg, v); }
      make("text", { x: (left + w) / 2, y: h - 5, "text-anchor": "middle" }, svg, "Starting place");
      make("line", { x1: x(1), y1: y(1), x2: x(last), y2: y(last), stroke: GREY, "stroke-width": 1.5, "stroke-dasharray": "4 5" }, svg);
      make("path", { d: line(places.map(p => x(p[0])), places.map(p => y(p[1]))), fill: "none", stroke: INK, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      places.forEach(([from, to, cars]) => hint(app, make("circle", { cx: x(from), cy: y(to), r: from === 1 ? 6.5 : 4.5, fill: from === 1 ? MARK : INK, stroke: PANEL, "stroke-width": 1.5 }, svg), `Starts in place ${from}\nUsual finish: place ${to}\n${count(cars, "car")}`));
    });
    return () => { scope(`The car in first place wins ${percent(finish.pole_win)} of ${finish.races} races, so it is hard to beat.\n1 dot is the median finish. Dashed: no place won or lost.`); redraw(); };
  },
  table: () => ({ columns: ["starting place", "median finish", "cars"], rows: places }),
  method: () => ({ idea: "For every starting place, the middle one of all finishing places.",
    limits: [`Only cars that were classified at the end. Over all of them, the rank correlation of start and finish is ${finish.rho.toFixed(2)}.`, `All seasons, ${finish.first} to ${finish.last}, from the notebook on data exploration. The filters do not change it.`, "Few cars started in place 21 or 22."] }) });
}
