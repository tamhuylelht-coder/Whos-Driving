// The side panel: every filter in one place, the same in every view.
// A filter never leads nowhere: choices without data are grey and say why, and the number of races is always shown.

const VIEWS = { overview: "Overview", teammates: "Q1 Teammates", identify: "Q2 Identify", split: "Q2b Same season", predict: "Q3 Predict", radio: "Q4 Radio" };
const NO_FILTER = { driver: "", mate: "", track: "", seasons: [], race: "" };
const TESTED_YEAR = 2025;                                   // Q3 has no "All": it opens on the year tested in the notebook
const MISSING = { overview: "race", teammates: "tested pair of teammates", identify: "test lap", split: "test lap", predict: "prediction", radio: "radio call" };

// For each view: driver ("" for everyone) -> the races with data
function heldRaces({ q1, q2, split, q3, q4, voice }) {
  const held = Object.fromEntries(Object.keys(VIEWS).map(view => [view, new Map([["", new Set()]])]));
  const add = (view, session, ...ids) => ["", ...ids].forEach(id => [held.overview, held[view]].forEach(of => of.set(id, (of.get(id) ?? new Set()).add(session))));
  q1.pairs.forEach(p => p.races.forEach(r => add("teammates", r[0], p.a, p.b)));
  q2.named.cnn.forEach(r => add("identify", r[0], r[1]));
  split.named.cnn.forEach(r => add("split", r[0], r[1]));
  Object.entries(q3.races).forEach(([s, rows]) => add("predict", s, ...rows.map(r => r.driver_id)));
  q4.calls.forEach(c => c.each.forEach(e => add("radio", e[2], e[1])));
  voice.each.forEach(r => add("radio", r[0]));
  return held;
}

function filters(app) {
  const { races, drivers, outlines, q1 } = app.data, root = app.root, $ = s => root.querySelector(s), held = heldRaces(app.data);
  const byName = (a, b) => drivers[a].name.localeCompare(drivers[b].name), everyone = [...held.overview.keys()].filter(Boolean).sort(byName);
  const matesOf = id => [...new Set(q1.pairs.filter(p => [p.a, p.b].includes(id)).map(p => p.a === id ? p.b : p.a))].sort(byName);
  const places = [...new Set([...held.overview.get("")].filter(s => races[s].shape).map(s => races[s].track))].sort();
  const outlineOf = track => outlines[races[Object.keys(races).filter(s => races[s].track === track && races[s].shape).at(-1)].shape];

  const predicted = [...new Set([...held.predict.get("")].map(s => races[s].season))].sort(), everySeason = () => app.state.view === "predict" ? predicted : [];
  const seasonsOf = f => f.view === "predict" && !f.seasons.length ? [TESTED_YEAR] : f.seasons;

  // The races that a selection leaves in this view. A driver narrows them only where the view is about that driver.
  function matching(over = {}, about = false) {
    const f = { ...app.state, ...over }, years = seasonsOf(f);
    const own = about || f.view === "teammates", list = f.mate && own ? pairsOf(q1.pairs, f.driver).filter(p => p.b === f.mate).flatMap(p => p.races.map(r => r[0])) : [...held[f.view].get(own ? f.driver : "") ?? []];
    return list.filter(s => (!years.length || years.includes(races[s].season)) && (!f.track || races[s].track === f.track));
  }

  // ---------------------------------------------------------------- what each picker offers
  const active = over => { const f = { ...app.state, ...over }; return [seasonsOf(f).join(", "), f.track, f.driver && over.track !== undefined && drivers[f.driver].name].filter(Boolean).join(", "); };
  const pickers = {
    driver: { title: "Driver", all: "All drivers", now: () => app.state.driver, options: () => everyone, name: id => drivers[id].name, over: id => ({ driver: id, mate: "" }), draw: face },
    mate: { title: "Teammate", all: "All teammates", now: () => app.state.mate, options: () => matesOf(app.state.driver), name: id => drivers[id].name, over: id => ({ mate: id }), draw: face },
    track: { title: "Track", all: "All tracks", now: () => app.state.track, options: () => places, name: t => t.replace(/ \(.*/, ""), over: t => ({ track: t }), draw: (t, box) => drawOutline(box, t) },
  };
  function face(id, box) { if (!photo(app, id, box)) box.insertAdjacentHTML("beforeend", helmet("", "#5b626e")); }
  function drawOutline(box, track) {
    make("path", { d: `${trackPath(outlineOf(track), 100, 62, 6).d}Z`, class: "mini" }, make("svg", { viewBox: "0 0 100 62", "aria-hidden": "true" }, box));
  }

  // ---------------------------------------------------------------- the window with faces or tracks
  const pop = $(".pop");
  let opener = null;
  function close(back = true) {
    if (!opener) return;
    pop.hidden = true;
    opener.setAttribute("aria-expanded", "false");
    if (back) opener.focus();
    opener = null;
  }
  function open(kind, button) {
    const p = pickers[kind], now = p.now(), pick = id => { close(); app.set(p.over(id)); };
    if (opener === button) return close();
    close(false);
    opener = button;
    button.setAttribute("aria-expanded", "true");
    pop.className = `pop ${kind === "track" ? "tracks" : "faces"}`;
    pop.setAttribute("aria-label", p.title);
    pop.replaceChildren();
    const top = make("div", { class: "pop-top" }, pop);
    make("h2", {}, top, p.title);
    const all = make("button", { type: "button", class: "option-all", "aria-pressed": !now }, top, p.all);
    all.onclick = () => pick("");
    const letters = kind === "driver" ? alphabet() : null, grid = make("div", { class: "options" }, pop);
    let grey = 0, letter = "";
    for (const id of p.options()) {
      const n = matching(p.over(id), true).length, b = make("button", { type: "button", class: "option", "aria-pressed": id === now, "aria-disabled": n ? null : "true", title: kind === "track" ? id : null }, grid);
      const face = make("span", { class: "picture" }, b), first = p.name(id)[0].toUpperCase();
      p.draw(id, face);
      if (letters) { b.dataset.letter = first; if (first !== letter) make("i", { class: "letter", "aria-hidden": "true" }, face, first); letter = first; }
      make("b", {}, b, p.name(id));
      make("small", {}, b, n ? count(n, "race") : "No data");
      b.onclick = () => { if (n) pick(id); };
      if (!n) grey++;
    }
    if (grey) {
      const foot = make("p", { class: "pop-foot" }, pop, `Grey: no ${MISSING[app.state.view]}${active(kind === "track" ? { track: "" } : {}) ? ` for ${active(kind === "track" ? { track: "" } : {})}` : " in this view"}. `);
      const others = kind === "track" ? { seasons: everySeason() } : { seasons: everySeason(), track: "" };
      if (seasonsOf(app.state).length && seasonsOf(app.state).length !== everySeason().length || (kind !== "track" && app.state.track)) make("button", { type: "button", class: "plain" }, foot, kind === "track" ? "Use all seasons" : "Use all seasons and tracks").onclick = () => { app.set(others); opener = null; open(kind, button); };
    }
    pop.hidden = false;
    const side = $(".side").getBoundingClientRect(), at = button.getBoundingClientRect(), wide = innerWidth > 1023;
    pop.style.left = wide ? `${side.right + 10}px` : "";
    pop.style.top = wide ? `${clamp(at.top - 12, 12, Math.max(12, innerHeight - pop.offsetHeight - 12))}px` : "";
    (grid.querySelector("[aria-pressed=true]") ?? all).focus();
  }
  // The letters above the drivers. One letter keeps its drivers sharp and blurs the others, which can still be chosen
  function alphabet() {
    const row = make("div", { class: "letters", role: "group", "aria-label": "First letter" }, pop);
    for (const letter of [...new Set(everyone.map(id => drivers[id].name[0].toUpperCase()))]) make("button", { type: "button", "aria-pressed": "false" }, row, letter).onclick = () => focusLetter(letter);
    return row;
  }
  function focusLetter(letter) {
    const row = pop.querySelector(".letters"), same = row.dataset.letter === letter, now = same ? "" : letter;
    row.dataset.letter = now;
    for (const b of row.children) b.setAttribute("aria-pressed", b.textContent === now);
    for (const o of pop.querySelectorAll(".option")) o.classList.toggle("far", Boolean(now) && o.dataset.letter !== now);
    return now;
  }
  pop.addEventListener("keydown", e => {
    if (/^[a-z]$/i.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey && pop.querySelector(".letters")) {   // typing a letter does the same and goes to its first driver
      const letter = e.key.toUpperCase(), found = pop.querySelector(`.option[data-letter="${letter}"]`);
      if (found && pop.querySelector(".letters").dataset.letter !== letter) focusLetter(letter);
      found?.focus();
      return;
    }
    const list = [...pop.querySelectorAll(".option-all, .option")], at = list.indexOf(root.getRootNode().activeElement);
    if (e.key === "Escape") { e.stopPropagation(); close(); return; }
    if (at < 0 || !e.key.startsWith("Arrow")) return;
    e.preventDefault();
    const columns = getComputedStyle(pop.querySelector(".options")).gridTemplateColumns.split(" ").length, step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: at ? columns : 1, ArrowUp: -columns }[e.key];
    list[clamp(at + step, 0, list.length - 1)].focus();
  });
  root.addEventListener("pointerdown", e => { if (opener && !pop.contains(e.target) && !opener.contains(e.target)) close(false); });
  hint(app, $("#mate"), () => $("#mate").getAttribute("aria-disabled") !== "true" ? "" : app.state.view === "teammates" ? "Choose a driver first" : "Only Q1 compares teammates");
  for (const kind of Object.keys(pickers)) $(`#${kind}`).onclick = e => { if (e.currentTarget.getAttribute("aria-disabled") !== "true") open(kind, e.currentTarget); };

  // ---------------------------------------------------------------- seasons, race, clear
  const chips = $(".seasons");
  for (const season of ["", ...new Set(Object.values(races).map(r => r.season))].sort()) {
    const b = make("button", { type: "button", "data-season": season }, chips, season || "All");
    b.onclick = () => {
      if (b.getAttribute("aria-disabled") === "true") return;
      const now = seasonsOf(app.state), next = !season ? [] : now.includes(season) ? now.filter(y => y !== season) : [...now, season].sort();
      app.set({ seasons: app.state.view === "predict" && String(next) === String(TESTED_YEAR) ? [] : next });
    };
    hint(app, b, () => b.getAttribute("aria-disabled") !== "true" ? "" : season ? `No ${MISSING[app.state.view]} in ${season}` : `${TESTED_YEAR} is the tested year. Add others to compare.`);
  }
  $(".race").onclick = () => { app.set({ race: "" }); $("#track").focus(); };
  $("#clear").onclick = () => { app.set({ ...NO_FILTER }); $("#driver").focus(); };
  const toggle = $(".open-filters"), side = $(".side");
  toggle.onclick = () => toggle.setAttribute("aria-expanded", side.classList.toggle("open"));

  // ---------------------------------------------------------------- the panel shows the selection
  const helmet = (id, colour) => app.data.helmet.replaceAll("#ffd23f", colour).replaceAll("#b98f12", mix(colour, "#000000", .38)).replace(">00<", `>${id ? app.number(id) : ""}<`);
  function slot(kind, text, fill) {                        // a picture with a name, and a small cross when it filters
    const b = $(`#${kind}`), box = b.parentElement, on = Boolean(pickers[kind].now()) && (kind !== "mate" || app.state.view === "teammates");
    b.replaceChildren();
    fill(make("span", { class: "picture" }, b));
    const label = make("span", { class: "label" }, b);
    make("small", {}, label, pickers[kind].title);
    make("b", {}, label, text);
    b.classList.toggle("on", on);
    box.querySelector(".off")?.remove();
    if (on) make("button", { type: "button", class: "off", "aria-label": `Remove ${pickers[kind].title.toLowerCase()} filter` }, box, "✕").onclick = () => { app.set(pickers[kind].over("")); b.focus(); };
  }
  let car;
  function paint() {
    const s = app.state, colour = s.driver ? app.colour() : "#5b626e", mates = s.driver ? [...new Set(app.pairs().filter(p => p.races.some(r => app.keep(r[0]))).map(p => p.b))] : [];
    root.style.setProperty("--team", colour);
    slot("driver", s.driver ? drivers[s.driver].name : "All", box => { if (s.driver) { photo(app, s.driver, box); box.insertAdjacentHTML("beforeend", helmet(s.driver, colour)); } else box.insertAdjacentHTML("beforeend", helmet("", "#5b626e")); });
    slot("mate", s.mate ? drivers[s.mate].name : "All", box => {
      if (s.mate) { photo(app, s.mate, box); box.insertAdjacentHTML("beforeend", helmet(s.mate, INK)); }
      else if (mates.length) { box.classList.add("many"); box.style.setProperty("--columns", mates.length > 1 ? 2 : 1); mates.slice(0, 4).forEach(id => photo(app, id, box)); }
      else box.insertAdjacentHTML("beforeend", helmet("", "#3b414b"));
    });
    $("#mate").setAttribute("aria-disabled", !s.driver || s.view !== "teammates");
    slot("track", s.track || "All tracks", box => (s.track ? [s.track] : places.filter(t => /Monza|Spa |Suzuka/.test(t))).forEach(t => drawOutline(box, t)));
    for (const b of chips.children) {
      const season = Number(b.dataset.season), now = seasonsOf(s), on = season ? now.includes(season) : !now.length;
      b.setAttribute("aria-pressed", on);
      b.setAttribute("aria-disabled", season ? !on && !matching({ seasons: [season] }).length : s.view === "predict");
    }
    const race = $(".race");
    race.hidden = !s.race;
    if (s.race) { race.textContent = `${app.raceName(s.race)}  ✕`; race.setAttribute("aria-label", `Stop marking ${app.raceName(s.race)}`); }
    const n = matching().length, filtered = [s.driver, s.view === "teammates" && s.mate, s.track, s.race].filter(Boolean).length + (s.seasons.length ? 1 : 0);
    $(".found b").textContent = n; $(".found span").textContent = n === 1 ? "race matches" : "races match";
    $("#clear").hidden = !filtered;
    $(".found small").textContent = app.tested() ? s.view === "split" ? "Phuong’s experiment, as tested in notebook 03b" : "Results as tested in our notebooks" : "Your own selection: good for exploring, not a new test";
    toggle.textContent = `Filters${filtered ? ` (${filtered})` : ""}`;
    const garage = $(".garage"), team = s.driver ? app.team() : "";
    if (!garage.children.length) { garage.innerHTML = app.data.car; make("p", {}, garage); }
    garage.querySelector("p").textContent = team ?? "";
    if (car !== team && !calm.matches && car !== undefined) garage.firstElementChild.animate([{ transform: "translateX(-14%)", opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 420, easing: "cubic-bezier(.16, .8, .3, 1)" });
    car = team;
  }

  // Nothing left: say so once, with a button for every single filter that would bring data back
  function nothing(box) {
    const s = app.state, ways = [["seasons", { seasons: everySeason() }, "Use all seasons"], ["track", { track: "" }, "Use all tracks"], ["mate", { mate: "" }, "Use all teammates"], ["driver", { driver: "", mate: "" }, "Use all drivers"]]
      .filter(([key, over]) => (key === "seasons" ? seasonsOf(s).length : s[key]) && matching(over).length);
    make("p", {}, box, `No ${MISSING[s.view]} for ${[s.driver && drivers[s.driver].name, s.mate && drivers[s.mate].name, s.track, seasonsOf(s).join(", ")].filter(Boolean).join(", ")}.`);
    if (s.view === "identify") make("small", {}, box, "The model learned from 2021 to 2024 and was tested on 2025 only.");
    if (s.view === "split") make("small", {}, box, "This test uses the last 8 rounds of 2023, 2024 and 2025 only.");
    if (s.view === "predict") make("small", {}, box, "Predictions exist for 2022 to 2025. Each year needs an earlier one to learn from.");
    const row = make("div", {}, box);
    for (const [, over, text] of ways) make("button", { type: "button", class: "go" }, row, `${text} (${count(matching(over).length, "race")})`).onclick = () => { app.set(over); $(".main").focus(); };
    if (!ways.length) make("button", { type: "button", class: "go" }, row, "Clear filters").onclick = () => { app.set({ ...NO_FILTER }); $(".main").focus(); };
  }

  return { paint, matching, nothing, open, everyone };
}
