// One selection for the whole dashboard. Streamlit calls the function below with the data prepared in backend/results.py.

const running = new WeakMap(), BUILD = { overview, teammates, identify, split: sameSeason, predict, radio };

export default function ({ data, parentElement }) {
  if (running.has(parentElement)) return;                  // Streamlit may call again: the page is already there
  running.set(parentElement, true);
  const root = parentElement.querySelector("#app"), { races, drivers, teams, q1 } = data;
  const app = {
    root, data, files: new URL("app/static/", document.baseURI).href, links: new Map(),
    state: { view: "overview", ...NO_FILTER, habit: 0, turn: "", call: 0, knows: 2, model: "cnn" },
    tested() {                                             // the numbers are those of the notebooks: no filter, or only the year that was tested
      const { view, seasons, track } = app.state;
      return !track && (!seasons.length || (view === "identify" && seasons.includes(TESTED_YEAR)) || (view === "predict" && String(seasons) === String(TESTED_YEAR)));
    },
    keep: s => (!app.state.seasons.length || app.state.seasons.includes(races[s].season)) && (!app.state.track || races[s].track === app.state.track),
    pairs: () => app.state.driver ? pairsOf(q1.pairs, app.state.driver).filter(p => !app.state.mate || p.b === app.state.mate) : [],
    raceName: s => `${races[s].season} ${races[s].event.replace("Grand Prix", "GP")}`,
    lastPair: () => app.pairs().findLast(p => p.races.some(r => app.keep(r[0]))) ?? app.pairs().at(-1),
    team: () => app.lastPair()?.team,
    colour: team => teams[team ?? app.team()]?.colour ?? INK,
    number: id => { const all = drivers[id].number, last = app.lastPair()?.races.filter(r => app.keep(r[0])).at(-1); return (last && all[races[last[0]].season]) ?? Object.values(all).at(-1); },
    set(patch) {
      const s = Object.assign(app.state, patch);
      if ("driver" in patch && !("mate" in patch) && !pairsOf(q1.pairs, s.driver).some(p => p.b === s.mate)) s.mate = "";
      if ("track" in patch) s.turn = "";
      if (s.race && !app.keep(s.race)) s.race = "";
      update("view" in patch);
    },
  };

  const tabs = root.querySelector(".tabs"), holder = root.querySelector(".views"), main = root.querySelector(".main"), views = {};
  for (const [id, name] of Object.entries(VIEWS)) {
    const [first, ...rest] = name.split(" "), tab = make("button", { type: "button", "data-view": id, "aria-label": name }, tabs, first);
    if (rest.length) make("span", {}, tab, ` ${rest.join(" ")}`);   // on a phone only the open tab shows its full name
    tab.onclick = () => app.set({ view: id });
  }
  tabs.addEventListener("keydown", e => { const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key], all = [...tabs.children], at = all.indexOf(e.target); if (step && at >= 0) { e.preventDefault(); all[(at + step + all.length) % all.length].focus(); } });
  app.filters = filters(app);
  app.measure = measureWindow(app);
  creditsWindow(app);
  wordsWindow(app);
  root.addEventListener("pointerdown", () => say(app, 0, 0, ""), true);
  const empty = make("div", { class: "nothing", hidden: "" }, holder);

  function update(changed) {
    const { view } = app.state;
    say(app, 0, 0, "");
    app.links.clear();
    app.filters.paint();
    for (const b of tabs.children) b.setAttribute("aria-current", b.dataset.view === view ? "page" : "false");
    if (!views[view]) { const box = make("section", { class: "view", "aria-label": VIEWS[view] }, holder); views[view] = { box, ...BUILD[view](app, box) }; }
    const none = view !== "overview" && !app.filters.matching().length;
    for (const [id, v] of Object.entries(views)) v.box.hidden = id !== view || none;
    empty.hidden = !none;
    empty.replaceChildren();
    if (none) app.filters.nothing(empty); else views[view].update();
    if (changed) {
      main.scrollTop = root.scrollTop = 0;                 // on a phone the whole page scrolls
      tabs.querySelector("[aria-current=page]").scrollIntoView({ block: "nearest", inline: "nearest" });
      if (!calm.matches) (none ? empty : views[view].box).animate([{ opacity: 0, transform: "translateY(6px)" }, { opacity: 1, transform: "none" }], { duration: 200, easing: "ease-out" });
    }
  }
  update(true);
}
