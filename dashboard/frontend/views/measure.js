// "How is this measured?": 2 real laps through one corner, and the 4 numbers the study takes from them.

function measureWindow(app) {
  const dialog = app.root.querySelector(".measure"), box = dialog.querySelector("div"), e = app.data.example, [a, b] = e.drivers, names = [a, b].map(d => app.data.drivers[d.id].name), team = app.data.teams["McLaren"].colour;
  box.style.setProperty("--team", team);
  make("h2", {}, box, "From one turn to 4 numbers");
  write(app, make("p", { class: "idea" }, box), `Example: ${names[0]} and ${names[1]}, [[teammates]] in the same car, in [[turn]] ${e.corner} of the ${app.raceName(e.session_id)}. One real lap each.`);
  const part = (parent, n, text) => { const head = make("h4", {}, parent); make("i", {}, head, n); head.append(text); };
  const both = make("div", { class: "corner-view" }, box), [roadBox, signalBox] = ["Both take the same turn", "The car records what they do"].map((text, i) => { const side = make("div", {}, both); part(side, i + 1, text); return make("div", { class: "plot" }, side); });
  part(box, 3, "4 numbers describe each driver, and we compare them");
  const four = make("div", { class: "four" }, box);
  const near = m => `${Math.abs(m).toFixed(1)} m ${m < 0 ? "before" : "after"}`, slow = d => d.m[d.speed.indexOf(Math.min(...d.speed))];
  // title, a driver's number, where it is on the lap, and the gap between both in words
  const gap = (v, digits, unit, low, high) => Math.abs(v) < .5 * 10 ** -digits ? "the same" : `${Math.abs(v).toFixed(digits)} ${unit} ${v < 0 ? low : high}`;
  const facts = [["Braking starts", d => near(d.brake_start_m), d => d.brake_start_m, gap(a.brake_start_m - b.brake_start_m, 1, "m", "earlier", "later")], ["Slowest speed", d => `${d.min_speed_kph.toFixed(0)} km/h`, slow, gap(a.min_speed_kph - b.min_speed_kph, 0, "km/h", "slower", "faster")],
    ["Gear at that point", d => d.apex_gear.toFixed(0), slow, gap(a.apex_gear - b.apex_gear, 0, "gears", "lower", "higher")], ["Full throttle again", d => near(d.throttle_on_m), d => d.throttle_on_m, gap(a.throttle_on_m - b.throttle_on_m, 1, "m", "earlier", "later")]];
  const boxes = facts.map(([title, text, , difference]) => {
    const one = make("div", {}, four);
    make("h3", {}, one, title);
    [a, b].forEach((d, i) => { const p = make("p", {}, one), who = make("span", {}, p); make("i", { class: i ? "dashed" : "solid" }, who); who.append(names[i]); make("b", {}, p, text(d)); });
    make("p", { class: "difference" }, one, `${names[0]}: ${difference}`);
    return one;
  });
  const foot = make("div", { class: "measure-foot" }, box), again = make("button", { type: "button", class: "quiet-button" }, foot, "▶ Drive it again");
  write(app, make("p", {}, foot), "We repeat this for every [[clean lap]], every turn and every race.\nThe average gap of a race is one dot in the charts of Q1.");

  let cars = [], heads = [], stop = () => {}, moving = 0;
  const seconds = Math.max(a.t.at(-1), b.t.at(-1)), lit = facts.map(([, , where]) => Math.max(...[a, b].map(d => between(d.m, d.t, where(d)))));

  chart(roadBox, (svg, w, h) => {
    const xs = [...a.x, ...b.x], ys = [...a.y, ...b.y].map(v => -v), pad = 46, turn = (Math.max(...ys) - Math.min(...ys) > Math.max(...xs) - Math.min(...xs)) === w > h;
    const X = turn ? ys : xs, Y = turn ? xs.map(v => -v) : ys, n = a.x.length, lx = Math.min(...X), ly = Math.min(...Y), W = Math.max(...X) - lx, H = Math.max(...Y) - ly, k = Math.min((w - 2 * pad) / W, (h - 2 * pad) / H);
    const px = X.map(v => (v - lx) * k + (w - W * k) / 2), py = Y.map(v => (v - ly) * k + (h - H * k) / 2), paths = [[px.slice(0, n), py.slice(0, n)], [px.slice(n), py.slice(n)]], mid = curve(...paths[0]);
    make("path", { d: mid, fill: "none", stroke: "#23272e", "stroke-width": 54, "stroke-linecap": "round", "stroke-linejoin": "round" }, svg);
    paths.forEach(([x, y], i) => make("path", { d: curve(x, y), fill: "none", stroke: i ? INK : team, "stroke-width": 3, "stroke-dasharray": i ? "7 7" : null, "stroke-linejoin": "round", opacity: .9 }, svg));
    const inside = [meanOf(px), meanOf(py)];
    [a, b].forEach((d, i) => facts.forEach(([title, , where], f) => {
      if (f === 2) return;
      const [x, y] = paths[i], at = [between(d.m, x, where(d)), between(d.m, y, where(d))];
      make("circle", { cx: at[0], cy: at[1], r: 6, fill: i ? PANEL : team, stroke: i ? INK : PANEL, "stroke-width": 2.5 }, svg);
      if (i) return;                                       // the name goes beside the road, on its outer side
      const next = [between(d.m, x, where(d) + 8), between(d.m, y, where(d) + 8)], long = Math.hypot(next[0] - at[0], next[1] - at[1]) || 1;
      let nx = (next[1] - at[1]) / long, ny = (at[0] - next[0]) / long;
      if (nx * (at[0] - inside[0]) + ny * (at[1] - inside[1]) < 0) { nx = -nx; ny = -ny; }
      const label = make("text", { x: at[0] + nx * 38, y: at[1] + ny * 42 + 4, "text-anchor": Math.abs(nx) < .5 ? "middle" : nx > 0 ? "start" : "end", class: "strong" }, svg, title), size = label.getBBox();
      label.setAttribute("transform", `translate(${clamp(0, -size.x, w - size.x - size.width)} 0)`);
    }));
    cars = [a, b].map((d, i) => {
      const g = make("g", { style: `color:${i ? INK : team}` }, svg);
      g.innerHTML = CAR_FROM_ABOVE;
      Object.entries({ width: 17, height: 37, x: -8.5, y: -18.5 }).forEach(([key, v]) => g.firstChild.setAttribute(key, v));
      return { g, d, x: paths[i][0], y: paths[i][1] };
    });
    drive(moving);
  });

  chart(signalBox, (svg, w, h) => {
    const left = 74, all = [...a.speed, ...b.speed], x = scale(Math.min(a.m[0], b.m[0]), Math.max(a.m.at(-1), b.m.at(-1)), left, w - 6), part = [.62, .2, .1], gap = 14, tall = h - 26 - 2 * gap;
    let top = 4;
    heads = [];
    ["Speed", "Throttle", "Brake"].forEach((name, row) => {
      const high = tall * part[row] / .92, y = row ? scale(0, row === 1 ? 100 : 1, top + high, top) : scale(Math.min(...all) - 15, Math.max(...all) + 8, top + high, top);
      make("text", { x: 0, y: top + 14, class: "strong" }, svg, name);
      if (!row) make("text", { x: 0, y: top + 31 }, svg, "km/h");
      make("line", { x1: left, x2: w - 6, y1: top + high, y2: top + high, class: "axis" }, svg);
      if (!row) for (const v of [100, 150, 200, 250, 300]) { make("line", { x1: left, x2: w - 6, y1: y(v), y2: y(v), class: "axis", opacity: .55 }, svg); make("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, svg, v); }
      [a, b].forEach((d, i) => {
        const values = [d.speed, d.throttle, d.brake][row];
        make("path", { d: line(d.m.map(x), values.map(y)), fill: "none", stroke: i ? INK : team, "stroke-width": row ? 2 : 3, "stroke-dasharray": i ? "7 6" : null, "stroke-linejoin": "round" }, svg);
        heads.push({ dot: make("circle", { r: row ? 4 : 6, fill: i ? INK : team, stroke: PANEL, "stroke-width": 2 }, svg), d, values, x, y });
      });
      top += high + gap;
    });
    make("line", { x1: x(0), x2: x(0), y1: 0, y2: h - 24, class: "zero" }, svg);
    for (const m of [-200, -100, 0, 100]) make("text", { x: x(m), y: h - 5, "text-anchor": "middle" }, svg, m ? `${signed(m, 0)} m` : `Turn ${e.corner}`);
    drive(moving);
  });

  function drive(t) {                                      // t = seconds since the cars entered the picture
    moving = t;
    for (const { g, d, x, y } of cars) {
      const t2 = Math.min(t + .15, seconds), t1 = t2 - .3, heading = Math.atan2(between(d.t, y, t2) - between(d.t, y, t1), between(d.t, x, t2) - between(d.t, x, t1)) * 180 / Math.PI + 90;
      g.setAttribute("transform", `translate(${between(d.t, x, t).toFixed(1)} ${between(d.t, y, t).toFixed(1)}) rotate(${heading.toFixed(1)})`);
    }
    for (const { dot, d, values, x, y } of heads) { dot.setAttribute("cx", x(between(d.t, d.m, t))); dot.setAttribute("cy", y(between(d.t, values, t))); }
    boxes.forEach((one, i) => one.classList.toggle("lit", t >= lit[i]));
  }
  const start = () => { stop(); stop = play(seconds * 1000, p => drive(p * seconds)); };   // once, in real time
  again.onclick = start;
  dialog.addEventListener("close", () => stop());
  dialog.addEventListener("click", ev => { if (ev.target === dialog) dialog.close(); });
  return () => { dialog.showModal(); start(); };
}
