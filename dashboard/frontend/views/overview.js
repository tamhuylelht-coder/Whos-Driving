// Overview: the 4 questions, each with its number for the current selection and one small picture. A click opens the view.

function overview(app, view) {
  const { q2, q3, drivers, races } = app.data, top = heading(app, view, "What does Formula 1 data say about the person behind the wheel?"), grid = make("div", { class: "cards" }, view);

  function card(id, number, question, draw) {
    const box = make("article", { class: "card" }, grid), open = make("button", { type: "button", class: "go-to" }, make("h3", {}, box));
    make("i", {}, open, number);
    open.append(question);
    open.onclick = () => app.set({ view: id });
    const big = make("p", { class: "big" }, box), text = make("p", { class: "text" }, box), plot = make("div", { class: "plot" }, box);
    let paint = () => {};
    const redraw = chart(plot, (svg, w, h) => paint(svg, w, h));
    return () => {
      const found = draw();
      big.replaceChildren();
      box.classList.toggle("empty", typeof found === "string");
      if (typeof found === "string") { write(app, text, found); paint = () => {}; redraw(); return; }
      make("strong", {}, big, found.big);
      big.append(` ${found.unit}`);
      write(app, text, found.text);
      paint = found.paint;
      redraw();
    };
  }
  const none = id => `No ${MISSING[id]} in this selection`, mine = id => app.state.driver && id === app.state.driver;

  const updates = [
    card("teammates", "Q1", "Do teammates drive differently in the same car?", () => {
      const rows = measurePairs(app), all = rows.flatMap(r => r.gaps.map(g => ({ ...g, own: mine(r.p.a) || mine(r.p.b) }))).filter(g => g.low != null).sort((a, b) => b.clear - a.clear || b.own - a.own);
      if (!all.length) return rows.length ? `No pair has ${MIN_RACES} races in this selection, too few to test` : none("teammates");
      const clear = all.filter(g => g.clear).length, own = all.filter(g => g.own), name = drivers[app.state.driver]?.name;
      return { big: `${clear} of ${all.length}`, unit: "comparisons show a clear gap", text: `${own.length ? `${name}: ${own.filter(g => g.clear).length} of ${own.length}.` : "1 dot is 1 pair of teammates and 1 driving habit."}\nLuck alone would make about ${Math.round(.05 * all.length)} of ${all.length} look clear.`,
        paint(svg, w, h) {
          const columns = Math.min(all.length, Math.max(12, Math.ceil(Math.sqrt(all.length * w / h * 1.05)))), step = Math.min(w / columns, h / Math.ceil(all.length / columns), 25);
          all.forEach((g, i) => make("circle", { cx: (i % columns + .5) * step, cy: (Math.floor(i / columns) + .5) * step, r: step * .33, fill: g.clear ? (g.own ? app.colour() : MARK) : "none", stroke: g.clear ? "none" : g.own ? app.colour() : FAINT, "stroke-width": 1.5, opacity: app.state.driver && !g.own ? .3 : 1 }, svg));
        } };
    }),
    card("identify", "Q2", "Can a model name the driver from one lap?", () => {
      const kept = q2.named.cnn.filter(r => app.keep(r[0])), all = namedShare(kept), own = namedShare(kept.filter(r => mine(r[1]))), name = drivers[app.state.driver]?.name;
      if (!all.n) return none("identify");
      const chance = chanceOf(app, kept);
      const each = [...new Set(kept.map(r => r[1]))].map(id => { const laps = kept.filter(r => r[1] === id); return { id, share: namedShare(laps).share, fresh: namedLaps(laps.filter(r => r[4])) > namedLaps(laps) / 2 }; }).sort((a, b) => a.fresh - b.fresh || b.share - a.share);
      const [before, fresh] = [0, 1].map(k => namedShare(kept.filter(r => r[4] === k)));
      return { big: percent(all.share), unit: "of laps get the right name", text: `${own.n ? `${name}: ${percent(own.share)}.` : before.n && fresh.n ? `Yellow: ${percent(before.share)} in a team they knew. Grey: ${percent(fresh.share)} in a new one.` : "1 bar is 1 driver."}\nDashed line: guessing, ${percent(chance)}.`,
        paint(svg, w, h) {                                 // one column per driver
          const step = Math.min(44, w / each.length), y = scale(Math.max(.1, ...each.map(e => e.share)), 0, 4, h - 20);
          each.forEach((e, i) => {
            make("rect", { x: (i + .2) * step, y: Math.min(y(0) - 1.5, y(e.share)), width: step * .6, height: Math.max(1.5, y(0) - y(e.share)), rx: 2, fill: mine(e.id) ? app.colour() : e.fresh ? GREY : MARK, opacity: own.n && !mine(e.id) ? .3 : 1 }, svg);
            if (step > 23 || mine(e.id)) make("text", { x: (i + .5) * step, y: h - 3, "text-anchor": "middle", class: `code${mine(e.id) ? " strong" : " quiet"}` }, svg, drivers[e.id].code);
          });
          make("line", { x1: 0, x2: step * each.length, y1: y(chance), y2: y(chance), stroke: INK, "stroke-width": 1.2, "stroke-dasharray": "4 4" }, svg);
        } };
    }),
    card("predict", "Q3", "Does driving style help predict the winner?", () => {
      const kept = seasonOf(app), n = kept.length, won = name => kept.reduce((sum, s) => sum + q3.picks[name][s], 0);
      if (!n) return app.state.track && !app.state.seasons.length ? `No race here in ${TESTED_YEAR}, the tested year` : none("predict");
      return { big: `${won("With style")} of ${n}`, unit: `${n === 1 ? "winner" : "winners"} named with style`, text: `${won("Without style")} without style. Season: ${[...new Set(kept.map(s => races[s].season))].join(", ")}.\nAlways picking the first car on the grid: ${won("Pole")}.`,
        paint(svg, w, h) {
          const left = Math.min(118, w * .3), step = (w - left) / n, r = Math.min(7, step * .38), row = Math.min(40, h / 3);
          Object.entries(PICKS).forEach(([key, name], i) => {
            make("text", { x: 0, y: (i + .5) * row + 4 }, svg, name[1]);
            kept.forEach((s, k) => make("circle", { cx: left + (k + .5) * step, cy: (i + .5) * row, r, fill: q3.picks[key][s] ? MARK : "none", stroke: q3.picks[key][s] ? MARK : FAINT, "stroke-width": 1.4 }, svg));
          });
        } };
    }),
    card("radio", "Q4", "Do radio calls change how they drive?", () => {
      const rows = measureCalls(app), push = rows[0].all, [verdict] = voiceWords(app), known = rows.filter(r => r.all.mean != null);
      if (!known.length) return none("radio");
      const tested = push.low != null, partly = app.tested() ? "Part of the gain may be recovery from slow laps." : "";
      return { big: tested ? `${signed(push.mean, 2)} s` : push.n || "No", unit: tested ? "a lap after “push”" : `“push” ${push.n === 1 ? "call" : "calls"}${push.n ? ", too few to test" : ""}`, text: `${partly}\nStressed voice: ${verdict[0].toLowerCase()}${verdict.slice(1)}`,
        paint(svg, w, h) {
          const left = Math.min(118, w * .3), reach = Math.max(.3, ...known.map(r => Math.min(.9, Math.max(Math.abs(r.all.low ?? r.all.mean), Math.abs(r.all.high ?? r.all.mean))))) * 1.1, x = v => scale(-reach, reach, left, w - 6)(clamp(v, -reach, reach)), row = Math.min(27, (h - 18) / rows.length);
          make("line", { x1: x(0), x2: x(0), y1: 0, y2: row * rows.length, class: "zero" }, svg);
          make("text", { x: left, y: row * rows.length + 15 }, svg, "Faster"); make("text", { x: w - 6, y: row * rows.length + 15, "text-anchor": "end" }, svg, "Slower");
          rows.forEach((r, i) => {
            const y = (i + .5) * row, clear = r.all.low > 0 || r.all.high < 0;
            make("text", { x: 0, y: y + 4 }, svg, r.call.name);
            if (r.all.mean != null) estimate(svg, { x: x(r.all.mean), y, low: r.all.low == null ? null : x(r.all.low), high: r.all.low == null ? null : x(r.all.high), colour: clear ? MARK : GREY, filled: clear, r: 4.5 });
          });
        } };
    }),
  ];
  return { update() {
    top.answer("4 questions, and what we found.", app.state.driver ? `${drivers[app.state.driver].full} is marked in the team colour.` : "Choose a driver, a track or a season, and every number follows. Open a question for its charts.");
    updates.forEach(u => u());
  } };
}

// Bars with a name in front and the share behind
function barRows(svg, w, h, bars, write = v => percent(v), left = Math.min(150, Math.max(138, w * .36))) {
  const row = Math.min(34, h / bars.length), names = bars.map(([name], i) => make("text", { x: 0, y: (i + .5) * row + 4.5 }, svg, name));
  left = Math.max(left, ...names.map(name => name.getComputedTextLength() + 10));       // a long name moves all bars to the right
  const top = Math.max(...bars.map(b => b[1])), x = scale(0, top, 0, w - left - 56);
  bars.forEach(([, share, colour], i) => {
    const y = (i + .5) * row;
    make("rect", { x: left, y: y - 5, width: Math.max(2, x(share)), height: 10, rx: 2, fill: colour }, svg);
    make("text", { x: left + x(share) + 9, y: y + 4.5, class: "strong" }, svg, write(share));
  });
}
