// Q4: what happens after a radio call, and whether a stressed voice comes before mistakes.

function measureCalls(app) {
  const measure = list => { const span = raceInterval(perRace(list.map(c => [c[2], c[0]]))); return { n: list.length, mean: list.length ? meanOf(list.map(c => c[0])) : null, low: span?.[0], high: span?.[1] }; };
  return app.data.q4.calls.map(call => {
    const list = call.each.filter(c => app.keep(c[2])), all = measure(list);
    if (app.tested()) [all.mean, all.low, all.high] = call.tested;
    return { call, list, all, mine: measure(list.filter(c => c[1] === app.state.driver)) };
  });
}

// What the team asks for, in plain words
const ASKS = { push: "Go faster now", attack: "Catch or pass a car", save_tyres: "Look after the tyres", save_car: "Save fuel, brakes, engine", keep_pushing: "Go on as before" };

const VOICES = { calm: "Calm", normal: "Normal", stressed: "Stressed" };
function measureVoice(app) {
  const kept = app.data.voice.each.filter(r => app.keep(r[0]));
  return Object.keys(VOICES).map(third => {
    const mine = kept.filter(r => r[1] === third), n = mine.reduce((s, r) => s + r[2], 0), mistakes = mine.reduce((s, r) => s + r[3], 0), [low, high] = mistakes >= 5 ? shareInterval(mistakes, n) : [];
    return { third, n, mistakes, share: n ? mistakes / n : null, low, high };
  });
}

// Stressed against calm messages, with the interval of the difference: 2 intervals that overlap do not test it.
function voiceGap(app, keep) {
  const by = new Map();
  for (const [s, third, n, mistakes] of app.data.voice.each) if (third !== "normal" && keep(s)) { const g = by.get(s) ?? [0, 0, 0, 0], at = third === "calm" ? 0 : 2; g[at] += mistakes; g[at + 1] += n; by.set(s, g); }
  return shareGap([...by.values()]);
}

// Gives [the result, the numbers]
function voiceWords(app) {
  const gap = keep => voiceGap(app, keep);
  const [calm, , tense] = measureVoice(app), here = gap(app.keep), clear = g => g && (g[1] > 0 || g[2] < 0);
  if (calm.share == null || tense.share == null) return ["No rated messages in this selection.", ""];
  return [!here ? "Too few mistakes or races to compare." : !clear(here) ? "No clear difference." : clear(gap(() => true)) ? "The difference is clear." : "Clear in this selection, but not over all races.",
    `Mistakes follow ${percent(calm.share, 1)} of calm and ${percent(tense.share, 1)} of stressed messages.`];
}

function radio(app, view) {
  const { q4, drivers, voice } = app.data, top = heading(app, view, "Do radio calls change how they drive?"), box = make("div", { class: "grid" }, view), REACH = .9;
  const survivors = q4.survive.map(([call]) => `“${q4.calls.find(c => c.id === call).name.toLowerCase()}”`);
  let rows = [];

  const calls = panel(app, box, { id: "calls", title: "Lap time after each call", tall: 512, wide: 7, draw(body, scope) {
    const key = legend(body), list = make("div", { class: "calls", role: "radiogroup", "aria-label": "Radio call" }, body), foot = make("div", { class: "calls-axis" }, body), across = w => v => scale(-REACH, REACH, 8, w - 8)(clamp(v, -REACH, REACH));
    chart(foot, (svg, w) => {
      for (const v of [-.6, -.3, 0, .3, .6]) make("text", { x: across(w)(v), y: 14, "text-anchor": "middle", class: v ? null : "ink" }, svg, v ? signed(v, 1) : "0");
      make("text", { x: 8, y: 33 }, svg, "← Faster"); make("text", { x: across(w)(0), y: 33, "text-anchor": "middle" }, svg, w < 260 ? "s a lap" : "seconds a lap"); make("text", { x: w - 8, y: 33, "text-anchor": "end" }, svg, "Slower →");
    });
    const lines = q4.calls.map((call, i) => {
      const row = make("button", { type: "button", class: "call", role: "radio" }, list), name = make("span", {}, row, call.name);
      make("small", { class: "asks" }, name, ASKS[call.id]);
      const small = make("small", {}, name);
      row.onclick = () => app.set({ call: i });
      const redraw = chart(make("div", { class: "strip" }, row), (svg, w, h) => {
        const r = rows[i], colour = app.colour(), x = across(w), mid = h / 2, two = app.state.driver && r.mine.n ? 9 : 0;
        for (const v of [-.6, -.3, .3, .6]) make("line", { x1: x(v), x2: x(v), y1: 0, y2: h, class: "axis" }, svg);
        make("line", { x1: x(0), x2: x(0), y1: 0, y2: h, class: "zero" }, svg);
        r.list.forEach((c, k) => {
          const own = c[1] === app.state.driver, on = c[2] === app.state.race, dot = make("circle", { cx: x(c[0]), cy: mid + scatter(k) * h * .74, r: on ? 5.5 : own ? 4.5 : 3, fill: on ? MARK : own ? colour : GREY, "fill-opacity": on || own ? .95 : app.state.driver ? .2 : .38 }, svg);
          hint(app, dot, `${signed(c[0], 2)} s a lap\n${drivers[c[1]].name}, ${app.raceName(c[2])}, lap ${c[3]}`);
        });
        const plate = (y, s) => { if (s.low != null) make("line", { x1: x(s.low), x2: x(s.high), y1: y, y2: y, stroke: PANEL, "stroke-width": 9, "pointer-events": "none" }, svg); };
        const place = (s, y, c) => { if (s.mean == null) return; plate(y, s); estimate(svg, { x: x(s.mean), y, low: s.low == null ? null : x(s.low), high: s.low == null ? null : x(s.high), colour: c, filled: s.low > 0 || s.high < 0, r: 6 }).setAttribute("pointer-events", "none"); };
        place(r.all, mid - two, INK);
        if (two) place(r.mine, mid + two, colour);
      });
      return { row, small, redraw };
    });
    arrows(list, ".call");
    return () => {
      const { driver } = app.state;
      lines.forEach(({ row, small, redraw }, i) => {
        const r = rows[i], on = i === app.state.call;
        row.setAttribute("aria-checked", on); row.tabIndex = on ? 0 : -1;
        small.textContent = driver ? `${count(r.all.n, "call")}, ${r.mine.n} to ${drivers[driver].code}` : count(r.all.n, "call");
        redraw();
      });
      const far = rows.flatMap(r => r.list).filter(c => Math.abs(c[0]) > REACH).length;
      scope(`How the lap time changes after a [[radio call]], compared with the teammate.\nClick a call to see it lap by lap.${far ? ` ${count(far, "call")} beyond ${REACH} s ${far === 1 ? "sits" : "sit"} at the edge.` : ""}${app.tested() ? `\nOf all ${q4.tests} tests in our notebook, only the lap time after ${survivors.join(" and ")} stays clear after a strict correction for luck.` : ""}`);
      key([["dot-only", GREY, "1 call"], ["full", INK, "Average, clear change"], ["open", INK, "Average, no clear change"], ["across", INK, "95% interval"], ...(driver ? [["full", app.colour(), drivers[driver].name]] : [])]);
    };
  },
  table: () => ({ columns: ["call", "driver", "season", "race", "lap", "change (s a lap)"], rows: rows.flatMap(r => r.list.filter(c => !app.state.driver || c[1] === app.state.driver).map(c => [r.call.name, drivers[c[1]].name, c[2].slice(0, 4), app.data.races[c[2]].event, c[3], c[0]])) }),
  method: () => {
    const { call, list, all } = rows[app.state.call], name = call.name.toLowerCase(), idea = "Does the driver get faster after the call, by more than the teammate does in the same laps?";
    const limits = [`The chart ends at ${REACH} s. Calls beyond it are drawn at the edge, and the averages use their real values.`, "“Push” often follows slower laps. When the notebook allows for them, the gain is no longer clear, so part of it may be recovery.", "The interval counts races, not calls, and needs at least 5. With a filter it is a t-interval.",
      `We made ${q4.tests} tests, so a few would look clear by luck. The Holm correction allows for that. ${q4.survive.map(([call, , p]) => `The lap time after “${q4.calls.find(c => c.id === call).name.toLowerCase()}” keeps p = ${p.toFixed(3)}, the others do not stay below 0.05.`).join(" ")}`];
    if (!list.length) return { idea, limits };
    const typical = [...list].sort((a, b) => Math.abs(a[0] - all.mean) - Math.abs(b[0] - all.mean))[0], sure = all.low > 0 || all.high < 0;
    return { idea, limits, steps: [
      { value: signed(typical[0], 2), unit: "s a lap", title: `A typical “${name}” call`, text: `${drivers[typical[1]].name}, ${app.raceName(typical[2])}, lap ${typical[3]}. The 3 laps after minus the 3 before, and minus the same change of the teammate.` },
      { sign: "→", draw: drawDots(list.map(c => c[0]), REACH, all.mean), title: `All ${count(list.length, "call")}`, text: "1 dot is 1 call. The thin line is no change, the yellow line the average." },
      { sign: "=", value: signed(all.mean, 2), unit: "s a lap", title: "The average change", text: all.mean < 0 ? "Below 0 is faster than the teammate." : "Above 0 is slower than the teammate." },
      { sign: "→", value: all.low == null ? "Not tested" : sure ? "Clear" : "Not clear", title: all.low == null ? "Too few races" : `95% interval: ${span95(all.low, all.high, 2)}`, text: all.low == null ? "" : sure ? "It leaves out 0." : "It includes 0, so the change may be chance." }] };
  } });

  const around = panel(app, box, { id: "around", title: "Lap by lap", tall: 512, wide: 5, draw(body, scope, title) {
    const redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      const call = q4.calls[app.state.call], x = scale(q4.laps[0], q4.laps.at(-1), 58, w - 14), reach = Math.max(...q4.calls.flatMap(c => c.profile).map(Math.abs)) * 1.12, y = scale(reach, -reach, h - 34, 24);
      for (const [from, text] of [[-3, "3 before"], [1, "3 after"]]) { make("rect", { x: x(from) - 11, y: 24, width: x(from + 2) - x(from) + 22, height: h - 58, class: "band", rx: 4 }, svg); make("text", { x: x(from + 1), y: 15, "text-anchor": "middle" }, svg, text); }
      for (const [v, text] of [[-.1, "−0.1 s"], [0, "0"], [.1, "+0.1 s"]]) { make("line", { x1: 50, x2: w, y1: y(v), y2: y(v), class: v ? "axis" : "zero" }, svg); make("text", { x: 44, y: y(v) + 4, "text-anchor": "end" }, svg, text); }
      make("text", { x: 0, y: 15 }, svg, "Faster"); make("text", { x: 0, y: h - 34 }, svg, "Slower");
      q4.laps.forEach(lap => { if (w > 300 || lap % 2 === 0) make("text", { x: x(lap), y: h - 10, "text-anchor": "middle", class: lap ? null : "mark" }, svg, lap ? signed(lap, 0) : "Call"); });
      make("line", { x1: x(0), x2: x(0), y1: 24, y2: h - 30, stroke: MARK, "stroke-width": 1.5, "stroke-dasharray": "3 5" }, svg);
      const xs = q4.laps.map(x), ys = call.profile.map(y);
      make("path", { d: line(xs, ys), fill: "none", stroke: INK, "stroke-width": 2.5, "stroke-linejoin": "round" }, svg);
      xs.forEach((px, i) => { const dot = make("circle", { cx: px, cy: ys[i], r: 4.5, fill: q4.laps[i] > 0 ? MARK : INK, stroke: PANEL, "stroke-width": 2 }, svg); hint(app, dot, `${signed(call.profile[i], 2)} s against the usual gap\n${q4.laps[i] ? `Lap ${signed(q4.laps[i], 0)}` : "Lap of the call"}`); });
    });
    return () => { title(`Lap by lap around “${q4.calls[app.state.call].name.toLowerCase()}”`); scope("0 is the usual gap to the teammate. Average of all calls.\nThe filters do not change this chart."); redraw(); };
  },
  table: () => ({ columns: ["lap from call", ...q4.calls.map(c => `${c.name.toLowerCase()} (s)`)], rows: q4.laps.map((lap, i) => [lap, ...q4.calls.map(c => c.profile[i])]) }) });

  make("h2", { class: "second" }, box, "Does a stressed voice come before mistakes?");
  const spoken = make("div", { class: "second-answer" }, box), told = make("p", { class: "answer" }, spoken), counted = make("p", { class: "answer-more" }, spoken);
  const stress = panel(app, box, { id: "stress", title: "Mistakes after a message", tall: 344, wide: 5, everyone: true, draw(body, scope) {
    let groups = [];
    const redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      const left = 44, bottom = h - 46, high = Math.max(.08, ...groups.map(r => r.high ?? r.share ?? 0)) * 1.06, y = scale(high, 0, (w - left) / 3 < 120 ? 26 : 8, bottom), wide = (w - left) / 3, narrow = wide < 120;
      yAxis(svg, y, ticks(0, high, 4), left, w, v => percent(v));
      groups.forEach((r, i) => {
        const x = left + (i + .5) * wide;
        make("text", { x, y: h - 24, "text-anchor": "middle", class: "strong" }, svg, VOICES[r.third]);
        make("text", { x, y: h - 6, "text-anchor": "middle" }, svg, `${r.mistakes} of ${r.n.toLocaleString("en")}`);
        if (r.share == null) return;
        estimate(svg, { x, y: y(r.share), low: r.low == null ? null : y(r.low), high: r.low == null ? null : y(r.high), colour: INK, filled: true, across: false, r: 6 });
        make("text", narrow ? { x, y: y(r.high ?? r.share) - 11, "text-anchor": "middle", class: "strong" } : { x: x + 14, y: y(r.share) + 5, class: "strong" }, svg, percent(r.share, 1));
      });
    });
    return () => { groups = measureVoice(app); scope("How often a [[mistake]] follows within 3 laps.\nAll drivers together."); redraw(); };
  },
  table: () => ({ columns: ["season", "race", "voice", "messages", "followed by a mistake"], rows: voice.each.filter(r => app.keep(r[0])).map(r => [r[0].slice(0, 4), app.data.races[r[0]].event, VOICES[r[1]].toLowerCase(), r[2], r[3]]) }),
  method: () => {
    const [calm, , tense] = measureVoice(app), gap = voiceGap(app, app.keep), points = v => signed(100 * v, 1), limits = ["The score is pitch, loudness and speaking rate against that driver's own normal voice. It may not capture stress well, so it is never shown per driver.", "The 3 groups are equal thirds of all messages.", "The lines in the chart treat every message as independent, as in the notebook. The interval of the difference counts races, because messages of one race are alike."];
    const idea = "Does a [[mistake]] follow more often within 3 laps when the message sounded stressed?";
    if (!calm.n || !tense.n) return { idea, limits };
    return { idea, limits, steps: [
      { value: percent(tense.share, 1), title: "After stressed messages", text: `${tense.mistakes} of ${tense.n.toLocaleString("en")} are followed by a mistake.` },
      { sign: "−", value: percent(calm.share, 1), title: "After calm messages", text: `${calm.mistakes} of ${calm.n.toLocaleString("en")}.` },
      { sign: "=", value: points(tense.share - calm.share), unit: "points", title: "The difference", text: "Above 0: more mistakes after a stressed voice." },
      { sign: "→", value: !gap ? "Not tested" : gap[1] > 0 || gap[2] < 0 ? "Clear" : "Not clear", title: gap ? `95% interval: ${points(gap[1])} to ${points(gap[2])}` : "Too few mistakes or races", text: !gap ? "" : gap[1] > 0 || gap[2] < 0 ? "It leaves out 0." : "It includes 0, so the difference may be chance." }] };
  } });

  const check = panel(app, box, { id: "check", title: "Does the voice react at all?", tall: 344, wide: 4, draw(body, scope) {
    const names = { pitch: "Pitch", loudness: "Loudness", "speaking rate": "Speaking rate" }, groups = [voice.battle, voice.words], reach = 1.08 * Math.max(...groups.flat().flatMap(m => [Math.abs(m.low), Math.abs(m.high)]));
    legend(body)([["full", GREY, "Another car close"], ["full", MARK, "Frustrated words"]]);
    const redraw = chart(make("div", { class: "plot" }, body), (svg, w, h) => {
      const left = 100, x = scale(-reach, reach, left, w - 6), row = Math.min(54, (h - 26) / 3);
      make("line", { x1: x(0), x2: x(0), y1: 0, y2: row * 3, class: "zero" }, svg);
      groups.forEach((list, k) => list.forEach((m, i) => {
        const y = (i + .5) * row + (k ? 9 : -9);
        if (!k) make("text", { x: 0, y: y + 13.5, class: "ink" }, svg, names[m.measure]);
        const mark = estimate(svg, { x: x(m.difference), y, low: x(m.low), high: x(m.high), colour: k ? MARK : GREY, filled: m.low > 0 || m.high < 0, r: 5.5 });
        hint(app, mark, `${names[m.measure]}, ${k ? "frustrated words" : "another car close"}\n${signed(m.difference, 2)} (${span95(m.low, m.high, 2)}) usual spreads`);
      }));
      for (const [v, text, anchor] of [[-reach, "Lower", "start"], [0, "Same", "middle"], [reach, "Higher", "end"]]) make("text", { x: x(v), y: row * 3 + 18, "text-anchor": anchor }, svg, text);
    });
    return () => { scope("Against all other messages. Only pitch clearly rises, and only with frustrated words."); redraw(); };
  },
  table: () => ({ columns: ["messages", "measure", "difference", "low 95%", "high 95%"], rows: [["another car close", voice.battle], ["frustrated words", voice.words]].flatMap(([name, list]) => list.map(m => [name, m.measure, m.difference, m.low, m.high])) }),
  method: () => ({ idea: "A stress score should rise in stressful moments. We checked 2 of them.",
    limits: ["Another car close, behind or ahead: no measure clearly changes. So the stress score may not capture stress well.", `Frustrated words, such as “come on” or “what was that”: pitch rises in these ${count(voice.words[0].clips, "message")}. We added this check after the first results.`, "Measured in usual spreads of that driver's voice (standard deviations). All seasons. The filters do not change it."] }) });

  const speakers = panel(app, box, { id: "speakers", title: "Who is talking", tall: 344, wide: 3, draw(body, scope) {
    const total = Object.values(voice.roles).reduce((a, b) => a + b, 0), share = k => Math.round(100 * voice.roles[k] / total), list = make("div", { class: "comms" }, body);
    let bars = 0;
    for (const [who, name] of [["engineer", "Engineer"], ["driver", "Driver"], ["unsure", "Unclear"]]) {
      const part = make("div", { class: who }, list), label = make("p", {}, part);
      make("b", {}, label, `${share(who)}%`);
      label.append(` ${name}`);
      const wave = make("div", { class: "wave" }, part);   // 1 line is 1%, its height is only a drawing of a voice
      for (let i = 0; i < share(who); i++, bars++) make("i", { style: `height:${Math.round(22 + 74 * Math.abs(Math.sin(bars * .47) * Math.cos(bars * 1.31 + .6)))}%` }, wave);
    }
    return () => scope(`${total.toLocaleString("en")} pieces of speech.\nAll seasons.`);
  } });

  return { update() {
    rows = measureCalls(app);
    const clear = rows.filter(r => r.all.low > 0 || r.all.high < 0), known = rows.filter(r => r.all.low != null), effect = r => `after “${r.call.name.toLowerCase()}”, drivers ${r.all.mean < 0 ? "gain" : "lose"} ${Math.abs(r.all.mean).toFixed(2)} s a lap`;
    const words = clear.map(effect).join(", and "), sure = q4.calls.filter(c => c.tested[1] > 0 || c.tested[2] < 0), first = rows[0].call, sized = clear.map(r => count(r.all.n, "call")).join(" and ");
    if (!known.length) top.answer("Too few calls in this selection to test.", `A test needs calls from ${MIN_RACES} races.`);
    else if (!clear.length) top.answer("No call is followed by a clear change.", "Each change is compared with the teammate in the same laps.");
    else if (app.tested()) top.answer(`Only one: ${words} on their teammate.`, `Part of it may be recovery. Allowing for slow laps before the call, it is ${Math.abs(first.recovery[0]).toFixed(2)} s and no longer clear.`);
    else top.answer(`${words[0].toUpperCase()}${words.slice(1)} on their teammate.`, clear.some(r => !sure.includes(r.call)) ? `Measured on ${sized}. Over all races only ${sure.map(c => `“${c.name.toLowerCase()}”`).join(" and ")} is clear, so this may be luck.` : `Measured on ${sized} in this selection.`);
    const [verdict, numbers] = voiceWords(app);
    write(app, told, verdict); write(app, counted, numbers);
    [calls, around, stress, check, speakers].forEach(p => p.update());
  } };
}
