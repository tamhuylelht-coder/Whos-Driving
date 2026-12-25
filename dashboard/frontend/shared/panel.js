// One chart with a title, a line of context, its data and its method. The chart is what you see first.
// method() gives { idea, steps, table, limits } and opens under the chart, so the chart it explains stays in view.
// example: the whole panel explains something, so it has the violet outline of a method.

function panel(app, view, { id, title, tall, wide = 12, draw, table, method, everyone = false, example = false }) {
  const box = make("section", { class: `panel${example ? " example" : ""}`, id, style: `--wide:${wide};--tall:${tall ? `${tall}px` : "auto"}`, "aria-label": title }, view), front = make("div", { class: "front" }, box), bar = make("header", {}, front), name = make("div", {}, bar);
  const head = make("h3", {}, name, title), scope = make("p", {}, name), tabs = make("div", { class: "more", role: "group", "aria-label": `More about: ${title}` }, bar);
  const plot = make("div", { class: "body" }, front), data = make("div", { class: "body data", hidden: "" }, front), drawer = make("div", { class: "method", hidden: "" }, box);
  let latest = 0;
  if (table) {                                             // the numbers take the place of the chart
    const b = make("button", { type: "button", "aria-pressed": "false" }, tabs, "Data");
    b.onclick = () => { data.hidden = !data.hidden; plot.hidden = !data.hidden; b.setAttribute("aria-pressed", !data.hidden); if (!data.hidden) fill(); };
  }
  if (method) {
    const b = make("button", { type: "button", class: "open-method", "aria-expanded": "false" }, tabs, "Method");
    b.onclick = () => {
      drawer.hidden = !drawer.hidden;
      b.setAttribute("aria-expanded", !drawer.hidden);
      if (drawer.hidden) return;
      explain(app, drawer, method());
      drawer.scrollIntoView({ block: "nearest", behavior: calm.matches ? "auto" : "smooth" });
    };
  }

  const tidy = v => typeof v === "number" ? +v.toFixed(3) : v ?? "";
  function fill() {
    const { columns, rows } = table(), all = [columns, ...rows.map(r => r.map(tidy))];
    data.replaceChildren();
    const save = make("button", { type: "button", class: "plain" }, data, `Download ${count(rows.length, "row")} as CSV`), grid = make("table", {}, make("div", { class: "scroll", tabindex: 0 }, data));
    save.disabled = !rows.length;
    save.onclick = () => {
      const text = all.map(r => r.map(v => /[",\n]/.test(v) ? `"${String(v).replaceAll('"', '""')}"` : v).join(",")).join("\n"), s = app.state;
      const link = make("a", { href: URL.createObjectURL(new Blob(["\ufeff" + text], { type: "text/csv" })), download: `${[id, ...(everyone ? [] : [s.driver, s.mate]), ...s.seasons, s.track.replace(/\W+/g, "-")].filter(Boolean).join("_")}.csv` });
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 2000);
    };
    const headings = make("tr", {}, make("thead", {}, grid)), body = make("tbody", {}, grid);
    columns.forEach(c => make("th", { scope: "col" }, headings, c));
    all.slice(1).forEach(r => { const tr = make("tr", {}, body); r.forEach(v => make("td", { class: typeof v === "number" ? "number" : null }, tr, typeof v === "number" ? String(v).replace("-", "−") : v)); });
  }

  const say = text => write(app, scope, text), repaint = draw(plot, say, text => { head.textContent = text; });
  return {
    box,
    async update() {                                       // a chart may load a file first, and the table waits for it
      const now = ++latest;
      box.setAttribute("aria-busy", true);                 // until then it still shows the last selection: dimmed, and nothing to download
      try { await repaint(); } finally { if (now === latest) box.removeAttribute("aria-busy"); }
      if (now !== latest) return;
      if (!data.hidden) fill();
      if (!drawer.hidden) explain(app, drawer, method());
    },
  };
}

// A method in the same shape everywhere: the idea, the calculation with real numbers, and what limits the result.
// steps = [{ sign, value, unit, draw, title, text }, ...]. A step shows a number or a small drawing of real data, and the sign says how it follows from the step before.
// table = [[column, ...], [cell, ...], ...] compares methods that differ in only a few ways.
const SIGNS = { "→": "then", "−": "minus", "=": "equals", "÷": "divided by" };

function explain(app, box, { idea, steps = [], table = null, limits = [] }) {
  box.replaceChildren();
  write(app, make("p", { class: "idea" }, box), idea);
  if (steps.length) {
    const list = make("ol", { class: "sum", style: `--steps:${steps.length}` }, box);
    for (const { sign, value, unit = "", draw, title, text } of steps) {
      const step = make("li", {}, list), show = make("div", { class: "shown" }, step);
      if (sign) make("span", { class: "sign", role: "img", "aria-label": SIGNS[sign] }, show, sign);
      if (draw) chart(make("div", { class: "small-plot" }, show), draw)();
      else { make("strong", {}, show, value); if (unit) make("span", { class: "unit" }, show, ` ${unit}`); }
      write(app, make("h4", {}, step), title);
      if (text) write(app, make("p", {}, step), text);
    }
  }
  if (table) {
    const [columns, ...rows] = table, grid = make("table", {}, make("div", { class: "differences", tabindex: 0 }, box)), head = make("tr", {}, make("thead", {}, grid)), body = make("tbody", {}, grid);
    columns.forEach(c => make("th", { scope: "col" }, head, c));
    rows.forEach(([name, ...cells]) => { const tr = make("tr", {}, body); make("th", { scope: "row" }, tr, name); cells.forEach(text => write(app, make("td", {}, tr), text)); });
  }
  if (!limits.length) return;
  const notes = make("div", { class: "limits" }, box);
  make("h4", {}, notes, "Limits");
  const each = make("ul", {}, notes);
  limits.forEach(text => write(app, make("li", {}, each), text));
}

// Small drawings of real data for the steps
const drawRaces = groups => (svg, w, h) => {               // groups = [[number of races, colour], ...], 1 block per race
  const n = groups.reduce((t, g) => t + g[0], 0), step = Math.min(9, w / n), rows = groups.flatMap(([k, colour]) => Array(k).fill(colour));
  rows.forEach((colour, i) => make("rect", { x: i * step, y: h / 2 - 11, width: Math.max(1, step - (step > 4 ? 1.5 : .7)), height: 22, fill: colour }, svg));
};
const drawDots = (values, reach, mean = null, colour = GREY) => (svg, w, h) => {      // 1 dot per value, and the line at 0
  const x = scale(-reach, reach, 5, w - 5);
  make("line", { x1: x(0), x2: x(0), y1: 2, y2: h - 2, class: "zero" }, svg);
  values.forEach((v, i) => make("circle", { cx: x(clamp(v, -reach, reach)), cy: h / 2 + scatter(i) * h * .7, r: 2.6, fill: colour, opacity: .6 }, svg));
  if (mean != null) make("line", { x1: x(mean), x2: x(mean), y1: 2, y2: h - 2, stroke: MARK, "stroke-width": 2.5 }, svg);
};
const drawLine = (values, colour = INK) => (svg, w, h) => {
  const y = scale(Math.min(...values), Math.max(...values), h - 6, 6);
  make("path", { d: line(values.map((_, i) => i / (values.length - 1) * w), values.map(y)), fill: "none", stroke: colour, "stroke-width": 1.8, "stroke-linejoin": "round" }, svg);
};

// What every colour and mark means. items = [[mark, colour, words], ...]
function legend(box) {
  const key = make("div", { class: "key" }, box);
  return items => {
    key.replaceChildren();
    for (const [mark, colour, text] of items) { const one = make("span", {}, key); make("i", { class: mark, style: `--k:${colour}` }, one); one.append(text); }
  };
}

// The top of a view: the question, then always the same 2 lines (the answer, and what to compare it with), and choices of this view only.
function heading(app, view, question) {
  const box = make("header", { class: "head" }, view), text = make("div", {}, box);
  make("h2", {}, text, question);
  const all = make("div", { "aria-live": "polite" }, text), answer = make("p", { class: "answer" }, all), more = make("p", { class: "answer-more" }, all);
  return { answer(first, second = "") { write(app, answer, first); write(app, more, second); }, tools: make("div", { class: "tools" }, box) };
}

function note(svg, w, h, text) {
  const words = text.split(" "), rows = [""];
  for (const word of words) if ((rows.at(-1) + word).length * 7.2 > Math.min(w - 20, 380)) rows.push(word); else rows[rows.length - 1] += ` ${word}`;
  rows.forEach((row, i) => make("text", { x: w / 2, y: h / 2 + (i - (rows.length - 1) / 2) * 21, "text-anchor": "middle", class: "note" }, svg, row.trim()));
}

function hint(app, el, text) {                             // a tooltip above an element, also for the keyboard
  const words = () => typeof text === "function" ? text() : text;
  const on = () => { const r = el.getBoundingClientRect(); say(app, r.left + r.width / 2, r.top + 4, words()); }, off = () => say(app, 0, 0, "");
  el.addEventListener("pointerenter", on); el.addEventListener("pointerleave", off); el.addEventListener("click", on);   // the click is for touch screens
  el.addEventListener("focus", () => { if (el.matches(":focus-visible")) { on(); el.addEventListener("blur", off, { once: true }); } });
}
