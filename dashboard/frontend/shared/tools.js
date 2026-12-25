// Helpers used by every view.

const INK = "#eceef1", GREY = "#8d95a3", FAINT = "#474d58", MARK = "#ffd23f", PANEL = "#181b20";
const HABIT_UNITS = ["m", "km/h", "m", "gears"];
const signed = (v, d = 1) => { const text = Math.abs(v).toFixed(d); return `${Number(text) === 0 ? "" : v > 0 ? "+" : "−"}${text}`; };
const span95 = (low, high, d = 1) => `${signed(low, d)} to ${signed(high, d)}`;
const percent = (v, d = 0) => `${(100 * v).toFixed(d)}%`;
const count = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : word.endsWith("h") ? "es" : "s"}`;

const SVG_TAGS = new Set(["svg", "g", "path", "circle", "ellipse", "line", "rect", "text", "tspan", "polyline"]);
const calm = matchMedia("(prefers-reduced-motion: reduce)");

function make(tag, attrs = {}, parent = null, text = null) {
  const el = SVG_TAGS.has(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) if (value != null) el.setAttribute(key, value);
  if (text != null) el.textContent = text;
  if (parent) parent.append(el);
  return el;
}

// Drawing again replaces the elements. The focus goes back to the one with the same name.
function keepFocus(box, draw) {
  const was = box.getRootNode().activeElement, inside = was && was !== box && box.contains(was), name = el => el.getAttribute("aria-label") ?? el.textContent;
  const same = () => [...box.querySelectorAll(was.tagName)].filter(el => name(el) === name(was)), at = inside ? same().indexOf(was) : 0;
  draw();
  if (inside && !was.isConnected) (same()[at] ?? same()[0])?.focus({ preventScroll: true });
}

// A drawing that fills its box and is drawn again when the box changes size.
function chart(box, draw) {
  const svg = make("svg", { width: "100%", height: "100%" }, box);
  const redraw = () => {
    const w = box.clientWidth, h = box.clientHeight;
    if (w < 10 || h < 10) return;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    keepFocus(svg, () => { svg.replaceChildren(); draw(svg, w, h); });
  };
  new ResizeObserver(redraw).observe(box);
  return redraw;
}

// A place for a chart that scrolls sideways on a phone instead of getting too narrow to read.
const wideBox = (box, attrs = {}) => make("div", { class: "inner", ...attrs }, make("div", { class: "plot wide-plot" }, box));

const scale = (a, b, from, to) => value => from + (value - a) / (b - a) * (to - from);
const line = (xs, ys) => xs.map((x, i) => `${i ? "L" : "M"}${x.toFixed(1)} ${ys[i].toFixed(1)}`).join("");
// A round line through the points, for roads.
const curve = (xs, ys) => xs.map((x, i) => {
  if (!i) return `M${x} ${ys[0]}`;
  const at = k => clamp(k, 0, xs.length - 1), pull = (v, a, b, c) => v[at(a)] + (v[at(b)] - v[at(c)]) / 6;
  return `C${pull(xs, i - 1, i, i - 2)} ${pull(ys, i - 1, i, i - 2)} ${pull(xs, i, i - 1, i + 1)} ${pull(ys, i, i - 1, i + 1)} ${x} ${ys[i]}`;
}).join("");
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

// Calls step(0 to 1) for `ms` milliseconds. Returns a function that stops it.
function play(ms, step, done) {
  if (calm.matches) { step(1); if (done) done(); return () => {}; }
  let start, id;
  const tick = now => {
    start ??= now;
    const p = Math.min(1, (now - start) / ms);
    step(p);
    if (p < 1) id = requestAnimationFrame(tick); else if (done) done();
  };
  id = requestAnimationFrame(tick);
  return () => cancelAnimationFrame(id);
}

// Always the same "random" height for dot i, so dots do not jump between redraws.
const scatter = i => ((i * 0.6180339887) % 1) - .5;

function mix(from, to, p) {
  const read = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
  const a = read(from), b = read(to);
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * p)).join()})`;
}

// A track outline: fits the box, and can say where the car is after some metres.
function trackPath([xs, ys], w, h, pad) {
  const left = Math.min(...xs), top = Math.min(...ys), wide = Math.max(...xs) - left, tall = Math.max(...ys) - top;
  const k = Math.min((w - 2 * pad) / wide, (h - 2 * pad) / tall);
  const place = (x, y) => [(x - left) * k + (w - wide * k) / 2, (y - top) * k + (h - tall * k) / 2];
  const points = xs.map((x, i) => place(x, ys[i]));
  const length = [0];
  for (let i = 1; i < xs.length; i++) length.push(length[i - 1] + Math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]) / 10);
  const full = length[length.length - 1] + Math.hypot(xs[0] - xs[xs.length - 1], ys[0] - ys[ys.length - 1]) / 10;
  const px = points.map(p => p[0]), py = points.map(p => p[1]);
  return {
    place, px, py,
    d: line(px, py),
    at(metres) {                                          // position on screen, metres from the start of the outline
      const m = ((metres % full) + full) % full;
      if (m > length[length.length - 1]) {                // the gap between the last and the first point
        const p = (m - length[length.length - 1]) / (full - length[length.length - 1]), n = px.length - 1;
        return [px[n] + (px[0] - px[n]) * p, py[n] + (py[0] - py[n]) * p];
      }
      return [between(length, px, m), between(length, py, m)];
    },
    metresOf(x, y) {                                      // the nearest point of the outline
      let best = 0, near = Infinity;
      xs.forEach((xi, i) => { const d = (xi - x) ** 2 + (ys[i] - y) ** 2; if (d < near) { near = d; best = i; } });
      return length[best];
    },
  };
}

// Buttons where one is pressed.
function choices(box, options, chosen, pick) {
  keepFocus(box, () => {
    box.replaceChildren();
    for (const [value, text] of options) {
      const b = make("button", { type: "button", "aria-pressed": value === chosen }, box, text);
      b.onclick = () => { for (const other of box.children) other.setAttribute("aria-pressed", other === b); pick(value); };
    }
  });
}

// Arrow keys move between the options of a radio group.
function arrows(group, find) {
  group.addEventListener("keydown", e => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    const all = [...group.querySelectorAll(find)], at = all.indexOf(e.target);
    if (!step || at < 0) return;
    e.preventDefault(); e.stopPropagation();
    const next = all[(at + step + all.length) % all.length];
    next.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    const now = [...group.querySelectorAll(find)];
    now[(at + step + now.length) % now.length].focus();
  });
}

function photo(app, id, box) {
  const d = app.data.drivers[id];
  return d.photo && make("img", { class: "face", src: `${app.files}drivers/${id}.jpg`, alt: d.full }, box);
}

const CAR_FROM_ABOVE = `<svg class="top-car" viewBox="0 0 24 52" aria-hidden="true"><g fill="currentColor"><rect x="2" y="1" width="20" height="4" rx="1.2"/><path d="M10.4 4h3.2l1.6 13 3.4 3 .6 14-3.4 9h-7.6l-3.4-9 .6-14 3.4-3z"/><rect x="3" y="46" width="18" height="4.6" rx="1.2"/></g><g fill="#5d636f"><rect x=".6" y="8" width="5" height="9.4" rx="1.6"/><rect x="18.4" y="8" width="5" height="9.4" rx="1.6"/><rect x="0" y="34" width="5.6" height="10.4" rx="1.8"/><rect x="18.4" y="34" width="5.6" height="10.4" rx="1.8"/></g><ellipse cx="12" cy="22.5" rx="2.6" ry="4.4" fill="#08090a"/></svg>`;

function say(app, x, y, text) {                            // the tooltip at a place on the screen
  const box = app.root.querySelector(".tip");
  box.textContent = text;
  box.hidden = !text;
  if (!text) return;
  const w = box.offsetWidth, h = box.offsetHeight;
  box.style.left = `${clamp(x - w / 2, 8, innerWidth - w - 8)}px`;
  box.style.top = `${y > h + 20 ? y - h - 12 : y + 16}px`;
}

// The keyboard version of moving over a chart: arrow keys go from race to race, Enter marks one.
function walk(area, label, n, start, show, pick) {
  let at = clamp(start, 0, n - 1);
  const go = () => { const text = show(at); area.setAttribute("aria-valuenow", at + 1); area.setAttribute("aria-valuetext", text); };
  for (const [key, v] of Object.entries({ role: "slider", tabindex: 0, class: "area", "aria-label": `${label}. Arrow keys go through the races, Enter marks one.`, "aria-valuemin": 1, "aria-valuemax": n, "aria-valuenow": at + 1 })) area.setAttribute(key, v);
  area.addEventListener("focus", () => { if (area.matches(":focus-visible")) go(); });
  area.addEventListener("blur", () => show(null));
  area.addEventListener("keydown", e => {
    const next = { ArrowRight: at + 1, ArrowUp: at + 1, ArrowLeft: at - 1, ArrowDown: at - 1, Home: 0, End: n - 1 }[e.key];
    if (next !== undefined) { e.preventDefault(); at = clamp(next, 0, n - 1); go(); }
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(at); }
  });
}

// Hovering near a point shows it, and marks the same race in every other chart. A click keeps the race marked.
function pointLayer(app, id, label, svg, w, h, points) {
  const rings = make("g", { class: "rings" }, svg), area = make("rect", { width: w, height: h, fill: "transparent" }, svg);
  points.sort((a, b) => a.x - b.x);
  const show = i => { const p = points[i], r = svg.getBoundingClientRect(); app.links.forEach(mark => mark(p?.race)); say(app, r.left + (p?.x ?? 0), r.top + (p?.y ?? 0), p?.text ?? ""); return p?.text; };
  const marked = points.findIndex(p => p.race === app.state.race), pick = i => app.set({ race: app.state.race === points[i].race ? "" : points[i].race });
  walk(area, label, points.length, marked < 0 ? points.length - 1 : marked, show, pick);
  app.links.set(id, race => {
    rings.replaceChildren();
    for (const p of points) if (race && p.race === race) make("circle", { cx: p.x, cy: p.y, r: 7 }, rings);
  });
  const find = e => {
    const r = svg.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    let best = null, near = 22;
    for (const p of points) { const d = Math.hypot(p.x - x, p.y - y); if (d < near) { near = d; best = p; } }
    return best;
  };
  area.addEventListener("pointermove", e => {
    const p = find(e);
    area.style.cursor = p ? "pointer" : "";
    show(points.indexOf(p));
  });
  area.addEventListener("pointerleave", () => show(-1));
  area.addEventListener("click", e => { const p = find(e); if (p) pick(points.indexOf(p)); });
}

function yAxis(svg, y, values, left, right, text) {         // text(value, decimals that tell the values apart)
  const digits = values.length > 1 ? Math.max(0, Math.ceil(-Math.log10(values[1] - values[0]) - 1e-6)) : 0;
  for (const v of values) {
    make("line", { x1: left, x2: right, y1: y(v), y2: y(v), class: v === 0 ? "zero" : "axis" }, svg);
    make("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, svg, text(v, digits));
  }
}

// Mean and interval as one mark. A filled dot means that the interval leaves out 0.
function estimate(parent, { x, y, low, high, colour, filled, across = true, r = 4 }) {
  const g = make("g", {}, parent);
  if (low != null) make("line", across ? { x1: low, x2: high, y1: y, y2: y, stroke: colour, "stroke-width": 2 } : { x1: x, x2: x, y1: low, y2: high, stroke: colour, "stroke-width": 2 }, g);
  make("circle", { cx: x, cy: y, r, fill: filled ? colour : PANEL, stroke: colour, "stroke-width": 1.8 }, g);
  return g;
}
