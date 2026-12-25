// Formula 1 words, explained once. They are dotted on the page and show their meaning, and one window lists them all.

const F1_WORDS = {
  "clean lap": ["Clean lap", "A dry lap at racing speed. The first lap, laps with a pit stop and laps behind the safety car are left out."],
  gear: ["Gear", "F1 cars have 8 gears. A slow turn needs a low gear."],
  grid: ["Grid", "The order in which the cars start, place 1 in front. It comes mostly from qualifying, a session for the fastest single lap."],
  gp: ["Grand Prix (GP)", "One race of the season. A season has up to 24."],
  mistake: ["Mistake", "A lap at least 1.5 s slower than the driver's recent normal laps, after removing what all cars lost on that lap."],
  "new cars": ["2026 cars", "New rules changed the cars in 2026. Those races are never averaged with earlier ones."],
  "pit stop": ["Pit stop", "The car leaves the track for a moment to get new tyres."],
  "radio call": ["Radio call", "A request from the team to the driver during the race, such as “push”."],
  "safety car": ["Safety car", "It leads the field slowly while the track is cleared after an accident."],
  setup: ["Setup", "How a car is adjusted before the race, such as its wings. Teammates can choose different setups."],
  style: ["Driving style", "Here: 4 habits in every turn. Where the driver brakes, the slowest speed, where the car is back on full throttle, and the gear."],
  "team pace": ["Team pace", "How strong a team is at that moment: the average finishing place of its 2 cars in the last 5 races."],
  teammates: ["Teammates", "Every team enters 2 cars of the same design. Their 2 drivers are teammates, so comparing them takes the car out of the comparison."],
  throttle: ["Throttle", "The accelerator pedal. Full throttle means pressed all the way down."],
  turn: ["Turn", "A bend of the track, also called a corner. Turns are numbered from the start line."],
};

// Text with a little structure: every line on its own, **strong** words, and [[F1 words]] or [[shown|F1 word]] that explain themselves
function write(app, el, text) {
  el.replaceChildren();
  for (const row of String(text ?? "").split("\n").filter(Boolean)) {
    const line = make("span", { class: "sentence" }, el);
    for (const part of row.split(/(\*\*[^*]+\*\*|\[\[[^\]]+\]\])/)) {
      if (part.startsWith("**")) make("b", {}, line, part.slice(2, -2));
      else if (part.startsWith("[[")) {
        const [shown, word = shown] = part.slice(2, -2).split("|"), [title, meaning] = F1_WORDS[word.toLowerCase()];
        hint(app, make("button", { type: "button", class: "term" }, line, shown), `${title}\n${meaning}`);
      } else line.append(part);
    }
  }
}

function wordsWindow(app) {
  const dialog = app.root.querySelector(".words-window"), box = dialog.querySelector("div"), list = make("dl", {}, box);
  list.before(make("h2", {}, null, `Formula 1 in ${Object.keys(F1_WORDS).length} words`), make("p", {}, null, "Words with dots under them show the same explanation anywhere on the page."));
  for (const [title, meaning] of Object.values(F1_WORDS)) { const item = make("div", {}, list); make("dt", {}, item, title); make("dd", {}, item, meaning); }
  app.root.querySelectorAll(".open-words").forEach(b => { b.onclick = () => dialog.showModal(); });
  dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
}
