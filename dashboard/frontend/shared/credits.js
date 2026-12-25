// Sources and licences
function creditsWindow(app) {
  const dialog = app.root.querySelector(".credits"), box = dialog.querySelector("div");
  box.innerHTML = `<p>Unofficial student project. It is not associated in any way with the Formula 1 companies. F1, FORMULA ONE, FORMULA 1 and related marks are trade marks of Formula One Licensing B.V.</p>
    <p>Data: <a href="https://openf1.org">OpenF1</a> and <a href="https://github.com/jolpica/jolpica-f1">Jolpica</a> (CC BY-NC-SA 4.0), <a href="https://github.com/theOehrly/Fast-F1">FastF1</a> and <a href="https://github.com/TracingInsights">TracingInsights</a>.</p>
    <p>Car: <a href="https://sketchfab.com/3d-models/f1-car-6497a2d5db654120b94a6dfaeddf3b2b">“F1 Car” by Carlos.Maciel</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Our flat side view was drawn from this model, without logos.</p>
    <p>Photos: cropped.</p>`;
  const rows = make("table", {}, box);
  for (const c of app.data.credits) {
    const tr = make("tr", {}, rows);
    make("td", {}, tr, c.name);
    make("a", { href: c.source }, make("td", {}, tr), c.photographer);
    make("a", { href: c.licence_url }, make("td", {}, tr), c.licence);
  }
  box.querySelectorAll("a").forEach(a => { a.target = "_blank"; a.rel = "noopener"; });
  app.root.querySelector("#open-credits").onclick = () => dialog.showModal();
}
