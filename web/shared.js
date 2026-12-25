"use strict";
// Used by every page.
const label = s => s.replaceAll("_", " ");
const pct = v => Math.round(v * 100) + "%";
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// ---- small DOM helper: text is always set as text, never as HTML ----
function el(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "on") node.addEventListener("click", v);
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("aria-") && typeof v === "boolean") node.setAttribute(k, String(v)); // aria needs the word, not an empty value
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  node.append(...kids.filter(k => k != null));
  return node;
}

const PAGES = [["./", "Map"], ["trip.html", "Trip plan"], ["label.html", "Add and label"], ["ask.html", "Ask"], ["model.html", "How sure is it?"]];
document.querySelector("nav").append(...PAGES.map(([href, text]) =>
  el("a", { href, "aria-current": document.querySelector("nav").dataset.here === href ? "page" : null }, text)));

// The bar of icons on the left (along the bottom on a phone). Every button is a real page or switch.
const ICONS = {
  "./": ["Map", "Map", "M9 4 3.5 6.5v13L9 17l6 3 5.5-2.5v-13L15 7zM9 4v13M15 7v13"],
  "trip.html": ["Trip plan", "Trip", "M6 19.5a2 2 0 1 0 0-4 2 2 0 0 0 0 4M18 8.5a2 2 0 1 0 0-4 2 2 0 0 0 0 4M8 17.5h6.5a3 3 0 0 0 0-6h-5a3 3 0 0 1 0-6H16"],
  "ask.html": ["Ask", "Ask", "M4 5.5h16v11h-9l-4.5 3.5v-3.5H4zM8 9.5h8M8 12.7h5"],
  "label.html": ["Add and label", "Label", "M12.5 4H20v7.5l-8.5 8.5L4 12.5zM16.2 7.8h.01"],
  "label.html#check": ["Check the AI's labels", "Check", "M5 4h14v16H5zM8.5 12.2l2.5 2.5 4.7-5.2"],
  "model.html": ["How sure is it?", "How sure", "M4 20h16M7 20v-6M12 20V9M17 20V5"],
};
const drawing = d => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), path = svg.appendChild(document.createElementNS(svg.namespaceURI, "path"));
  svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("aria-hidden", "true"); path.setAttribute("d", d);
  return svg;
};
const SUN = "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6 7 7M17 17l1.4 1.4M18.4 5.6 17 7M7 17l-1.4 1.4", MOON = "M19.5 14.5A8 8 0 0 1 9.5 4.5a8 8 0 1 0 10 10z";
const themeButton = el("button", { type: "button", on: () => {
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch { /* private window: lasts until the page closes */ }
  drawThemeButton();
  dispatchEvent(new Event("themechange")); // the map and charts pick their colors again
} });
function drawThemeButton() {
  const light = document.documentElement.dataset.theme === "light";
  themeButton.replaceChildren(drawing(light ? MOON : SUN), el("span", {}, light ? "Dark colors" : "Light colors"), el("small", {}, light ? "Dark" : "Light"));
  themeButton.setAttribute("aria-label", light ? "Dark colors" : "Light colors");
}
drawThemeButton();
const mark = drawing("M12 2.5 14.3 9.7 21.5 12l-7.2 2.3L12 21.5 9.7 14.3 2.5 12l7.2-2.3z");
mark.append(document.createElementNS(mark.namespaceURI, "path"));
mark.lastChild.setAttribute("d", "M12 2.5 14.3 9.7 12 12 9.7 9.7zM12 21.5 9.7 14.3 12 12l2.3 2.3z");
const rail = el("div", { class: "rail", role: "navigation", "aria-label": "Features" }, el("a", { class: "mark", href: "./", "aria-label": "Start page" }, mark),
  ...Object.entries(ICONS).map(([href, [text, short, d]]) => el("a", { href, "aria-label": text }, drawing(d), el("span", {}, text), el("small", {}, short))), themeButton);
(document.querySelector(".frame") || document.body).prepend(rail);
function markRail() { // the label page holds two of the features
  const here = document.querySelector("nav").dataset.here + (location.hash === "#check" ? "#check" : "");
  rail.querySelectorAll("a:not(.mark)").forEach(a => a.getAttribute("href") === here ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
}
markRail();

// A photo behind the title of every page but the map. Without photos the plain header stays.
const SCENES = { "trip.html": "Arakurayama Sengen Park", "ask.html": "Dōtonbori", "label.html": "Itsukushima Shrine", "model.html": "Mount Fuji" };
const getPhotos = d3.json("photos/photos.json").catch(() => ({ places: {}, articles: {} })); // src/photos.py writes it
getPhotos.then(({ articles }) => {
  const a = articles[SCENES[document.querySelector("nav").dataset.here]], header = document.querySelector("header");
  if (!a?.file) return;
  header.classList.add("scene");
  header.style.backgroundImage = `url("photos/${a.file}")`;
  header.append(el("a", { class: "credit", href: a.source, target: "_blank", rel: "noopener" }, `Photo: ${a.by}, ${a.license}`));
});

// Shown under a quote whose prices, rules or weather may no longer hold.
const ageNote = notes => notes?.length ? el("div", { class: "aged" }, ...notes.map(n => el("div", {}, n))) : null;

// The local server behind labeling, link drop-in and chat. Fails when the site is served as plain files.
async function api(path, body) {
  const r = await fetch("/api/" + path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const out = await r.json();
  if (!r.ok) throw new Error(out.error);
  return out;
}

// The page's own notice covers sample data. Real clips labeled by an AI get a different one.
function showNotice(sample, ai, total) {
  const box = document.querySelector("#notice");
  if (!sample && ai) box.replaceChildren(el("strong", {}, "Rough estimate."),
    ` An AI, not a person, judged ${ai} of the ${total} labeled clips from their text. They are speakers' opinions, not checked facts.`);
  box.hidden = !sample && !ai;
}

// Your own fitted clips (web/local/, private) win over the made-up demo.
async function loadData() {
  const pair = dir => Promise.all(["clips", "model"].map(f => d3.json(`${dir}/${f}.json`)));
  const [data, model] = await pair("local").catch(() => pair("demo"));
  showNotice(data.sample, data.clips.filter(c => c.label_by === "ai_estimate").length, data.clips.length);
  const things = data.sample ? [] : await d3.json("local/things.json").catch(() => []); // optional: src/things.py writes it
  const checks = data.sample ? {} : await d3.json("local/checks.json").catch(() => ({})); // optional: src/clip_checks.py writes it
  return { ...data, model, things, checks, photos: await getPhotos };
}
