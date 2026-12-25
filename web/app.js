import * as maplibregl from "./lib/maplibre-gl.mjs";
const SEASONS = ["spring", "summer", "autumn", "winter"];
const VIEWS = { All: { center: [113, 34], zoom: 3, pitch: 0, bearing: 0 }, Japan: { center: [137.6, 37.2], zoom: 4.9, pitch: 42, bearing: -8 },
  "South Korea": { center: [128, 36], zoom: 6.2, pitch: 45, bearing: 0 }, China: { center: [106, 34], zoom: 3.6, pitch: 20, bearing: 0 } };
const MIN_CLIPS = 3;
const calm = matchMedia("(prefers-reduced-motion: reduce)"), narrow = matchMedia("(max-width: 820px)");

const state = { season: "spring", country: "All", budget: "All", scores: "model", place: null, route: [] };
let places = [], clips = [], things = [], checks = {}, photos = { places: {}, articles: {} }, fresh = [], old = {}, model, cellAt, cache = new Map(), byName, color;

// ---- scores ----
const matching = (name, season = state.season) => clips.filter(c =>
  c.destination === name && c.season === season && (state.budget === "All" || c.budget === state.budget));
// p is the score to show; lo and hi are the 90% range, which only the model has.
function score(name, season = state.season) {
  const key = name + "|" + season;
  if (!cache.has(key)) {
    const m = matching(name, season), n = m.length, i = cellAt.get(key), s = model.scores[state.budget];
    cache.set(key, state.scores === "model" ? { n, p: s.mean[i], lo: s.lo[i], hi: s.hi[i] }
      : { n, p: n >= MIN_CLIPS ? d3.mean(m, c => c.viable) : null });
  }
  return cache.get(key);
}
const draws = (name, season = state.season) => model.scores[state.budget].draws[cellAt.get(name + "|" + season)];
const range = s => `${Math.round(s.lo * 100)}–${pct(s.hi)}`;
const shown = () => places.filter(p => state.country === "All" || p.country === state.country || state.route.includes(p.destination));
const count = n => `${n} clip${n === 1 ? "" : "s"}`;
const describe = s => s.lo !== undefined ? `${pct(s.p)}, likely ${range(s)}, from ${s.n ? count(s.n) : "similar places only"}`
  : s.p === null ? (s.n ? `Only ${count(s.n)}, no score` : "No clips") : `${pct(s.p)} worked, ${count(s.n)}`;

const swatch = s => el("span", { class: "swatch" + (s.p === null ? " empty" : ""), style: s.p === null ? "" : `background:${color(s.p)}` });

// ---- photos ----
const article = t => photos.articles[(t || "").replace("~", "")];
const placePhoto = name => article(photos.places[name]);
const small = a => a?.file ? `photos/${a.file.replace(".jpg", ".small.jpg")}` : null;
const picture = (a, size, cls) => a?.file ? el("img", { class: cls, src: size === "small" ? small(a) : `photos/${a.file}`, alt: "", loading: "lazy" }) : el("span", { class: cls + " blank" });
const credit = a => a?.file ? el("a", { class: "credit", href: a.source, target: "_blank", rel: "noopener" }, `Photo: ${a.by}, ${a.license}`) : null;
// Only suggestions tied to one spot get a pin. "~" marks a photo of the wider area.
const spot = t => { const a = t.wiki && !t.wiki.startsWith("~") ? article(t.wiki) : null; return a?.lat != null ? [a.lon, a.lat] : null; };

// ---- map ----
let map, ready = false, tilted = true, active = null, touring = 0;
const pins = new Map(); // key -> { marker, node, label, kind, at }
const pad = () => narrow.matches ? { top: 20, right: 20, bottom: 20, left: 20 } : { top: 90, right: 450, bottom: 70, left: 40 };

// The free height data has a few impossible spikes, one of them in Lake Kawaguchi. A point far from all its surroundings
// takes their middle value. Tiles without one pass through untouched.
async function smoothHeights({ url }, { signal }) {
  const raw = await fetch(url.replace("height://", "https://"), { signal }).then(r => { if (!r.ok) throw new Error(`Terrain ${r.status}`); return r.arrayBuffer(); });
  const image = await createImageBitmap(new Blob([raw]), { colorSpaceConversion: "none" }), w = image.width, tile = new OffscreenCanvas(w, w), g = tile.getContext("2d", { willReadFrequently: true });
  g.drawImage(image, 0, 0);
  const pixels = g.getImageData(0, 0, w, w), d = pixels.data, h = new Float32Array(w * w), z = +url.split("/").at(-3), far = 100 + 4 * 32e6 / w / 2 ** z; // steeper than 45 degrees over four pixels
  for (let i = 0; i < h.length; i++) h[i] = d[i * 4] * 256 + d[i * 4 + 1] + d[i * 4 + 2] / 256;
  const at = (x, y) => h[Math.max(0, Math.min(w - 1, y)) * w + Math.max(0, Math.min(w - 1, x))];
  let fixed = 0;
  for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) {
    const near = [at(x - 4, y), at(x + 4, y), at(x, y - 4), at(x, y + 4)].sort((a, b) => a - b), mid = (near[1] + near[2]) / 2;
    if (Math.abs(at(x, y) - mid) > far) { d.set([mid >> 8, mid & 255, (mid % 1) * 256], (y * w + x) * 4); fixed++; }
  }
  if (!fixed) return { data: raw };
  g.putImageData(pixels, 0, 0);
  return { data: await (await tile.convertToBlob()).arrayBuffer() };
}
maplibregl.addProtocol("height", smoothHeights);

function startMap(world) {
  const land = topojson.feature(world, world.objects.countries);
  map = new maplibregl.Map({
    container: "map", attributionControl: false, maxPitch: 75, minZoom: 1.5, maxZoom: 14.5, dragRotate: true,
    pixelRatio: Math.min(devicePixelRatio || 1, 1.5), // sharper costs a lot more graphics work, and heat
    ...VIEWS[state.country], ...(state.place || calm.matches ? {} : { zoom: 2.2, pitch: 0, bearing: 0 }),
    style: {
      version: 8, projection: { type: "globe" },
      sources: {
        land: { type: "geojson", data: land },
        satellite: { type: "raster", tileSize: 256, maxzoom: 14, tiles: ["https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2020_3857/default/g/{z}/{y}/{x}.jpg"],
          attribution: '<a href="https://s2maps.eu" target="_blank" rel="noopener">Sentinel-2 cloudless</a> by EOX (contains modified Copernicus Sentinel data 2020)' },
        height: { type: "raster-dem", tileSize: 256, maxzoom: 12, encoding: "terrarium", tiles: ["height://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
          attribution: '<a href="https://github.com/tilezen/joerd/blob/master/docs/attribution.md" target="_blank" rel="noopener">Terrain Tiles</a>' },
        borders: { type: "geojson", data: topojson.mesh(world, world.objects.countries, (a, b) => a !== b) },
        prefectures: { type: "geojson", data: "lib/japan-prefectures.json" },
        route: { type: "geojson", data: { type: "FeatureCollection", features: [] } } },
      layers: [
        { id: "sea", type: "background", paint: { "background-color": "#0d2a3c" } },
        { id: "land", type: "fill", source: "land", paint: { "fill-color": "#50694f" } }, // what shows without internet
        { id: "satellite", type: "raster", source: "satellite", paint: { "raster-brightness-min": 0.07, "raster-brightness-max": 0.92, "raster-contrast": 0.06, "raster-fade-duration": 200 } },
        { id: "prefectures", type: "line", source: "prefectures", paint: { "line-color": "#e8ecff", "line-width": 0.9, "line-opacity": ["interpolate", ["linear"], ["zoom"], 3, 0, 4.5, 0.65, 9, 0.35, 11, 0] } }, // drawn too coarsely for close-ups
        { id: "borders", type: "line", source: "borders", paint: { "line-color": "#e8ecff", "line-width": 1.2, "line-opacity": 0.55 } },
        { id: "route-edge", type: "line", source: "route", layout: { "line-cap": "round" }, paint: { "line-color": "#0b1a24", "line-width": 7, "line-opacity": 0.55 } },
        { id: "route", type: "line", source: "route", layout: { "line-cap": "round" }, paint: { "line-color": "#ffffff", "line-width": 3 } }],
      terrain: { source: "height", exaggeration: 1.6 },
      sky: { "sky-color": "#1b2347", "horizon-color": "#5d6c9c", "fog-color": "#39446d", "sky-horizon-blend": 0.6, "horizon-fog-blend": 0.6, "fog-ground-blend": 0.75,
        "atmosphere-blend": ["interpolate", ["linear"], ["zoom"], 0, 1, 6, 1, 8, 0] },
    },
  });
  map.addControl(new maplibregl.AttributionControl({ compact: false }), "bottom-left");
  let failed = 0;
  map.on("error", e => { // one missing tile is normal; many means no connection
    console.warn(e.error?.message);
    if (e.sourceId === "satellite" && ++failed === 4) document.querySelector("#mapnote").textContent = "Satellite images aren't loading. Showing a plain map.";
  });
  map.on("move", arrange);
  map.on("resize", arrange);
  map.on("zoom", () => map.getContainer().classList.toggle("low", map.getZoom() > 7)); // haze, not space, behind the horizon
  for (const type of ["dragstart", "wheel", "touchstart"]) map.on(type, () => { touring++; }); // touching the map stops the tour
  map.once("load", () => {
    ready = true;
    drawRoute(); drawPins();
    state.place ? flyToPlace(state.place) : fly(home(), 2600);
  });
}

const home = () => { const v = VIEWS[state.country]; return narrow.matches ? { ...v, zoom: v.zoom - 1.2 } : v; }; // a phone needs to stand further back
function fly(to, duration = 1700) {
  if (!map) return Promise.resolve();
  const view = { padding: pad(), ...to };
  if (!tilted) Object.assign(view, { pitch: 0, bearing: 0 });
  if (calm.matches || document.hidden) { map.jumpTo(view); return Promise.resolve(); }
  return new Promise(done => { map.flyTo({ ...view, duration, essential: true }); map.once("moveend", done); });
}
const FACING = { "Mount Fuji": { center: [138.765, 35.455], zoom: 11, pitch: 74, bearing: 212 } }; // from the lakes, looking at the mountain
const thingsNow = name => things.filter(t => t.place === name && t.season === state.season);
function flyToPlace(name, duration) {
  const p = byName.get(name), at = thingsNow(name).map(spot).filter(Boolean);
  const tilt = FACING[name] || { pitch: 58, bearing: -18 };
  if (at.length < 2 || !map) return fly({ center: at[0] || [p.lon, p.lat], zoom: at.length ? 11.5 : 8.6, ...tilt }, duration);
  if (tilt.center) return fly(tilt, duration);
  const box = at.reduce((b, c) => b.extend(c), new maplibregl.LngLatBounds(at[0], at[0]));
  const c = map.cameraForBounds(box, { maxZoom: 12.6, padding: 40 });
  return fly({ center: c.center, zoom: Math.max(5.6, c.zoom - 0.8), ...tilt }, duration);
}
function show(t) {
  active = active === t.id ? null : t.id;
  document.querySelectorAll(".thing").forEach(n => n.classList.toggle("on", n.dataset.id === active));
  drawPins();
  if (active) fly({ center: spot(t), zoom: 13.2, pitch: 66, bearing: FACING[t.place]?.bearing ?? 25 });
  else flyToPlace(t.place);
  if (narrow.matches) document.querySelector("#map").scrollIntoView({ block: "start", behavior: calm.matches ? "auto" : "smooth" });
}

function pin(key, kind, at, name, image, onclick) {
  let p = pins.get(key);
  if (!p) {
    const face = el("span", { class: "face" }), text = el("span", { class: "label" });
    const node = el("button", { type: "button", class: `pin ${kind}`, on: onclick }, face, text);
    if (image) face.style.backgroundImage = `url("${image}")`;
    p = { node, face, text, kind, name, at, marker: new maplibregl.Marker({ element: node, anchor: "center", opacityWhenCovered: "0" }).setLngLat(at).addTo(map) };
    pins.set(key, p);
  }
  return p;
}
function drawPins() {
  if (!ready) return;
  const keep = new Set();
  for (const p of shown()) {
    const name = p.destination, key = "place|" + name, s = score(name), stop = state.route.indexOf(name);
    const m = pin(key, "place", [p.lon, p.lat], name, null, () => select(name));
    keep.add(key);
    m.node.style.setProperty("--ring", s.p === null ? "#ffffff" : color(s.p));
    m.node.classList.toggle("on", name === state.place);
    m.node.classList.toggle("routed", stop >= 0);
    m.node.setAttribute("aria-label", `${name}, ${state.season}: ${describe(s)}${stop >= 0 ? `, stop ${stop + 1}` : ""}`);
    m.face.textContent = stop >= 0 ? stop + 1 : "";
    m.text.replaceChildren(name, s.p === null ? "" : el("b", {}, pct(s.p)));
    m.rank = (name === state.place ? 1000 : 0) + (stop >= 0 ? 500 : 0) + (p.region_tier === "major_hub" ? 100 : 0) + s.n;
    m.hide = !!state.place && name === state.place && thingsNow(name).some(spot);
  }
  if (state.place) for (const t of things.filter(t => t.place === state.place && spot(t) && (t.season === state.season || t.id === active))) {
    const m = pin("thing|" + t.id, "spot", spot(t), t.name, small(article(t.wiki)), () => show(t));
    keep.add("thing|" + t.id);
    m.text.replaceChildren(t.name.split(",")[0]);
    m.node.setAttribute("aria-label", t.name);
    m.node.classList.toggle("on", t.id === active);
    m.rank = t.id === active ? 5000 : 2000;
  }
  for (const [key, m] of pins) if (!keep.has(key)) { m.marker.remove(); pins.delete(key); }
  arrange();
}
// Nudge pins that overlap, then give labels to the most important ones that fit.
function arrange() {
  if (!ready) return;
  const all = [...pins.values()];
  for (const m of all) m.node.classList.toggle("gone", !!m.hide);
  const dots = all.filter(m => !m.hide).map(m => { const { x, y } = map.project(m.at); return { m, x, y, x0: x, y0: y, r: m.kind === "spot" ? 18 : m.node.classList.contains("routed") ? 15 : 11 }; });
  for (let k = 0; k < 24; k++) for (let i = 0; i < dots.length; i++) for (let j = 0; j < i; j++) {
    const a = dots[i], b = dots[j], dx = a.x - b.x || 0.1, dy = a.y - b.y || 0.1, d = Math.hypot(dx, dy), gap = a.r + b.r + 2 - d;
    if (gap > 0) { const mx = dx / d * gap / 2, my = dy / d * gap / 2; a.x += mx; a.y += my; b.x -= mx; b.y -= my; }
  }
  const edge = map.getContainer().clientWidth - (narrow.matches ? 0 : document.querySelector("aside").offsetWidth + 16);
  const taken = dots.map(d => [d.x - d.r, d.y - d.r, d.x + d.r, d.y + d.r]), hits = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];
  for (const d of dots.sort((a, b) => b.m.rank - a.m.rank)) {
    d.m.marker.setOffset([d.x - d.x0, d.y - d.y0]);
    const w = d.m.text.textContent.length * 7.4 + 22;
    let side = "";
    for (const s of ["right", "left"]) {
      const x = s === "right" ? d.x + d.r + 4 : d.x - d.r - 4 - w, b = [x, d.y - 12, x + w, d.y + 12];
      if (x > 0 && x + w < edge && !taken.some(t => hits(b, t))) { side = s; taken.push(b); break; }
    }
    d.m.node.dataset.side = side;
  }
}

function drawRoute() {
  if (!ready) return;
  const at = n => { const p = byName.get(n); return [p.lon, p.lat]; };
  const features = d3.pairs(state.route).map(([a, b]) => {
    const [p, q] = [at(a), at(b)], dx = q[0] - p[0], dy = q[1] - p[1], c = [(p[0] + q[0]) / 2 - dy * 0.18, (p[1] + q[1]) / 2 + dx * 0.18];
    const coordinates = d3.range(0, 1.0001, 1 / 40).map(t => [0, 1].map(i => (1 - t) ** 2 * p[i] + 2 * t * (1 - t) * c[i] + t * t * q[i]));
    return { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates } };
  });
  map.getSource("route").setData({ type: "FeatureCollection", features });
}
async function tour() {
  const mine = ++touring;
  for (const name of [...state.route]) {
    const p = byName.get(name);
    await fly({ center: [p.lon, p.lat], zoom: 9.4, pitch: 62, bearing: -20 }, 3200);
    await new Promise(r => setTimeout(r, 1100));
    if (touring !== mine) return;
  }
  fly(home());
}

// ---- side panel ----
function toggleStop(name) {
  const i = state.route.indexOf(name);
  i < 0 ? state.route.push(name) : state.route.splice(i, 1);
  render();
}
function move(i, by) {
  const r = state.route;
  [r[i], r[i + by]] = [r[i + by], r[i]];
  render();
}
const km = (a, b) => d3.geoDistance([byName.get(a).lon, byName.get(a).lat], [byName.get(b).lon, byName.get(b).lat]) * 6371;

function renderRoute() {
  document.querySelector("#route").hidden = !state.route.length;
  const out = [el("div", { class: "title" }, el("h2", {}, "Your route"),
    state.route.length ? el("button", { class: "small", on: () => { state.route = []; render(); } }, "Clear") : null)];
  if (state.place) { // keep it short, so the place itself stays in view
    out.push(el("p", {}, state.route.join(" → ")), state.route.length > 1 && map ? el("button", { class: "small", on: tour }, "Fly the route") : "");
    document.querySelector("#route").replaceChildren(...out);
    return;
  }
  const list = el("ol");
  state.route.forEach((name, i) => {
    const s = score(name);
    if (i) list.append(el("li", { class: "leg-km muted num" }, `↓ ${d3.format(",.0f")(km(state.route[i - 1], name))} km`));
    list.append(el("li", { class: "row" }, el("span", { class: "num" }, `${i + 1}.`), swatch(s),
      el("button", { class: "name", on: () => select(name) }, name),
      el("span", { class: "num muted" }, s.p === null ? "no score" : pct(s.p)),
      el("button", { class: "small", "aria-label": `Move ${name} earlier`, disabled: i === 0, on: () => move(i, -1) }, "↑"),
      el("button", { class: "small", "aria-label": `Move ${name} later`, disabled: i === state.route.length - 1, on: () => move(i, 1) }, "↓"),
      el("button", { class: "small", "aria-label": `Remove ${name}`, on: () => toggleStop(name) }, "×")));
  });
  out.push(list);
  const finish = () => { location.href = "trip.html#" + new URLSearchParams({ season: state.season, budget: state.budget, route: state.route.join("|") }); };
  if (state.route.length) out.push(el("div", { class: "answers", style: "margin-top:12px" }, el("button", { class: "primary", on: finish }, "Finish my trip"),
    state.route.length > 1 && map ? el("button", { on: tour }, "Fly the route") : null));
  if (state.route.length > 1) out.push(el("p", { class: "muted" },
    `${d3.format(",.0f")(d3.sum(d3.pairs(state.route), ([a, b]) => km(a, b)))} km in total, in straight lines. Real travel is longer.`));
  if (state.route.length && state.scores === "model") out.push(...routeOdds());
  document.querySelector("#route").replaceChildren(...out);
}

// Monte Carlo: play the whole route thousands of times. Each run takes one joint draw of every stop's chance, then flips
// a coin per stop, so both kinds of uncertainty (what the chance is, and luck) end up in the bars.
function simulate(season, runs = 4000) {
  const d = state.route.map(n => draws(n, season)), random = d3.randomLcg(0.42), tally = new Array(d.length + 1).fill(0);
  for (let i = 0; i < runs; i++) tally[d.reduce((k, stop) => k + (random() * 100 < stop[i % stop.length]), 0)]++;
  return tally.map(t => t / runs);
}
function routeOdds() {
  const n = state.route.length, odds = simulate(state.season), top = d3.max(odds);
  const expected = SEASONS.map(season => {
    const d = state.route.map(name => draws(name, season));
    return { season, totals: d[0].map((_, i) => d3.sum(d, stop => stop[i]) / 100) };
  });
  const best = d3.greatest(expected, e => d3.mean(e.totals));
  const wins = d3.mean(best.totals, (t, i) => +expected.every(e => e === best || e.totals[i] <= t));
  return [el("h3", {}, "If you made this trip 4,000 times"),
    el("div", { class: "odds", role: "img", "aria-label": odds.map((o, k) => `${k} stops work: ${pct(o)}`).join(", ") },
      ...odds.map((o, k) => el("div", {}, el("span", { class: "num" }, o < 0.005 ? "<1%" : pct(o)),
        el("i", { style: `height:${Math.max(2, o / top * 56)}px` }), el("span", { class: "num muted" }, String(k))))),
    el("p", { class: "muted" }, `Number of stops that work out, of ${n}.`),
    el("p", {}, `Best season for this route: ${best.season}, with ${d3.format(".1f")(d3.mean(best.totals))} of ${n} stops expected to work. `
      + `It beats the other seasons in ${pct(wins)} of simulations.`),
    best.season === state.season ? null : el("button", { on: () => set({ season: best.season }) }, `Switch to ${best.season}`)].filter(Boolean);
}

function renderList() {
  const rows = shown().filter(p => state.country === "All" || p.country === state.country)
    .map(p => ({ name: p.destination, s: score(p.destination) }))
    .sort((a, b) => (b.s.p ?? -1) - (a.s.p ?? -1) || b.s.n - a.s.n);
  const list = el("ol", { class: "cards" });
  for (const { name, s } of rows) {
    const inRoute = state.route.includes(name);
    list.append(el("li", {}, el("button", { class: "photo", on: () => select(name), "aria-label": `${name}: ${describe(s)}` },
      picture(placePhoto(name), "small", "cover"),
      s.p === null ? null : el("strong", { class: "chance num", style: `--ring:${color(s.p)}` }, pct(s.p)),
      el("span", { class: "name" }, name),
      el("span", { class: "sub num" }, s.p === null ? describe(s) : s.lo === undefined ? count(s.n) : `${range(s)} · ${s.n ? count(s.n) : "no clips"}`)),
      el("button", { class: "add", "aria-label": `${inRoute ? "Remove" : "Add"} ${name} ${inRoute ? "from" : "to"} route`,
        "aria-pressed": inRoute, on: () => toggleStop(name) }, inRoute ? "✓" : "+")));
  }
  return [el("h2", { class: "big" }, `${state.country === "All" ? "East Asia" : state.country} in ${state.season}`),
    state.scores === "model" ? leader(rows) : null,
    el("p", { class: "muted" }, state.scores === "model" ? "Estimated chance a trip works, with its 90% range. Press + to plan a route." : "Share of clips where the trip worked, highest first."),
    list].filter(Boolean);
}

function leader(rows) {
  const d = rows.map(r => draws(r.name)), first = d3.mean(d[0], (v, i) => +d.every(o => o[i] <= v));
  return el("p", {}, `${rows[0].name} has the highest estimate${first > 0.5 ? " and comes out on top in" : ", but it comes out on top in only"} ${pct(first)} of simulations.`);
}

// ---- live conditions ----
const liveSeen = new Map(); // place -> { at, data }; asked again after 10 minutes
async function fillNow() {
  const box = document.querySelector("#detail .now");
  if (!box) return;
  const name = box.dataset.place, hit = liveSeen.get(name);
  let d = hit && Date.now() - hit.at < 6e5 ? hit.data : null;
  if (!d) {
    box.replaceChildren(el("p", { class: "muted" }, "Checking current conditions"));
    try { d = await api("live?place=" + encodeURIComponent(name)); } catch { box.replaceChildren(); return; } // plain static site
    liveSeen.set(name, { at: Date.now(), data: d });
  }
  const now = document.querySelector("#detail .now");
  if (now?.dataset.place !== name) return;
  const { weather: w, warnings: a, money: m } = d, time = iso => new Date(iso).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const serious = a.ok ? a.items.filter(i => i.level > 1) : [], minor = a.ok ? a.items.filter(i => i.level === 1) : [];
  now.replaceChildren(el("h3", {}, "Right now"),
    ...serious.map(i => el("p", { class: "alert" }, i.text + (a.wide ? " in the wider area" : ""))),
    el("p", {}, w.ok ? `${w.now}°C, ${w.sky.toLowerCase()}. Next 7 days: ${Math.min(...w.days.map(x => x.low))} to ${Math.max(...w.days.map(x => x.high))}°C, `
      + `${w.days.filter(x => x.rain_mm || x.snow_cm).length} wet or snowy.` : `Couldn't check the weather. ${w.why}`),
    el("p", {}, !a.ok ? `Couldn't check warnings. ${a.why}` : !a.items.length ? "No official weather warnings." : minor.length
      ? `Advisories${a.wide ? " in the wider area" : ""}: ${minor.map(i => i.text.replace(" advisory", "").toLowerCase()).join(", ")}.` : ""),
    el("p", {}, m.ok ? `${m.text} (${m.date} rate).` : `Couldn't check the exchange rate. ${m.why}`),
    el("p", { class: "muted" }, w.ok ? `Checked ${time(w.checked)}. ` : "", el("a", { href: "https://open-meteo.com/", target: "_blank", rel: "noopener" }, "Open-Meteo"),
      ...d.official.flatMap(o => [" · ", el("a", { href: o.href, target: "_blank", rel: "noopener" }, o.text)])));
}

// ---- things to do ----
const KINDS = { see: "See", outdoors: "Outdoors", eat: "Eat", onsen: "Hot spring", shop: "Shop", event: "Event", "day trip": "Day trip" };
const CHECKED = { confirmed: "Confirmed", partly: "Partly confirmed", outdated: "Outdated or wrong", unverified: "Couldn't verify" };
const checked = c => c && el("div", { class: `fact ${c.status}` },
  c.claim ? el("p", {}, `Claim: ${c.claim}.`) : null,
  el("p", {}, el("b", {}, CHECKED[c.status]), ` ${c.note}`),
  el("div", { class: "muted" }, /^https:\/\//.test(c.link) ? el("a", { href: c.link, target: "_blank", rel: "noopener" }, c.source === "official" ? "Official page" : "Travel guide") : "No source found",
    ` · Checked ${new Date(c.checked + "T12:00").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}`,
    Date.now() - new Date(c.checked) > 180 * 864e5 ? ", which is over 6 months ago" : ""));
const thing = t => el("div", { class: "thing" + (t.id === active ? " on" : ""), "data-id": t.id },
  t.wiki && article(t.wiki)?.file ? el("figure", {}, picture(article(t.wiki), "small", "cover")) : null,
  el("div", {},
    el("span", { class: "kind" }, KINDS[t.kind]),
    el("h4", {}, t.name),
    el("p", {}, t.tip),
    checked(t.check),
    map && spot(t) ? el("button", { class: "small", on: () => show(t) }, "Show on map") : null,
    el("details", {}, el("summary", {}, `${t.basis === "did" ? "They did this" : "They suggest this"}: ${t.channel}`),
      el("blockquote", {}, t.quote),
      el("div", { class: "muted" }, [t.title, t.date, t.sponsored ? "sponsored or invited" : null].filter(Boolean).join(" · ")),
      /^https?:\/\//.test(t.link) ? el("a", { href: t.link, target: "_blank", rel: "noopener" }, "Open the source") : null,
      t.wiki && article(t.wiki)?.file ? el("div", { class: "muted" }, `Picture shows ${t.wiki.replace("~", "")}. `, credit(article(t.wiki))) : null)));
function renderThings(name) {
  const all = things.filter(t => t.place === name), now = all.filter(t => t.season === state.season);
  if (!all.length) return things.length ? [el("h3", {}, "Things to do"), el("p", { class: "muted" }, "Nothing in your videos and podcasts yet.")] : [];
  const out = [el("h3", {}, `Things to do in ${state.season} (${now.length})`)];
  if (!now.length) out.push(el("p", { class: "muted" }, `Nothing for ${state.season} yet. See the other seasons below.`));
  out.push(...now.slice(0, 5).map(thing));
  if (now.length > 5) out.push(el("details", {}, el("summary", {}, `Show ${now.length - 5} more`), ...now.slice(5).map(thing)));
  for (const s of SEASONS.filter(s => s !== state.season)) {
    const rest = all.filter(t => t.season === s);
    if (rest.length) out.push(el("details", {}, el("summary", {}, `In ${s} (${rest.length})`), ...rest.map(thing)));
  }
  out.push(el("p", { class: "muted" }, "Picked by an AI from what speakers said, then looked up online by an AI. Check opening times and dates before you go."));
  return out;
}

function renderPlace(name) {
  const p = byName.get(name), inRoute = state.route.includes(name), found = matching(name);
  const out = [el("div", { class: "hero" }, picture(placePhoto(name), "full", "cover"),
    el("button", { class: "back", on: () => select(null) }, "← All places"),
    el("div", {}, el("h2", { class: "big" }, name), el("span", {}, `${p.country}, ${label(p.region_tier)}`))), credit(placePhoto(name))].filter(Boolean);
  out.push(el("div", { class: "seasons" }, ...SEASONS.map(season => {
    const s = score(name, season);
    const track = s.p === null ? null : [
      s.lo === undefined ? null : el("i", { style: `left:${s.lo * 100}%;width:${(s.hi - s.lo) * 100}%` }),
      el("b", { style: `left:${s.p * 100}%;background:${color(s.p)}` })].filter(Boolean);
    return el("button", { "aria-pressed": season === state.season, "aria-label": `${season}: ${describe(s)}`, on: () => set({ season }) },
      el("span", {}, season), el("span", { class: "track" }, ...(track || [])),
      el("strong", { class: "num" }, s.p === null ? "–" : pct(s.p)), el("span", { class: "num muted" }, count(s.n)));
  })));
  out.push(el("div", { class: "now", "data-place": name }));
  if (state.scores === "model") out.push(el("p", { class: "muted" }, "Dot: best estimate. Bar: 90% range."));
  out.push(el("button", { class: inRoute ? "" : "primary", on: () => toggleStop(name) }, inRoute ? "Remove from route" : "Add to route"));
  out.push(...renderThings(name));
  const extra = fresh.filter(c => c.destination === name && (!c.season || c.season === state.season));
  if (!found.length && !extra.length) out.push(el("p", { class: "muted" }, "No clips for this season and budget."));
  if (extra.length) out.push(el("h3", {}, `From your links, not in the scores (${extra.length})`), ...extra.map(c => el("div", { class: "quote" },
    el("blockquote", {}, c.quote_text), el("div", { class: "muted" }, `${c.channel_or_pub} · ${c.publish_date || "no date"} · ${c.season || "season unknown"} · ${c.status}`), ageNote(c.outdated),
    /^https?:\/\//.test(c.clip_link) ? el("a", { href: c.clip_link, target: "_blank", rel: "noopener" }, "Open the source") : null)));
  for (const [title, test] of [["It worked", v => v > 0.5], ["It didn't", v => v < 0.5], ["Sources disagree", v => v === 0.5]]) {
    const group = found.filter(c => test(c.viable));
    if (!group.length) continue;
    out.push(el("h3", {}, `${title} (${group.length})`), ...group.map(c => el("div", { class: "quote" },
      el("blockquote", {}, c.quote_text),
      el("div", { class: "muted" }, [c.channel_or_pub, c.budget === "mid" ? "mid-range" : c.budget, ...c.friction_tags.map(label), c.sponsored ? "sponsored" : null, c.publish_date].filter(Boolean).join(" · ")), ageNote(old[c.clip_id]), ...(checks[c.clip_id] || []).map(checked),
      /^https?:\/\//.test(c.clip_link || "") ? el("a", { href: c.clip_link, target: "_blank", rel: "noopener" }, "Open the source") : null)));
  }
  return out;
}

// ---- state ----
function select(name) {
  const from = state.place;
  state.place = name; active = null; touring++;
  render();
  document.querySelector("aside").scrollTop = 0;
  if (name) flyToPlace(name);
  else if (from) fly(home());
}
function set(change) {
  Object.assign(state, change);
  if (change.country) {
    if (state.place && change.country !== "All" && byName.get(state.place).country !== change.country) state.place = null;
    fly(home());
  }
  render();
  if (change.season && state.place) { active = null; drawPins(); flyToPlace(state.place, 1100); }
}
function render() {
  cache = new Map();
  document.documentElement.dataset.season = state.season; // sets the accent color
  document.querySelectorAll("#season button").forEach(b => b.setAttribute("aria-pressed", b.textContent === state.season));
  document.querySelector("#country").value = state.country;
  document.querySelector("#budget").value = state.budget;
  renderRoute();
  document.querySelector("#detail").replaceChildren(...(state.place ? renderPlace(state.place) : renderList()));
  fillNow();
  drawPins(); drawRoute();
  document.querySelectorAll("#scores button").forEach(b => b.setAttribute("aria-pressed", b.dataset.value === state.scores));
  // Kept in the address, so a reload or a copied link restores the plan.
  const q = new URLSearchParams({ season: state.season, country: state.country, budget: state.budget, scores: state.scores });
  if (state.place) q.set("place", state.place);
  if (state.route.length) q.set("route", state.route.join("|"));
  history.replaceState(null, "", "#" + q);
}
function restore() {
  const q = new URLSearchParams(location.hash.slice(1)), pick = (k, ok) => { if (ok.includes(q.get(k))) state[k] = q.get(k); };
  pick("season", SEASONS); pick("country", [...document.querySelector("#country").options].map(o => o.value)); pick("scores", ["model", "raw"]); pick("budget", ["All", "budget", "mid", "splurge"]);
  state.route = [...new Set((q.get("route") || "").split("|"))].filter(n => byName.has(n));
  if (byName.has(q.get("place"))) state.place = q.get("place");
}
// Full color at 25% and 75%, as the legend says: nearly every score sits between, and looked white on a 0 to 100 scale.
const theme = () => { color = d3.scaleLinear([0.25, 0.5, 0.75], [css("--low"), css("--mid"), css("--high")]).interpolate(d3.interpolateLab).clamp(true); };

async function start() {
  const [data, world] = await Promise.all([loadData(), d3.json("lib/countries-50m.json")]);
  ({ places, clips, model, things, checks, photos } = data);
  cellAt = new Map(model.cells.map((c, i) => [`${c.destination}|${c.season}`, i]));
  byName = new Map(places.map(p => [p.destination, p]));
  document.querySelector("#season").append(...SEASONS.map(season => el("button", { type: "button", on: () => set({ season }) }, season)));
  document.querySelector("#scores").append(...[["model", "Model"], ["raw", "Plain average"]].map(([value, text]) =>
    el("button", { type: "button", "data-value": value, on: () => set({ scores: value }) }, text)));
  const covers = ["All", ...new Set(places.map(p => p.country))];
  if (covers.length === 2) { covers.shift(); state.country = covers[0]; document.querySelector("#countrybox").hidden = true; } // one country: no point offering "All"
  for (const [id, options] of [["country", covers], ["budget", ["All", "budget", "mid", "splurge"]]]) {
    const s = document.querySelector("#" + id);
    s.append(...options.map(o => el("option", { value: o }, o[0].toUpperCase() + o.slice(1))));
    s.addEventListener("change", () => set({ [id]: s.value }));
  }
  document.querySelector("#in").onclick = () => map?.zoomIn();
  document.querySelector("#out").onclick = () => map?.zoomOut();
  document.querySelector("#tilt").onclick = e => {
    tilted = !tilted; e.target.setAttribute("aria-pressed", tilted);
    map?.easeTo({ pitch: tilted ? 55 : 0, bearing: tilted ? -15 : 0, duration: calm.matches ? 0 : 700 });
  };
  document.querySelector("#reset").onclick = () => fly(home());
  restore(); theme();
  addEventListener("themechange", () => { theme(); render(); });
  try { startMap(world); } catch (err) { // no 3D graphics: the panel still does everything else
    console.error(err); map = null;
    document.querySelector("#mapnote").textContent = "This browser can't draw the 3D map. Use the list instead.";
  }
  render();
  api("evidence").then(d => { fresh = d.clips; old = d.outdated; render(); }).catch(() => {}); // only with the local server
}
start().catch(err => {
  console.error(err);
  document.querySelector("#detail").replaceChildren(el("p", {}, "The map data didn't load. Start the site with the command in web/README.md."));
});
