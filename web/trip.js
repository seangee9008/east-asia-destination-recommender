"use strict";
const $ = id => document.getElementById(id), SEASONS = ["spring", "summer", "autumn", "winter"];
const yen = n => "¥" + d3.format(",")(Math.round(n)), short = n => n >= 1e4 ? `¥${d3.format(",.0f")(n / 1e3)}K` : yen(n);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`, cap = s => s[0].toUpperCase() + s.slice(1);
const LEVELS = { budget: "Budget", mid: "Mid-range", splurge: "Splurge" };
let data, places = [], draft, R, timer;

const iso = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const seasonOf = text => SEASONS[Math.floor(((+text.slice(5, 7) + 9) % 12) / 3)];
const plus = (text, n) => { const d = new Date(text + "T12:00"); d.setDate(d.getDate() + n); return iso(d); };
const away = (href, text, cls) => /^https:\/\//.test(href || "") ? el("a", { href, target: "_blank", rel: "noopener", class: cls }, text) : null;
const photo = title => { const a = data.photos.articles[(title || "").replace("~", "")]; return a?.file ? a : null; };
const placePhoto = name => photo(data.photos.places[name]);
const credit = a => a ? el("a", { class: "credit", href: a.source, target: "_blank", rel: "noopener" }, `Photo: ${a.by}, ${a.license}`) : null;

// ---- the form ----
// The first day at least two weeks away that falls in the season chosen on the map.
function firstDay(season) {
  let d = plus(iso(new Date()), 14);
  while (SEASONS.includes(season) && seasonOf(d) !== season) d = plus(d, 1);
  return d;
}
const choices = (place, start) => data.things.filter(t => t.place === place && t.season === seasonOf(start));
const newStop = place => ({ place, nights: 3, picks: null }); // null: not chosen yet, so suggest the first three
function startOf(i) { return plus(draft.start, d3.sum(draft.stops.slice(0, i), s => s.nights)); }

function drawForm(problem) {
  const names = places.map(p => p.destination), form = $("plan");
  const redraw = () => drawForm();
  const field = (text, input) => el("label", {}, text, input);
  const pickList = (options, value, on) => { const s = el("select", {}, ...options.map(([v, t]) => el("option", { value: v, selected: v === value }, t))); s.onchange = () => on(s.value); return s; };
  const number = (value, max, on) => { const i = el("input", { type: "number", min: 1, max, value, required: true }); i.onchange = () => on(Math.max(1, Math.min(max, Math.round(+i.value) || 1))); return i; };
  const start = el("input", { type: "date", value: draft.start, min: iso(new Date()), required: true });
  start.onchange = () => { if (start.value) { draft.start = start.value; draft.stops.forEach(s => { s.picks = null; }); redraw(); } };
  form.replaceChildren(
    el("div", { class: "trip-fields" }, field("Start date", start), field("Travelers", number(draft.people, 12, v => { draft.people = v; })),
      field("Budget", pickList(Object.entries(LEVELS), draft.level, v => { draft.level = v; }))),
    el("ol", { class: "trip-form" }, ...draft.stops.map((s, i) => {
      const begin = startOf(i), list = choices(s.place, begin);
      s.picks = (s.picks ?? list.slice(0, 3).map(t => t.id)).filter(id => list.some(t => t.id === id));
      return el("li", { class: "card" },
        el("div", { class: "trip-stop-head" }, el("span", { class: "trip-number" }, String(i + 1)),
          field("Stop", pickList(names.map(n => [n, n]), s.place, v => { draft.stops[i] = { ...newStop(v), nights: s.nights }; redraw(); })),
          field("Nights", number(s.nights, 30, v => { s.nights = v; redraw(); })),
          draft.stops.length > 1 ? el("button", { type: "button", class: "small", "aria-label": `Remove ${s.place}`, on: () => { draft.stops.splice(i, 1); redraw(); } }, "Remove") : null),
        list.length ? el("details", { open: s.open }, el("summary", { on: () => { s.open = !s.open; } }, `Things to do in ${seasonOf(begin)}: ${s.picks.length} of ${list.length} chosen`),
          el("div", { class: "trip-picks" }, ...list.map(t => {
            const box = el("input", { type: "checkbox", checked: s.picks.includes(t.id) });
            box.onchange = () => {
              if (box.checked && s.picks.length >= 12) { box.checked = false; return; }
              s.picks = box.checked ? [...s.picks, t.id] : s.picks.filter(x => x !== t.id);
              box.closest("details").firstChild.textContent = `Things to do in ${seasonOf(begin)}: ${s.picks.length} of ${list.length} chosen`;
            };
            return el("label", {}, box, el("span", {}, el("strong", {}, t.name), " ", el("span", { class: "muted" }, t.tip)));
          }))) : el("p", { class: "muted" }, `Your clips have no suggestions for ${s.place} in ${seasonOf(begin)}. Claude can look for some later.`));
    })),
    el("div", { class: "player" },
      draft.stops.length < 8 ? el("button", { type: "button", on: () => { draft.stops.push(newStop(names.find(n => !draft.stops.some(s => s.place === n)) || names[0])); redraw(); } }, "Add a stop") : null,
      el("button", { class: "primary" }, "Make my trip plan")),
    el("p", { role: "alert" }, problem || ""),
    el("div", { id: "saved" }));
  form.hidden = false; $("report").hidden = true;
  api("trips").then(({ trips }) => { if (trips.length && $("saved")) $("saved").replaceChildren(el("h3", {}, "Your last plans"), el("ul", {}, ...trips.map(t =>
    el("li", {}, el("a", { href: "#id=" + t.id }, t.name), el("span", { class: "muted" }, ` from ${t.start}${t.checked ? ", prices looked up" : ""}`))))); }).catch(() => {});
}
$("plan").addEventListener("submit", async e => {
  e.preventDefault();
  const button = e.submitter; if (button) { button.disabled = true; button.textContent = "Checking the weather"; }
  try {
    const { id } = await api("trip", { start: draft.start, people: draft.people, level: draft.level, stops: draft.stops.map(({ place, nights, picks }) => ({ place, nights, picks })) });
    location.hash = "id=" + id;
  } catch (err) { drawForm(err.message); }
});

// ---- charts: one color each, because each shows a single thing ----
const float = $("float");
function tip(node, lines) {
  node.addEventListener("pointermove", e => {
    float.replaceChildren(el("strong", {}, lines[0]), ...lines.slice(1).flatMap(t => [el("br"), t]));
    float.hidden = false;
    float.style.left = Math.min(e.clientX + 14, innerWidth - float.offsetWidth - 8) + "px"; float.style.top = Math.min(e.clientY + 14, innerHeight - float.offsetHeight - 8) + "px";
  });
  node.addEventListener("pointerleave", () => { float.hidden = true; });
  return node;
}
// Bars that run from low to high on a shared scale. `note` is printed at the right.
function rangeBars(rows, format, zero = true) {
  const top = d3.max(rows, r => r.high), x = d3.scaleLinear([zero ? 0 : Math.min(0, d3.min(rows, r => r.low)), top], [0, 100]).nice(4), at = v => `${x(v)}%`;
  return el("div", { class: "trip-chart" }, ...rows.map(r => tip(el("div", { class: "trip-row" }, el("span", {}, r.name),
    el("span", { class: "trip-plot" }, ...x.ticks(4).map(t => el("i", { class: "trip-grid", style: `left:${at(t)}` })),
      el("i", { class: "trip-bar" + (r.faint ? " faint" : ""), style: `left:${at(r.low)};width:max(6px, ${x(r.high) - x(r.low)}%)` })),
    el("span", { class: "num trip-note" }, r.note)), r.tip)),
  el("div", { class: "trip-row trip-axis", "aria-hidden": "true" }, el("span"), el("span", { class: "trip-plot" }, ...x.ticks(4).map(t => el("span", { style: `left:${at(t)}` }, format(t)))), el("span")));
}
function columns(rows, note) {
  const top = d3.max(rows, r => r.v) || 1;
  return el("div", { class: "odds trip-columns", role: "img", "aria-label": rows.map(r => `${r.name}: ${note(r.v)}`).join(", ") }, ...rows.map(r =>
    tip(el("div", {}, el("span", { class: "num" }, note(r.v)), el("i", { style: `height:${Math.max(2, r.v / top * 90)}px` }), el("span", { class: "num muted" }, r.name)), [r.name, note(r.v)])));
}

// ---- the report ----
const SELLER = { official: "the attraction's official site, going by Wikidata", government: "a Japanese government site", reseller: "a reseller, not the official seller", other: "not confirmed as an official site" };
const BADGE = { confirmed: ["ok", "Confirmed on the page"], amount: ["half", "Price is on the page, but check what it covers"], unverified: ["no", "Couldn't verify"] };
const site = url => { try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return ""; } };
function proof(c, ok) {
  if (!BADGE[c.status]) return null;
  const [cls, usual] = BADGE[c.status], text = (c.status === "confirmed" && ok) || usual;
  return el("div", { class: "trip-proof " + cls }, el("strong", {}, text), c.status === "unverified" ? ` ${c.why || ""}` : null,
    c.quote ? el("details", {}, el("summary", {}, `See the wording on ${site(c.url)}`), el("blockquote", {}, c.quote), away(c.url, "Open the page"), el("span", { class: "muted" }, ` ${cap(SELLER[c.seller] || SELLER.other)}. Checked ${c.checked}.`)) : null,
    c.seller === "reseller" && c.status !== "unverified" ? el("div", { class: "aged" }, "This is a reseller. Look for the official site before you pay.") : null);
}
const price = p => p === null || p === undefined ? null : p === 0 ? "Free" : `${yen(p)} each`;
function weatherLine(w) {
  if (w.kind === "none") return "Couldn't get the weather.";
  const body = `${w.low} to ${w.high}°C, ${plural(w.wet_days, "wet day")} of ${w.days}`;
  return w.kind === "forecast" ? `Forecast: ${body}.` : `Usually ${body} in ${w.month}. A real forecast appears here a week before.`;
}

function pickCard(p) {
  const status = { closed: "Claude reports it's closed", closed_on_dates: "Claude reports it's closed on some dates" }[p.open], book = { required: "Claude says booking ahead is required", advised: "Claude suggests booking ahead" }[p.booking];
  return el("li", {}, el("div", { class: "trip-line" }, el("strong", {}, p.name), el("span", { class: "num" }, price(p.price_yen) || "")), el("p", {}, p.tip),
    ...[status, book].filter(Boolean).map(t => el("div", { class: "aged" }, t + ". Check the site.")), p.note ? el("p", { class: "muted" }, `Claude's note, not checked word for word: ${p.note}`) : null,
    p.earlier && p.earlier.status !== "unverified" ? el("p", { class: "muted" }, `Checked ${p.earlier.checked}: ${p.earlier.note}`) : null, proof(p, p.price_yen === null ? "The page backs this up, but gives no price" : null));
}
function stopCard(s, i) {
  const a = placePhoto(s.place), lean = s.best.season === s.season ? `${cap(s.season)} is its highest-scoring season.` : `It scores highest in ${s.best.season}, at ${s.best.p}%.`;
  const fit = s.stay && (s.nights + 1 < s.stay.low ? "so yours is short" : s.nights > s.stay.high ? "so yours is long" : "so yours fits");
  return el("li", { class: "card trip-stop" },
    el("div", { class: "trip-photo" }, a ? el("img", { src: `photos/${a.file}`, alt: "" }) : null, el("div", {}, el("h2", {}, `${i + 1}. ${s.place}`), el("span", {}, `${s.dates} · ${plural(s.nights, "night")}`))), credit(a),
    el("p", {}, weatherLine(s.weather)),
    el("p", {}, `Travelers' clips give it ${s.score.p}% in ${s.season} (likely ${s.score.lo}–${s.score.hi}%, ${s.score.n ? plural(s.score.n, "clip") : "no clips, estimated from similar places"}). ${lean}`),
    s.stay ? el("div", {}, el("p", {}, `A guide suggests ${s.stay.low === s.stay.high ? plural(s.stay.low, "day") : `${s.stay.low} to ${s.stay.high} days`}, ${fit}.`), proof(s.stay)) : null,
    s.picks.length ? el("div", {}, el("h3", {}, "Day by day"), el("ul", { class: "trip-days" }, ...s.days.map(d => el("li", {}, el("strong", { class: "num" }, d.day), el("span", {}, d.do.join(", ") || el("span", { class: "muted" }, "Free day")))))) : null,
    s.picks.length ? el("div", {}, el("h3", {}, "What you picked"), el("ul", { class: "trip-list" }, ...s.picks.map(pickCard))) : null,
    R.checked ? el("div", {}, el("h3", {}, "New ideas from the web"), s.ideas.length ? el("ul", { class: "trip-list" }, ...s.ideas.map(x => el("li", {}, el("div", { class: "trip-line" }, el("strong", {}, x.name),
      el("span", { class: "num" }, price(x.price_yen) || "")), x.why ? el("p", {}, x.why) : null, el("p", { class: "muted" }, x.on_wikipedia ? "It also has a Wikipedia article." : "No Wikipedia article found, so look it up before you go."), proof(x, x.price_yen === null ? "The page describes this place" : "The page shows this place and price")))) : el("p", { class: "muted" }, "None passed the checks."),
      s.ideas_dropped ? el("p", { class: "muted" }, `${plural(s.ideas_dropped, "idea")} left out: already in your list, or the page didn't back it up.`) : null) : null);
}
function checkBox() {
  const j = R.job, busy = j && ["waiting", "running"].includes(j.state), out = [];
  if (busy) out.push(el("p", { role: "status" }, el("strong", {}, "Working. "), j.message + "."), el("p", { class: "muted" }, "Each stop takes a minute or two. You can leave this page and come back."),
    el("button", { type: "button", on: () => api("trip-stop", { id: R.id }).then(load) }, "Stop"));
  else {
    out.push(el("h3", {}, R.checked ? "Prices were looked up" : "Look up prices and new ideas"),
      el("p", {}, R.checked ? `Last checked ${new Date(R.checked).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}. Prices change, so check again before you buy.`
        : "Claude Code searches the web for ticket prices, opening status, trains, typical hotel prices and places your clips don't mention. This site then opens each page itself to confirm the price is really there."));
    if (j?.state === "failed") out.push(el("p", { role: "alert" }, j.message));
    if (R.can_check) out.push(el("button", { type: "button", class: R.checked ? "" : "primary", on: () => api("trip-check", { id: R.id }).then(load, e => alert(e.message)) }, R.checked ? "Check again" : "Check with Claude"),
      el("p", { class: "muted" }, "Sends your stops, travel months, budget level and picks to Anthropic, and the finished plan for the summary. Uses your Claude plan's limits. It never books or pays."));
    else out.push(el("p", { class: "muted" }, "Claude Code wasn't found on this Mac, so this part is off. Everything else still works."));
  }
  return el("div", { class: "card trip-check" }, ...out);
}
function drawReport() {
  const c = R.cost, o = R.odds, forecast = R.stops.every(s => s.weather.kind === "forecast"), known = R.stops.filter(s => s.weather.kind !== "none");
  showNotice(R.sample, R.ai, R.total);
  const table = el("table", {}, el("thead", {}, el("tr", {}, ...["", "Low", "High", "Where it comes from"].map(t => el("th", {}, t)))),
    el("tbody", {}, ...c.rows.map(r => el("tr", {}, el("td", {}, r.name), el("td", {}, yen(r.low)), el("td", {}, yen(r.high)), el("td", {}, r.basis)))));
  $("report").replaceChildren(...[
    el("p", { class: "muted" }, `${R.dates} · ${plural(R.nights, "night")} · ${plural(R.plan.people, "traveler")} · ${LEVELS[R.plan.level]}`),
    el("h2", { class: "big" }, R.stops.map(s => s.place).join(" → ")),
    el("p", { class: "lead" }, R.summary),
    el("p", { class: "muted" }, R.summary_by === "claude" ? "Written by Claude from this report. Every number in it was checked against the report." : R.summary_note || ""),
    el("div", { class: "player trip-buttons" }, el("button", { type: "button", on: () => print() }, "Print or save as PDF"),
      el("button", { type: "button", on: edit }, "Change the plan"), el("a", { href: "./#" + new URLSearchParams({ season: R.stops[0].season, route: R.stops.map(s => s.place).join("|") }) }, "Show it on the map")),
    checkBox(),
    R.failed.length ? el("div", { class: "aged" }, ...R.failed.map(f => el("div", {}, `${f.what}: the lookup failed. ${f.why}`))) : null,
    el("section", {}, el("h2", {}, "What it might cost"), el("div", { class: "trip-total num" }, `${yen(c.low)} – ${yen(c.high)}`),
      el("p", { class: "muted" }, `${c.usd ? `About $${d3.format(",")(c.usd.low)} to $${d3.format(",")(c.usd.high)} at the ${c.usd.date} rate. ` : ""}For all ${R.plan.people > 1 ? R.plan.people + " travelers" : "of it"}, before flights to Japan.`),
      rangeBars(c.rows.map(r => ({ ...r, faint: r.basis === "My guess", note: short(r.high), tip: [r.name, `${yen(r.low)} to ${yen(r.high)}`, r.basis] })), short),
      el("p", { class: "muted" }, "Bars run from the low to the high end. Pale bars are rough guesses for this budget, not looked-up prices."),
      c.missing.length ? el("div", { class: "aged" }, `Not included, because no price was confirmed: ${[...new Set(c.missing)].join(", ")}.`) : null,
      el("details", {}, el("summary", {}, "See the numbers"), el("div", { class: "scroll" }, table))),
    known.length ? el("section", {}, el("h2", {}, "Weather at each stop"),
      el("div", { class: "pair" }, el("div", {}, el("h3", {}, "Low to high, °C"), rangeBars(known.map(s => ({ name: s.place, low: s.weather.low, high: s.weather.high, note: `${s.weather.low} to ${s.weather.high}°`, tip: [s.place, weatherLine(s.weather)] })), t => t + "°", false)),
        el("div", {}, el("h3", {}, "Chance a day is wet"), columns(known.map(s => ({ name: s.place, v: s.weather.wet_share })), pct))),
      el("p", { class: "muted" }, forecast ? "From the 7-day forecast by Open-Meteo." : "Typical weather for the month, 2015 to 2024, from Open-Meteo. Not a forecast.")) : null,
    el("section", {}, el("h2", {}, "How it might go"), el("div", { class: "pair" },
      el("div", {}, el("h3", {}, "Stops that work out"), columns(o.chances.map((v, k) => ({ name: String(k), v })), v => v && v < .005 ? "<1%" : pct(v)), el("p", { class: "muted" }, `From 4,000 simulated trips. On average ${o.expected} of ${o.stops} work out, going by travelers' opinions.`)),
      el("div", {}, el("h3", {}, "Nights at each stop"), columns(R.stops.map(s => ({ name: s.place, v: s.nights })), String))),
      R.shorter ? el("p", {}, `A shorter way round: ${R.shorter.route.join(" → ")} saves about ${d3.format(",")(R.shorter.saves_km)} km in straight lines.`) : null),
    R.legs.length ? el("section", {}, el("h2", {}, "Getting between stops"), el("ul", { class: "trip-list" }, ...R.legs.map(g => el("li", {}, el("div", { class: "trip-line" }, el("strong", {}, `${g.from} to ${g.to}`), el("span", { class: "num" }, price(g.price_yen) || "")),
      g.mode && g.status !== "unverified" ? el("p", {}, `${cap(g.mode)}${g.minutes ? `, about ${g.minutes} minutes, going by Claude's lookup` : ""}.`) : null, proof(g))))) : null,
    el("section", {}, el("h2", {}, "Your stops"), el("ol", { class: "trip-stops" }, ...R.stops.map(stopCard)))].filter(Boolean));
  $("plan").hidden = true; $("report").hidden = false;
}
function edit() {
  draft = { start: R.plan.start, people: R.plan.people, level: R.plan.level, stops: R.plan.stops.map(s => ({ ...s, picks: [...s.picks] })) };
  history.replaceState(null, "", "trip.html"); clearTimeout(timer); drawForm(); scrollTo(0, 0);
}

// ---- start ----
async function load() {
  clearTimeout(timer);
  const q = new URLSearchParams(location.hash.slice(1));
  if (!q.get("id")) {
    const names = places.map(p => p.destination), route = (q.get("route") || "").split("|").filter(n => names.includes(n)).slice(0, 8);
    draft = { start: firstDay(q.get("season")), people: 2, level: LEVELS[q.get("budget")] ? q.get("budget") : "mid", stops: (route.length ? route : ["Tokyo", "Kyoto"].filter(n => names.includes(n))).map(newStop) };
    return drawForm();
  }
  try { R = await api("trip?id=" + encodeURIComponent(q.get("id"))); } catch (err) {
    history.replaceState(null, "", "trip.html"); await load(); return drawForm(err.message);
  }
  drawReport();
  if (R.job && ["waiting", "running"].includes(R.job.state)) timer = setTimeout(load, 2500);
}
(async () => {
  data = await loadData();
  places = data.places.filter(p => p.country === "Japan");
  try { await api("trips"); } catch { $("offline").hidden = false; return; }
  addEventListener("hashchange", () => { load(); scrollTo(0, 0); });
  await load();
})();
