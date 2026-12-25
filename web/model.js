"use strict";
const SEASONS = ["spring", "summer", "autumn", "winter"];
const NAMES = { season: "Season", country_season: "Country in that season", tier: "Type of region", place: "Place",
  place_season: "Place in that season", budget: "Budget", channel: "Channel", episode: "Episode" };
const FULL = "Bayesian, full";
const pick = { season: "spring", country: "All" };
let M, places, raw;

const float = document.querySelector("#float");
const tip = (sel, text) => sel.on("pointermove", (e, d) => {
  const [head, ...rest] = text(d);
  float.replaceChildren(el("strong", {}, head), ...rest.flatMap(r => [el("br"), r]));
  float.hidden = false;
  float.style.left = Math.min(e.clientX + 14, innerWidth - float.offsetWidth - 8) + "px";
  float.style.top = Math.min(e.clientY + 14, innerHeight - float.offsetHeight - 8) + "px";
}).on("pointerleave", () => { float.hidden = true; });

// A chart is a function that draws into a fresh svg; charts redraw when the width or theme changes.
const charts = new Map();
function chart(id, height, margin, paint) {
  charts.set(id, { height, margin, paint });
  redraw(id);
}
function redraw(id) {
  const { height, margin: [t, r, b, l], paint } = charts.get(id), host = document.getElementById(id), W = host.clientWidth;
  if (!W) return;
  d3.select(host).select("svg").remove();
  const svg = d3.select(host).append("svg").attr("viewBox", `0 0 ${W} ${height}`).attr("height", height).attr("role", "img")
    .attr("aria-label", host.closest("div:has(> h3), div:has(> h4), section").querySelector("h2, h3, h4").textContent);
  paint(svg.append("g").attr("transform", `translate(${l},${t})`), W - l - r, height - t - b, W);
}
function axisX(g, x, h, format, ticks = 5, title) {
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${h})`).call(d3.axisBottom(x).ticks(ticks).tickFormat(format).tickSize(-h).tickPadding(8));
  if (title) g.append("text").attr("class", "note").attr("x", x.range()[1]).attr("y", h + 38).attr("text-anchor", "end").text(title);
}
function axisY(g, y, w, format, ticks = 5, title) {
  g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(ticks).tickFormat(format).tickSize(-w).tickPadding(8));
  if (title) g.append("text").attr("class", "note").attr("x", 0).attr("y", -10).text(title);
}
const line = (g, x1, y1, x2, y2, cls) => g.append("line").attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2).attr("class", cls);
const p0 = d3.format(".0%"), signed = d3.format("+.3f");

// One row per item: name, range bar, dot. Used for the model comparison, the places and the factors.
function rows(id, data, { domain, format, title, ref, refName, colour, text, extra, ticks }) {
  const step = 32, narrow = innerWidth < 560, left = narrow ? 8 : 218;
  const rowH = narrow ? 48 : step;
  chart(id, data.length * rowH + 66, [22, 16, 44, left], (g, w, h) => {
    const x = d3.scaleLinear(domain, [0, w]), y = i => i * rowH + rowH / 2 + (narrow ? 9 : 0);
    axisX(g, x, h, format, narrow ? 4 : ticks || 6, title);
    if (ref != null) {
      line(g, x(ref), 0, x(ref), h, "ref");
      g.append("text").attr("class", "note").attr("x", x(ref)).attr("y", -8).attr("text-anchor", x(ref) < 60 ? "start" : "middle").text(refName);
    }
    const row = g.selectAll("g.r").data(data).join("g").attr("transform", (d, i) => `translate(0,${y(i)})`);
    row.append("text").attr("x", narrow ? 0 : -14).attr("dy", narrow ? -12 : 4).attr("text-anchor", narrow ? "start" : "end")
      .style("font-weight", d => d.strong ? 700 : 400).text(d => d.name);
    row.append("line").attr("x1", d => x(d.lo)).attr("x2", d => x(d.hi)).attr("stroke", d => css(colour(d))).attr("stroke-width", 2).attr("stroke-linecap", "round");
    row.filter(d => d.q1 != null).append("line").attr("x1", d => x(d.q1)).attr("x2", d => x(d.q3)).attr("stroke", d => css(colour(d))).attr("stroke-width", 6).attr("stroke-linecap", "round");
    row.append("circle").attr("cx", d => x(d.mid)).attr("r", 6).attr("fill", d => css(colour(d))).attr("stroke", css("--bg")).attr("stroke-width", 2);
    if (extra) extra(row, x);
    tip(row.append("rect").attr("x", -left).attr("y", -rowH / 2).attr("width", w + left).attr("height", rowH).attr("fill", "transparent"), text);
  });
}

function drawCompare() {
  const data = [...M.compare].filter(m => m.name !== "Overall average").sort((a, b) => b.gain - a.gain)
    .map(m => ({ ...m, mid: m.gain, lo: m.gain_lo, hi: m.gain_hi, strong: m.name === FULL }));
  const reach = d3.extent([...data.flatMap(d => [d.lo, d.hi]), 0]);
  rows("compare", data, { domain: [reach[0] - 0.003, reach[1] + 0.003], format: signed, title: "Smaller error →", ref: 0, refName: "Overall average",
    colour: d => d.strong ? "--c1" : "--muted",
    text: d => [d.name, `Brier score ${d.brier.toFixed(3)}`, `Improvement ${signed(d.gain)} (${signed(d.lo)} to ${signed(d.hi)})`] });
}

function drawShrink() {
  const s = M.scores.All, data = M.cells.map((c, i) => ({ ...c, ...(raw.get(c.destination + "|" + c.season) || { n: 0 }), p: s.mean[i], lo: s.lo[i], hi: s.hi[i] })).filter(d => d.n);
  chart("shrink", 420, [26, 20, 46, 48], (g, w, h) => {
    const x = d3.scaleLinear([0, 1], [0, w]), y = d3.scaleLinear([0, 1], [h, 0]), r = d3.scaleSqrt([0, d3.max(data, d => d.n)], [2.5, 13]);
    axisX(g, x, h, p0, 5, "Plain average of the clips"); axisY(g, y, w, p0, 5, "Model's estimate");
    line(g, x(0), y(0), x(1), y(1), "ref"); line(g, 0, y(M.average), w, y(M.average), "ref");
    g.append("text").attr("class", "note").attr("x", 6).attr("y", y(M.average) - 8).text(`Overall average ${pct(M.average)}`);
    tip(g.selectAll("circle").data(d3.sort(data, d => -d.n)).join("circle").attr("cx", d => x(d.avg)).attr("cy", d => y(d.p)).attr("r", d => r(d.n))
      .attr("fill", css("--c1")).attr("fill-opacity", .6).attr("stroke", css("--bg")).attr("stroke-width", 1.5),
      d => [`${d.destination}, ${d.season}`, `${d.n} clip${d.n > 1 ? "s" : ""}, plain average ${pct(d.avg)}`, `Model ${pct(d.p)}, likely ${pct(d.lo)} to ${pct(d.hi)}`]);
  });
}

function drawForest() {
  const s = M.scores.All, data = M.cells.map((c, i) => ({ ...c, name: c.destination, mid: s.mean[i], lo: s.lo[i], hi: s.hi[i], n: raw.get(c.destination + "|" + c.season)?.n || 0, truth: M.truth?.[i] }))
    .filter(d => d.season === pick.season && (pick.country === "All" || places.get(d.destination).country === pick.country)).sort((a, b) => b.mid - a.mid);
  document.querySelectorAll("#fseason button").forEach(b => b.setAttribute("aria-pressed", b.textContent === pick.season));
  rows("forest", data, { domain: [0, 1], format: p0, title: "Estimated chance the trip works", ref: M.average, refName: "Overall average", colour: () => "--c1",
    extra: (row, x) => row.filter(d => d.truth != null).append("path").attr("d", "M0-9V9").attr("transform", d => `translate(${x(d.truth)},0)`).attr("stroke", css("--ink")).attr("stroke-width", 2.5),
    text: d => [`${d.name}, ${d.season}`, `${pct(d.mid)}, likely ${pct(d.lo)} to ${pct(d.hi)}`, d.n ? `${d.n} clip${d.n > 1 ? "s" : ""}` : "No clips: borrowed from similar places", ...(d.truth != null ? [`True answer ${pct(d.truth)}`] : [])] });
  const inside = data.filter(d => d.truth >= d.lo && d.truth <= d.hi).length;
  document.querySelector("#forestnote").textContent = "Bars are 90% ranges." + (M.truth
    ? ` Black ticks are the true answers the sample was built from, which the model never saw. ${inside} of these ${data.length} fall inside their bar; across all place-seasons it's ${pct(M.truth_inside[90])}.` : "");
}

function drawSigma() {
  const data = M.sigma.map(d => ({ name: NAMES[d.name], lo: d.q[0], q1: d.q[1], mid: d.q[2], q3: d.q[3], hi: d.q[4] })).sort((a, b) => b.mid - a.mid);
  rows("sigma", data, { domain: [0, d3.max(data, d => d.hi) * 1.05], format: d3.format(".1f"), title: "Typical size of the effect, in log-odds", colour: () => "--c1",
    text: d => [d.name, `Middle estimate ${d.mid.toFixed(2)}`, `90% range ${d.lo.toFixed(2)} to ${d.hi.toFixed(2)}`] });
  const s = M.sponsor, pts = v => `${v < 0 ? "−" : "+"}${Math.abs(Math.round(v * 100))}`;
  document.querySelector("#sponsor").textContent = s.clips
    ? `Sponsored clips: ${pts(s.q[2])} points more likely to say a trip worked (90% range ${pts(s.q[0])} to ${pts(s.q[4])}, from ${s.clips} clips). Scores on the map have this removed.`
    : "There are no sponsored clips yet, so their effect can't be estimated.";
}

// ---- MCMC ----
const SAMPLERS = ["metropolis", "nuts"], [PX, PY] = ["intercept", "sigma_place_season"];
let at = 250, timer;
function drawWalks() {
  const all = SAMPLERS.flatMap(k => M.trace[k][PX].flat()), up = SAMPLERS.flatMap(k => M.trace[k][PY].flat());
  for (const k of SAMPLERS) {
    const px = M.trace[k][PX][0], py = M.trace[k][PY][0];
    chart("walk-" + k, 280, [24, 12, 44, 40], (g, w, h) => {
      const x = d3.scaleLinear(d3.extent(all), [0, w]).nice(), y = d3.scaleLinear([0, d3.max(up)], [h, 0]).nice();
      axisX(g, x, h, d3.format(".1f"), 5, "Baseline odds"); axisY(g, y, w, d3.format(".1f"), 4, "Place-in-season effect");
      const path = d3.line((_, i) => x(px[i]), (_, i) => y(py[i]));
      g.append("path").attr("class", "walk").attr("fill", "none").attr("stroke", css("--c1")).attr("stroke-width", 1).attr("stroke-opacity", .45);
      g.append("g").attr("class", "steps"); g.append("circle").attr("class", "head").attr("r", 6).attr("fill", css("--c2")).attr("stroke", css("--bg")).attr("stroke-width", 2);
      const show = n => {
        g.select(".walk").attr("d", path(px.slice(0, n)));
        g.select(".steps").selectAll("circle").data(px.slice(0, n)).join("circle").attr("cx", d => x(d)).attr("cy", (_, i) => y(py[i])).attr("r", 2.5).attr("fill", css("--c1"));
        g.select(".head").attr("cx", x(px[n - 1])).attr("cy", y(py[n - 1]));
      };
      charts.get("walk-" + k).show = show; show(at);
    });
  }
}
function play() {
  timer?.stop();
  timer = d3.interval(ms => {
    at = Math.min(250, 1 + Math.floor(ms / 40));
    SAMPLERS.forEach(k => charts.get("walk-" + k).show(at));
    document.querySelector("#step").textContent = `Step ${at} of 250`;
    if (at === 250) timer.stop();
  }, 40);
}
function drawTraces() {
  const top = d3.max(SAMPLERS.flatMap(k => M.trace[k][PY].flat()));
  for (const k of SAMPLERS) chart("trace-" + k, 170, [22, 12, 40, 40], (g, w, h) => {
    const x = d3.scaleLinear([0, 249], [0, w]), y = d3.scaleLinear([0, top], [h, 0]).nice();
    axisX(g, x, h, d3.format("d"), 4, "Step"); axisY(g, y, w, d3.format(".1f"), 3, "Place-in-season effect");
    g.selectAll("path.t").data(M.trace[k][PY]).join("path").attr("class", "t").attr("fill", "none").attr("stroke", (_, i) => css("--c" + (i + 1)))
      .attr("stroke-width", 1.25).attr("d", d3.line((_, i) => x(i), d => y(d)));
  });
}
function table(head, body) {
  return el("table", {}, el("thead", {}, el("tr", {}, ...head.map(h => el("th", { scope: "col" }, h)))),
    el("tbody", {}, ...body.map(r => el("tr", {}, ...r.map(c => el("td", {}, String(c)))))));
}
function writeChecks() {
  const c = M.checks, n = d3.format(",");
  document.querySelector("#checks").replaceChildren(table(["", "Metropolis", "NUTS", "Healthy"], [
    ["Steps kept per walker", n(c.metropolis.steps), n(c.nuts.steps), ""],
    ["Time", `${c.metropolis.seconds.toFixed(0)} s`, `${c.nuts.seconds.toFixed(0)} s`, ""],
    ["Do walkers agree? (worst R-hat)", c.metropolis.worst_rhat.toFixed(3), c.nuts.worst_rhat.toFixed(3), "under 1.01"],
    ["Independent samples (lowest ESS)", n(c.metropolis.lowest_ess), n(c.nuts.lowest_ess), "over 400"],
    ["Steps that went wrong (divergences)", "–", c.nuts.divergences, "0"]]));
  const gap = d3.max(M.metropolis_mean, (v, i) => Math.abs(v - M.scores.All.mean[i])), ok = c.nuts.worst_rhat <= 1.01 && c.nuts.lowest_ess >= 400 && !c.nuts.divergences;
  document.querySelector("#agree").textContent = `Two samplers with separate code give nearly the same scores: the largest gap for any place is ${(gap * 100).toFixed(1)} points. `
    + (ok ? "NUTS passes every check, so the site uses its results." : "NUTS does not pass every check, so treat these ranges with caution.");
}

// ---- Monte Carlo error ----
function drawMonte() {
  const i = d3.maxIndex(M.cells, c => raw.get(c.destination + "|" + c.season)?.n || 0), c = M.cells[i], d = M.scores.All.draws[i].map(v => v / 100);
  let sum = 0; const run = d.map((v, k) => (sum += v) / (k + 1)), sd = d3.deviation(d), err = k => 1.96 * sd / Math.sqrt(k + 1), final = M.scores.All.mean[i];
  document.querySelector("#mctext").textContent = `This is the running estimate for ${c.destination} in ${c.season} as simulations add up. After 400 the simulation error is about ±${(err(399) * 100).toFixed(1)} points, `
    + `far smaller than the ±${((M.scores.All.hi[i] - M.scores.All.lo[i]) * 50).toFixed(0)} points of real uncertainty. More computing won't narrow that. More clips will.`;
  chart("monte", 240, [24, 16, 44, 48], (g, w, h) => {
    const x = d3.scaleLinear([1, 400], [0, w]), y = d3.scaleLinear([final - .2, final + .2], [h, 0]).clamp(true);
    axisX(g, x, h, d3.format("d"), 6, "Simulations"); axisY(g, y, w, p0, 5, "Running estimate, with 95% simulation error");
    g.append("path").attr("fill", css("--c1")).attr("fill-opacity", .14).attr("d", d3.area((_, k) => x(k + 1), (v, k) => y(v - err(k)), (v, k) => y(v + err(k)))(run));
    g.append("path").attr("fill", "none").attr("stroke", css("--c1")).attr("stroke-width", 2).attr("d", d3.line((_, k) => x(k + 1), v => y(v))(run));
  });
}

// ---- checks ----
function square(id, points, { x: tx, y: ty, text, note }) {
  chart(id, 320, [24, 16, 46, 46], (g, w, h) => {
    const x = d3.scaleLinear([0, 1], [0, w]), y = d3.scaleLinear([0, 1], [h, 0]);
    axisX(g, x, h, p0, 5, tx); axisY(g, y, w, p0, 5, ty); line(g, x(0), y(0), x(1), y(1), "ref");
    g.append("path").attr("fill", "none").attr("stroke", css("--c1")).attr("stroke-width", 2).attr("d", d3.line(d => x(d.x), d => y(d.y))(points));
    tip(g.selectAll("circle").data(points).join("circle").attr("cx", d => x(d.x)).attr("cy", d => y(d.y)).attr("r", 6).attr("fill", css("--c1")).attr("stroke", css("--bg")).attr("stroke-width", 2), text);
    if (note) g.selectAll("text.n").data(points).join("text").attr("class", "note n").attr("x", d => x(d.x)).attr("y", d => y(d.y) + 22).attr("text-anchor", "middle").text(note);
  });
}
function drawChecks() {
  const s = M.simulate, pts = s.levels.map((l, i) => ({ x: l / 100, y: s.actual[i] })), i90 = s.levels.indexOf(90);
  square("cover", pts, { x: "Range promised", y: "Truth was inside", text: d => [`${pct(d.x)} ranges`, `held the truth ${pct(d.y)} of the time`] });
  document.querySelector("#covernote").textContent = `Tested on ${s.sets} simulated datasets with known answers, fitted with the Metropolis sampler. The 90% ranges held the truth ${pct(s.actual[i90])} of the time (±${(196 * s.se[i90]).toFixed(1)} points).`;
  square("calib", M.compare.find(m => m.name === FULL).bins.map(b => ({ x: b.p, y: b.y, n: b.n })), { x: "Predicted", y: "Actually worked",
    text: d => [`Predicted ${pct(d.x)}`, `${pct(d.y)} worked`, `${d.n} clips`], note: d => d.n });
  document.querySelector("#ppc").replaceChildren(...M.ppc.map((p, i) => el("div", {}, el("h4", {}, p.name), el("div", { id: "ppc" + i, class: "chart" }))));
  M.ppc.forEach((p, i) => chart("ppc" + i, 170, [22, 8, 28, 8], (g, w, h) => {
    const x = d3.scaleLinear([Math.min(p.edges[0], p.observed), Math.max(p.edges.at(-1), p.observed)], [0, w]).nice(), y = d3.scaleLinear([0, d3.max(p.counts)], [h, 0]);
    axisX(g, x, h, p0, 4);
    g.selectAll("rect").data(p.counts).join("rect").attr("x", (_, k) => x(p.edges[k]) + 1).attr("width", (_, k) => Math.max(1, x(p.edges[k + 1]) - x(p.edges[k]) - 2)).attr("y", d => y(d)).attr("height", d => h - y(d)).attr("rx", 2).attr("fill", css("--c1")).attr("fill-opacity", .55);
    line(g, x(p.observed), 0, x(p.observed), h, "ref").style("stroke", css("--ink"));
    g.append("text").attr("x", x(p.observed)).attr("y", -7).attr("text-anchor", x(p.observed) > w * .7 ? "end" : x(p.observed) < w * .3 ? "start" : "middle").text(`Actual ${pct(p.observed)}`);
  }));
  chart("prior", 220, [28, 16, 44, 16], (g, w, h) => {
    const x = d3.scaleLinear([0, 1], [0, w]), y = d3.scaleLinear([0, d3.max([...M.prior.before, ...M.prior.after])], [h, 0]);
    axisX(g, x, h, p0, 5, "Chance the trip works");
    for (const [key, name, colour] of [["before", "Before", "--c2"], ["after", "After", "--c1"]]) {
      const v = M.prior[key], curve = f => f.curve(d3.curveMonotoneX), px = (_, k) => x((k + .5) / v.length), top = d3.maxIndex(v);
      g.append("path").attr("fill", css(colour)).attr("fill-opacity", .12).attr("d", curve(d3.area(px, h, d => y(d)))(v));
      g.append("path").attr("fill", "none").attr("stroke", css(colour)).attr("stroke-width", 2).attr("d", curve(d3.line(px, d => y(d)))(v));
      const k = key === "before" ? 2 : top;
      g.append("text").attr("x", x((k + .5) / v.length)).attr("y", y(v[k]) - 10).attr("text-anchor", "middle").text(name);
    }
  });
}

// ---- labeling order ----
let L;
function drawOrder() {
  if (!L) return;
  document.querySelector("#ordertest").hidden = false;
  const at = L.counts.indexOf(100), points = v => (v * 100).toFixed(1);
  document.querySelector("#ordertext").textContent = `A little. The labeling page picks the clip that should teach the model most. After 100 labels, its estimates were off by ${points(L.series[0].error[at])} points, `
    + `against ${points(L.series[1].error[at])} in random order (a gain of ${points(L.gap[at])}, ±${points(1.96 * L.gap_se[at])}). Below about 60 labels there is no clear difference.`;
  const colours = ["--c1", "--c2", "--c3"], narrow = innerWidth < 560;
  chart("order", 300, [26, narrow ? 16 : 120, 46, 48], (g, w, h) => {
    const x = d3.scaleLinear([0, 300], [0, w]), all = L.series.flatMap(s => s.error), y = d3.scaleLinear([d3.min(all) - .004, d3.max(all) + .004], [h, 0]).nice();
    axisX(g, x, h, d3.format("d"), 6, "Clips labeled"); axisY(g, y, w, d3.format(".0%"), 5, "Typical error");
    // Names sit beside the line ends, pushed apart so they never overlap.
    const names = L.series.map((s, i) => ({ i, y: y(s.error.at(-1)) })).sort((a, b) => a.y - b.y);
    names.forEach((n, k) => { if (k) n.y = Math.max(n.y, names[k - 1].y + 17); });
    L.series.forEach((s, i) => {
      const data = s.error.map((e, k) => ({ name: s.name, n: L.counts[k], e }));
      g.append("path").attr("fill", "none").attr("stroke", css(colours[i])).attr("stroke-width", 2).attr("d", d3.line(d => x(d.n), d => y(d.e))(data));
      tip(g.append("g").selectAll("circle").data(data).join("circle").attr("cx", d => x(d.n)).attr("cy", d => y(d.e)).attr("r", 5).attr("fill", css(colours[i])).attr("stroke", css("--bg")).attr("stroke-width", 2),
        d => [d.name, `${d.n} labels`, `Off by ${points(d.e)} points`]);
    });
    if (!narrow) g.selectAll("text.end").data(names).join("text").attr("class", "end").attr("x", w + 12).attr("y", d => d.y + 4).text(d => L.series[d.i].name);
  });
  document.querySelector("#order").querySelector(".key")?.remove();
  if (narrow) document.querySelector("#order").prepend(el("p", { class: "key muted" }, ...L.series.flatMap((s, i) => [el("i", { style: `background:${css(colours[i])}` }), s.name + " "])));
}

// ---- search ----
let R;
function drawSearch() {
  if (!R) return;
  document.querySelector("#searchtest").hidden = false;
  const t = R.results.test, names = { "meaning, whole clip": "Meaning, whole clip", "meaning, parts": "Meaning, clip in parts", "both (used)": "Words and meaning (used)" }, used = t["both (used)"];
  document.querySelector("#searchtext").textContent = `Yes. On ${used.questions} questions kept aside for testing, a right clip was in the top 3 for ${Math.round(used.found_in_top_3 * used.questions)}, against ${Math.round(t.words.found_in_top_3 * used.questions)} when matching words alone. `
    + `It is weak at noticing when no clip answers the question: it declined ${t["cutoff: meaning (used)"].declined_when_nothing_fits.replace("/", " of ")}.`;
  const data = Object.entries(names).map(([k, name]) => ({ name, mid: t[k].gain, lo: t[k].gain_over_words[0], hi: t[k].gain_over_words[1], strong: k === "both (used)", ap: t[k].average_precision }));
  rows("search", data, { domain: [Math.min(0, d3.min(data, d => d.lo)) - .01, d3.max(data, d => d.hi) + .01], format: d3.format("+.2f"), title: "Better ranking →", ref: 0, refName: "Words alone",
    colour: d => d.strong ? "--c1" : "--muted", text: d => [d.name, `Average precision ${d.ap.toFixed(3)}, words alone ${t.words.average_precision.toFixed(3)}`, `Gain ${signed(d.mid)} (${signed(d.lo)} to ${signed(d.hi)})`] });
}

function writeVerdict() {
  const by = new Map(M.compare.map(m => [m.name, m])), full = by.get(FULL), base = by.get("Overall average");
  const best = d3.least(M.compare, m => m.brier), sure = full.gain_lo > 0, close = Math.abs(full.brier - best.brier) < 0.005;
  document.querySelector("#verdict").textContent = (sure
    ? `The Bayesian model predicts unseen channels better than guessing the average: its error is ${pct(full.gain / base.brier)} lower. `
    : "The Bayesian model does not clearly beat guessing the average yet. ")
    + (best.name === FULL ? "It also has the lowest error of the models tried." : close
      ? `${best.name} scores about the same. The reason to use the Bayesian one is that it also says how sure it is.`
      : `${best.name} predicts better, so use these scores for their ranges, not as the best forecast.`);
  document.querySelector("#scope").textContent = `Based on ${M.clips} clips from ${M.episodes} episodes and ${M.channels} channels.`;
  const f3 = d3.format(".3f");
  document.querySelector("#table").replaceChildren(
    table(["Model", "Brier score", "Log loss", "Improvement", "95% range"], d3.sort(M.compare, m => m.brier).map(m => [m.name, f3(m.brier), f3(m.log_loss), signed(m.gain), `${signed(m.gain_lo)} to ${signed(m.gain_hi)}`])),
    el("p", { class: "muted" }, "Lower is better for both error scores."),
    table(["Place", "Season", "Clips", "Estimate", "90% range"], M.cells.map((c, i) => [c.destination, c.season, raw.get(c.destination + "|" + c.season)?.n || 0, pct(M.scores.All.mean[i]), `${pct(M.scores.All.lo[i])} to ${pct(M.scores.All.hi[i])}`])));
}

loadData().then(data => {
  M = data.model;
  places = new Map(data.places.map(p => [p.destination, p]));
  raw = new Map(d3.rollups(data.clips, v => ({ n: v.length, avg: d3.mean(v, c => c.viable) }), c => c.destination + "|" + c.season));
  document.querySelector("#fseason").append(...SEASONS.map(s => el("button", { type: "button", on: () => { pick.season = s; drawForest(); } }, s)));
  const select = document.querySelector("#fcountry");
  select.append(...["All", ...new Set(data.places.map(p => p.country))].map(c => el("option", {}, c)));
  select.onchange = () => { pick.country = select.value; drawForest(); };
  document.querySelector("#play").onclick = play;
  const all = () => [writeVerdict, drawCompare, drawShrink, drawForest, drawSigma, drawWalks, drawTraces, writeChecks, drawMonte, drawChecks, drawOrder, drawSearch].forEach(f => f());
  all();
  fetch("demo/labeling.json").then(r => r.json()).then(d => { L = d; drawOrder(); });
  fetch("demo/search.json").then(r => r.json()).then(d => { R = d; drawSearch(); });
  let width = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== width) { width = innerWidth; all(); } });
  addEventListener("themechange", all);
}).catch(err => {
  console.error(err);
  document.querySelector("#verdict").textContent = "The results didn't load. Run `python bayes/fit.py all`, then start the site with the command in web/README.md.";
});
