"use strict";
const $ = id => document.getElementById(id);
let clips = [], options, status, form, timer;

const WAITING = { waiting: "Waiting", running: "Working", done: "Done", failed: "Stopped" };
function drawJobs() {
  $("jobs").replaceChildren(...status.jobs.map(j => {
    const r = j.result, need = j.state === "failed" && j.message.startsWith("NEED:");
    const text = need ? `Needs a ${j.message.slice(5).split(",").join(", ").replace("date", "publish date")}. Fill it in above and add it again.`
      : j.state !== "done" ? j.message
      : j.kind === "update" ? "The map and results pages are up to date."
      : r.clips === 0 ? `No usable clips. Left out: ${r.left_out || "everything"}.`
      : `${r.clips} clip${r.clips > 1 ? "s" : ""} ${r.evidence_only ? `added to the map only, because ${r.evidence_only}` : "ready to label"}.`;
    return el("li", {}, el("strong", {}, WAITING[j.state]), " ", el("span", { class: "break" }, r?.title || j.name), el("div", { class: "muted" }, text));
  }));
}

function drawProgress() {
  const names = { clips: "Labeled clips", episodes: "Episodes", channels: "Channels" };
  $("progress").replaceChildren(el("div", { class: "meters" }, ...Object.entries(status.need).map(([k, { have, need }]) =>
    el("div", {}, el("div", { class: "title" }, el("span", {}, names[k]), el("strong", { class: "num" }, `${have} of ${need}`)),
      el("div", { class: "meter", role: "progressbar", "aria-valuenow": have, "aria-valuemax": need, "aria-label": names[k] },
        el("i", { style: `width:${Math.min(100, have / need * 100)}%` }))))),
    el("p", {}, `${status.labels.worked} worked, ${status.labels["didn't"]} didn't, ${status.labels.disagree} where sources disagree. By season: `
      + Object.entries(status.seasons).map(([s, n]) => `${s} ${n}`).join(", ") + "."));
  const busy = status.jobs.some(j => j.kind === "update" && ["waiting", "running"].includes(j.state));
  $("update").disabled = !status.ready || busy;
  $("why").textContent = busy ? "Updating" : status.ready ? "Takes about 2 minutes." : "Unlocks once all three are met.";
}

function choice(name, value, text = label(value)) {
  const b = el("button", { type: "button", "aria-pressed": form[name] === value, on: () => {
    form[name] = value; b.parentElement.querySelectorAll("button").forEach(o => o.setAttribute("aria-pressed", o === b));
  } }, text);
  return b;
}
function drawCard() {
  const c = clips[0];
  $("carderror").textContent = "";
  if (!c) {
    $("card").replaceChildren(el("p", {}, status.need.clips.have ? "Every clip is labeled. Add another link to keep going." : "No clips are waiting. Add a link above, or finish the pipeline's transcription first."), undoButton());
    return;
  }
  form = { season: c.season, budget: c.budget, style: c.style, destination: c.destination, sponsored: c.sponsored === "1", friction_tags: c.friction_tags.split("|").filter(Boolean) };
  const place = el("select", { id: "place" }, ...options.destination.map(d => el("option", { value: d }, d)));
  place.value = form.destination;
  place.onchange = () => { form.destination = place.value; };
  const paid = el("input", { type: "checkbox" });
  paid.checked = form.sponsored;
  paid.onchange = () => { form.sponsored = paid.checked; };
  const tags = options.friction_tags.map(t => {
    const b = el("button", { type: "button", "aria-pressed": form.friction_tags.includes(t), on: () => {
      form.friction_tags = form.friction_tags.includes(t) ? form.friction_tags.filter(x => x !== t) : [...form.friction_tags, t];
      b.setAttribute("aria-pressed", form.friction_tags.includes(t));
    } }, label(t));
    return b;
  });
  const row = (title, ...kids) => el("div", { class: "field" }, el("span", { class: "muted" }, title), ...kids);
  const link = /^https?:\/\//.test(c.clip_link) ? el("a", { href: c.clip_link, target: "_blank", rel: "noopener" }, "Check the source") : null;
  $("card").replaceChildren(el("div", { class: "card" },
    el("blockquote", {}, c.quote_text),
    el("p", { class: "muted" }, `${c.channel_or_pub}, "${c.title}", ${c.publish_date}. ${c.transcript_type}. `, link),
    c.note ? el("p", { class: "muted" }, `Note: ${c.note}`) : null, ageNote(c.outdated), c.outdated.length ? el("p", { class: "muted" }, "Still judge how their trip went then. Being out of date doesn't make it a 0.") : null,
    row(c.destination_basis === "inferred" ? "Place (guessed from earlier speech or the title, so check it)" : "Place", place),
    row(c.season ? (c.season_basis === "episode title" ? "Season (from the episode title)" : "Season of the trip") : "Season of the trip (pick one, or drop the clip if you can't tell)",
      el("div", { class: "seg" }, ...options.season.map(s => choice("season", s)))),
    el("details", {}, el("summary", {}, "Budget, style and problems"),
      row("Budget", el("div", { class: "seg" }, ...options.budget.map(s => choice("budget", s)))),
      row("Style", el("div", { class: "seg" }, ...options.style.map(s => choice("style", s)))),
      row("Problems mentioned", el("div", { class: "tags" }, ...tags)),
      el("label", { class: "check" }, paid, "Sponsored")),
    el("div", { class: "answers" },
      el("button", { class: "primary", on: () => answer("1") }, "It worked", el("kbd", {}, "1")),
      el("button", { class: "primary", on: () => answer("0") }, "It didn't", el("kbd", {}, "0")),
      el("button", { on: () => answer("0.5") }, "Sources disagree", el("kbd", {}, "5")),
      el("button", { on: () => answer(null) }, "Drop clip", el("kbd", {}, "D")), undoButton())));
}
const undoButton = () => status.undo ? el("button", { on: undo }, "Undo", el("kbd", {}, "U")) : "";

let saving = false;
async function answer(viable) {
  if (saving || !clips.length) return;
  saving = true;
  try {
    status = await api("label", { clip_id: clips[0].clip_id, ...(viable === null ? { drop: true } : { viable, ...form }) });
    await loadQueue();
  } catch (err) { $("carderror").textContent = err.message; }
  saving = false;
}
async function undo() {
  if (saving || !status.undo) return;
  saving = true;
  try { status = await api("undo", {}); await loadQueue(); } catch (err) { $("carderror").textContent = err.message; }
  saving = false;
}
async function loadQueue() {
  ({ clips, options } = await api("queue"));
  drawCard(); drawProgress(); drawJobs();
}

$("add").onsubmit = async e => {
  e.preventDefault();
  $("adderror").textContent = "";
  try {
    status = await api("add", Object.fromEntries(["url", "title", "channel", "date"].map(k => [k, $(k).value])));
    drawJobs(); poll();
  } catch (err) { $("adderror").textContent = err.message; }
};
async function poll() {
  clearTimeout(timer);
  const before = status.jobs.filter(j => j.state === "done").length, url = $("url").value;
  try { status = await api("status"); } catch { return; }
  const mine = status.jobs.find(j => j.name === url);
  if (mine?.state === "failed" && mine.message.startsWith("NEED:")) $("more").hidden = false;
  if (mine?.state === "done") { $("add").reset(); $("more").hidden = true; }
  if (!clips.length && status.waiting) await loadQueue(); else { drawJobs(); drawProgress(); }
  if (status.jobs.some(j => ["waiting", "running"].includes(j.state))) timer = setTimeout(poll, 1500);
}
$("update").onclick = async () => {
  try { status = await api("update", {}); drawJobs(); drawProgress(); poll(); } catch (err) { $("why").textContent = err.message; }
};
// ---- blind check of the AI's labels ----
let check, mode = location.hash === "#check" ? "check" : "new";
function setMode(m) {
  mode = m;
  history.replaceState(null, "", m === "check" ? "#check" : location.pathname);
  markRail();
  $("newclips").hidden = m === "check"; $("check").hidden = m !== "check"; $("carderror").textContent = "";
  document.querySelectorAll("#mode button").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === m));
}
addEventListener("hashchange", () => setMode(location.hash === "#check" ? "check" : "new")); // the side bar links straight to it
document.querySelectorAll("#mode button").forEach(b => { b.onclick = () => setMode(b.dataset.mode); });

async function judge(answer) {
  if (saving || !check.clip) return;
  saving = true;
  $("carderror").textContent = "";
  try { check = await api("blind", { clip_id: check.clip.clip_id, answer }); drawCheck(); } catch (err) { $("carderror").textContent = err.message; }
  saving = false;
}
async function undoCheck() {
  if (saving || !check.undo) return;
  saving = true;
  try { check = await api("blind-undo", {}); drawCheck(); } catch (err) { $("carderror").textContent = err.message; }
  saving = false;
}
async function useMine() {
  if (saving) return;
  saving = true;
  try { check = await api("blind-use", {}); status = await api("status"); drawCheck(); drawProgress(); } catch (err) { $("carderror").textContent = err.message; }
  saving = false;
}
function drawCheck() {
  $("mode").hidden = !check.target;
  if (!check.target) return setMode("new");
  if (check.results) return $("check").replaceChildren(...checkResults(check.results));
  const c = check.clip;
  $("check").replaceChildren(
    el("p", { class: "muted" }, `Random clips the AI already labeled. Its answer stays hidden until you've done all ${check.target}. You can stop and come back.`),
    el("div", { class: "title" }, el("span", {}, "Checked"), el("strong", { class: "num" }, `${check.done} of ${check.target}`)),
    el("div", { class: "meter", role: "progressbar", "aria-valuenow": check.done, "aria-valuemax": check.target, "aria-label": "Checked" }, el("i", { style: `width:${check.done / check.target * 100}%` })),
    el("div", { class: "card" }, el("blockquote", {}, c.quote_text),
      el("p", { class: "muted" }, `${c.destination}, ${c.season}. ${c.channel_or_pub}, "${c.title}", ${c.publish_date}. `,
        /^https?:\/\//.test(c.clip_link) ? el("a", { href: c.clip_link, target: "_blank", rel: "noopener" }, "Check the source") : null),
      el("p", {}, "Does the speaker say this trip worked?"),
      el("div", { class: "answers" },
        el("button", { class: "primary", on: () => judge("1") }, "It worked", el("kbd", {}, "1")),
        el("button", { class: "primary", on: () => judge("0") }, "It didn't", el("kbd", {}, "0")),
        el("button", { on: () => judge("?") }, "Can't tell", el("kbd", {}, "D")),
        check.undo ? el("button", { on: undoCheck }, "Undo", el("kbd", {}, "U")) : null)));
}
function checkResults(r) {
  const pc = v => `${Math.round(v * 100)}%`, k = v => v.toFixed(2);
  const cant = r.cant_tell ? el("p", {}, `You couldn't tell for ${r.cant_tell} of ${r.checked} clips. The AI gave those a verdict anyway.`) : null;
  if (!r.compared) return [el("h3", {}, "Nothing to compare"), cant];
  const [[ww, wd], [dw, dd]] = r.table, cell = (t, h) => el(h ? "th" : "td", h ? { scope: h } : {}, String(t));
  return [el("h3", {}, `You and the AI agreed on ${r.agreed} of ${r.compared} clips (${pc(r.agreed / r.compared)})`),
    el("p", {}, `With this many clips, the true rate is likely between ${pc(r.range[0])} and ${pc(r.range[1])}. Answering "worked" every time would have matched you on ${r.always_worked}.`),
    r.kappa == null ? el("p", {}, "Kappa can't be worked out, because you and the AI each gave only one answer.")
      : el("p", {}, `Agreement beyond luck (Cohen's kappa): ${k(r.kappa)}${r.kappa_range ? `, likely ${k(r.kappa_range[0])} to ${k(r.kappa_range[1])}` : ""}. 0 means no better than luck, 1 means perfect.`),
    el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, cell("", "col"), cell("AI: worked", "col"), cell("AI: didn't", "col"))),
      el("tbody", {}, el("tr", {}, cell("You: worked", "row"), cell(ww), cell(wd)), el("tr", {}, cell("You: didn't", "row"), cell(dw), cell(dd))))),
    el("p", {}, `You said "worked" for ${pc(r.you_worked)} of these, the AI for ${pc(r.ai_worked)}.`), cant,
    el("p", {}, r.confidence.map(c => `When the AI's confidence was ${c.level}, you agreed on ${c.agreed} of ${c.of}.`).join(" ")),
    check.unused ? el("div", {}, el("button", { class: "primary", on: useMine }, "Use my answers in the scores"),
      el("p", { class: "muted" }, `Replaces the AI's label on ${check.unused} clips with yours${r.cant_tell ? `, and drops the ${r.cant_tell} you couldn't tell` : ""}. The file is backed up first. Then press "Update the scores" below.`))
      : el("p", {}, "Your answers are in the review file."),
    r.differ.length ? el("details", {}, el("summary", {}, `Where you differed (${r.differ.length})`), ...r.differ.map(d => el("div", { class: "quote" }, el("blockquote", {}, d.quote),
      el("div", { class: "muted" }, `${d.about}. You: ${d.you}. AI: ${d.ai}${d.reason ? `, because "${d.reason}"` : ""}.`)))) : null].filter(Boolean);
}

addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
  const key = { 1: "1", 0: "0", 5: "0.5", d: null }[e.key.toLowerCase()];
  if (mode === "check") {
    const a = { 1: "1", 0: "0", d: "?" }[e.key.toLowerCase()];
    if (a) { e.preventDefault(); judge(a); } else if (e.key.toLowerCase() === "u") undoCheck();
    return;
  }
  if (key !== undefined) { e.preventDefault(); answer(key); } else if (e.key.toLowerCase() === "u") undo();
});
api("status").then(async s => { status = s; await loadQueue(); check = await api("blind"); setMode(mode); drawCheck(); poll(); }).catch(() => { $("offline").hidden = false; $("tools").hidden = true; });
