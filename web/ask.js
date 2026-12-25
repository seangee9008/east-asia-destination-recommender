"use strict";
const $ = id => document.getElementById(id);
let before = null, busy = false;

function mapLink({ text, href, state }) {
  if (href) return el("a", { href }, text);
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(state)) q.set(k, Array.isArray(v) ? v.join("|") : v);
  return el("a", { href: "./#" + q }, text);
}
function reply(a) {
  return el("div", { class: "reply" }, el("p", {}, a.text),
    a.rows.length ? el("ol", {}, ...a.rows.map(r => el("li", { class: "row" }, el("strong", {}, r.name[0].toUpperCase() + r.name.slice(1)), el("span", { class: "num muted" }, r.value)))) : null,
    ...a.quotes.map(q => el("div", { class: "quote" }, el("blockquote", {}, q.text),
      el("div", { class: "muted" }, `${q.channel}, "${q.title}" · ${q.about} · ${q.verdict} ${q.date ? `· ${q.date} ` : ""}`,
        /^https?:\/\//.test(q.link || "") ? el("a", { href: q.link, target: "_blank", rel: "noopener" }, "Open the source") : null), ageNote(q.outdated))),
    a.links.length ? el("div", { class: "links" }, ...a.links.map(mapLink)) : null);
}
async function ask(question) {
  if (busy) return;
  busy = true;
  const turn = el("div", {}, el("p", { class: "asked" }, question));
  $("chat").append(turn);
  try {
    const a = await api("ask", { question, before });
    before = a.ask;
    showNotice(a.sample, a.ai, a.total);
    turn.append(reply(a));
  } catch (err) { turn.append(el("p", { role: "alert" }, err.message)); }
  busy = false;
  turn.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}
$("ask").onsubmit = e => { e.preventDefault(); const q = $("q").value.trim(); $("q").value = ""; if (q) ask(q); };
$("ideas").append(...["Where should I go in Japan in autumn?", "When is the best time to visit Kyoto?", "What is there to do in Kyoto in spring?", "What goes wrong in Tokyo?", "Was it too busy?", "How sure are you?"]
  .map(q => el("button", { type: "button", on: () => ask(q) }, q)));
api("status").catch(() => { $("offline").hidden = false; $("tools").hidden = true; });
