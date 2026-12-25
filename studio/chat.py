"""Answers travel questions from the clips and the model's scores, and nothing else.

A question becomes one tool call (which list, which place, which season); fixed templates turn the numbers into words.
No text is generated, so it cannot invent a place, a number or a quote.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np

import fresh
import search
import store  # noqa: F401  (puts src/ on the path)
from features import FRICTION_RX, MONTHS, PLACES, SEASON_MONTHS, SEASON_RX

WEB = Path(__file__).resolve().parents[1] / "web"
TOOLS = ["rank_places", "rank_seasons", "place", "compare", "problems", "trust", "evidence", "things", "none"]
SEASONS = ["spring", "summer", "autumn", "winter"]
SEASON_WORDS = {"spring": r"\bspring\b(?! festival)|cherr(?:y|ies)|blossom|sakura|golden week",
                "summer": r"\bsummers?\b|rainy season", "autumn": r"\bautumn\b|\bfall\b|foliage|leaves|leaf|koyo",
                "winter": r"\bwinters?\b|\bsnow|\bski(?:ing|s)?\b|christmas|new year"}
BUDGET_WORDS = {"budget": r"\bcheap|on a budget|\bbroke\b|low budget|backpack|hostel|affordable|little money|save money",
                "splurge": r"luxur|splurge|fancy|high.end|five.star|money (?:is )?no object|don'?t care about money|ryokan"}
COUNTRY_WORDS = {"Japan": r"\bjapan(?:ese)?\b", "South Korea": r"\bkorean?\b", "China": r"\bchin(?:a|ese)\b"}
OUTSIDE = (r"\bvisas?\b|passport|\bflights?\b|plane ticket|exchange rate|weather (?:in|for|today|tomorrow)|forecast|tomorrow|\bbook (?:me|a|my)\b"
           r"|insurance|vaccin|embassy|who (?:won|is|was)|capital of|translate|recipe|\bhow much\b|restaurant|\bramen\b|\bsushi\b|tap water|\bto pack\b|packing|\bhotels?\b")
LIVE = r"\bweather\b|forecast|right now|\btoday\b|tomorrow|this week|\bwarnings?\b|typhoon"
RATE = r"exchange rate"
TRUST = (r"how (?:sure|confident|certain|reliable|accurate)|\btrust\b|reliable|accurate|how many (?:clips|labels|sources|people)|based on|made? up|making .* up"
         r"|where (?:do|does|did) (?:this|these|the|your)")
PROBLEMS = (r"downside|problem|go(?:es)? wrong|watch out|look out|\bworst\b|\bbad (?:about|time)\b|drawback|complain|annoying|struggle|\bissues?\b|\brisks?\b|"
            r"be careful|hate")
EVIDENCE = r"\bclips?\b|quotes?\b|\bsay(?:s|ing)? about|\bsaid\b|mention|anyone|find me|show me what|examples?"
THINGS = (r"\b(?:what|anything|something|stuff|things?|places?) (?:\w+ ){0,3}?(?:to|should i|can i|could i|do i|should we|can we) (?:do|see|eat|try|visit)\b|\bactivit|\bsightsee"
          r"|\bitinerary\b|\bday trips?\b")
KIND_WORDS = {"eat": r"\beat\b|\bfood\b", "day trip": r"\bday trips?\b"}
WHEN = r"\bwhen\b|(?:best|good|nicest|right|better|ideal|worst) (?:time|month|season)|(?:which|what) (?:month|season|time)|time of (?:the )?year"
COMPARE = r"\bvs\.?\b|versus|\bor\b|compare|better|torn between|between|which (?:one|wins)"
WHERE = r"\bwhere\b|somewhere|places?\b|ideas|recommend|suggest|top picks|destinations?|which (?:city|region)|trip in|go in"
# A subject only the quotes can speak to. The scores know places, seasons and budgets, nothing else.
TOPIC = "|".join([*FRICTION_RX.values(), r"\bspeak|\benglish\b|\blanguage|\bbusy\b|busier|\bquiet|peaceful|\bcalm\b|touristy|\btourists?\b|\blocals?\b|foreigner|friendly|\brude\b|\bsafe(?:ty)?\b",
                  r"\btrains?\b|\bbus(?:es)?\b|subway|shinkansen|transport|\bdriv(?:e|ing)\b|\bcars?\b|get(?:ting)? around|\bwalk(?:ing|able)?\b|luggage|suitcase|\bstairs\b",
                  r"\bfood\b|\bmeals?\b|\bdinner\b|vegan|vegetarian|allerg|fully booked|\bcash\b|\bcards?\b|\bpay(?:ing|ment)?\b|\bprices?\b|accommodation",
                  r"\bkids?\b|child|toddler|\bbab(?:y|ies)\b|stroller|elderly|\bparents\b|grandm|grandp|\balone\b|\bsolo\b|wheelchair",
                  r"\bonsens?\b|hot springs?|hot water|\bsoak|\bhik(?:e|ing)\b|\bshop(?:s|ping)?\b|wildlife|\banimals?\b|\btemples?\b|tattoo|\bshut\b|\bboring\b|\bcold\b|\bhumid"])
VERDICT = r"\bworth\b|mistake|good idea|bad idea|should i|\bskip\b|yes or no|thoughts on"
ABOUT_US = r"\bscores?\b|\bnumbers?\b|\bmodel\b|\bestimates?\b|\bdata\b|\bclips?\b|\byou(?:r)?\b|\bthis\b|\bthese\b"
SOFT = r"restaurant|\bramen\b|\bsushi\b|\bhotels?\b|\bhow much\b"  # the clips can't pick a hotel, but they can say hotels were full
PICK_ONE = r"recommend|suggest|\bbest\b|\bgood\b|\bbook (?:me|a|my)\b|\bwhich\b"
FOLLOW = r"^\s*(?:and|what about|how about|ok(?:ay)?,?|then)\b|^\s*(?:in|for) \w+\s*\??$"


# ---- understanding the question --------------------------------------------------------------------
def places_in(q: str) -> list[str]:
    at = {d: m.start() for d, p in PLACES.items() if (m := re.search(rf"\b(?:{p[4]})\b|\b{re.escape(d)}\b", q, re.I))}
    return sorted(at, key=at.get)


def seasons_in(q: str) -> list[str]:
    at = {}
    for s, rx in SEASON_WORDS.items():
        if m := re.search(rx, q, re.I):
            at[s] = m.start()
    for name, i in MONTHS.items():
        rx = rf"\b(?:in|early|mid|late|during|of|for|next|this) {name}\b" if name in ("may", "march") else rf"\b{name}\b"
        if m := re.search(rx, q, re.I):
            at.setdefault(next(s for s, ms in SEASON_MONTHS.items() if i in ms), m.start())
    return sorted(at, key=at.get)


def first(q, table):
    return next((k for k, rx in table.items() if re.search(rx, q, re.I)), None)


def understand(q: str, before: dict | None = None) -> dict:
    """{tool, places, season, budget, country}. `before` is the last question, for "what about winter?"."""
    has = lambda rx: bool(re.search(rx, q, re.I))  # noqa: E731
    places, seasons = places_in(q), seasons_in(q)
    ask = {"places": places, "season": seasons[0] if len(seasons) == 1 else None, "budget": first(q, BUDGET_WORDS), "country": first(q, COUNTRY_WORDS)}
    topic = has(TOPIC) or has(r"how much (?:time|walking)")
    outside = bool(re.search(OUTSIDE, re.sub(SOFT, "", q, flags=re.I) if topic and not has(PICK_ONE) else q, re.I))
    if outside and not has(EVIDENCE):
        return {**ask, "tool": "none"}
    if before and before.get("tool") not in (None, "none") and has(FOLLOW):
        kept = {k: ask[k] or before.get(k) for k in ("season", "budget", "country")}
        if topic:  # "and what about the trains?"
            return {**kept, "places": places or before.get("places") or [], "tool": "evidence"}
        return {**kept, "places": places or before.get("places") or [], "tool": before["tool"] if before["tool"] != "rank_seasons" or not ask["season"] else "place"}
    # Questions about a topic go to search, unless they ask for something the scores can rank.
    ranks = (has(WHEN) and places) or (len(places) == 1 and has(VERDICT)) or (not places and has(WHERE) and (seasons or ask["budget"])) or (len(places) > 1 and seasons)
    open_problem = has(PROBLEMS) and has(r"^\W*(?:what|why)\b|downside|watch out|look out")
    search_it = topic and not ranks and not open_problem
    if has(TRUST) and (not topic or has(ABOUT_US)):
        tool = "trust"
    elif has(THINGS) and len(places) == 1 and not has(PROBLEMS):
        tool = "things"
    elif search_it:
        tool = "evidence"
    elif len(places) > 1:
        tool = "compare"
    elif has(EVIDENCE):
        tool = "evidence"
    elif has(PROBLEMS) and not (topic and len(places) == 1 and has(VERDICT)):  # "I hate crowds, is Kyoto worth it?" asks for a verdict
        tool = "problems"
    elif places and (len(seasons) > 1 or (has(WHEN) and not seasons)):
        tool = "rank_seasons"
    elif places:
        tool = "compare" if has(r"torn between|\bvs\.?\b|versus") else "place"
    elif has(WHERE) or seasons or ask["country"] or ask["budget"]:
        tool = "rank_places"
    else:
        tool = "evidence"
    return {**ask, "tool": tool}


# ---- the facts ---------------------------------------------------------------------------------------
def folder() -> Path:
    local = WEB / "local"
    return local if (local / "clips.json").exists() and (local / "model.json").exists() else WEB / "demo"


def things() -> list[dict]:
    """Suggestions checked by src/things.py. The sample data has none."""
    path = folder() / "things.json"
    return json.loads(path.read_text()) if path.exists() else []


def tip(t: dict) -> str:
    """The tip, with what the fact check found when that changes the advice."""
    c = t.get("check") or {}
    return t["tip"] + {"outdated": f" Correction: {c.get('note')}", "unverified": " (Couldn't verify this.)"}.get(c.get("status"), "")


def corrections(clip_id: str | None) -> list[str]:
    """What src/clip_checks.py found to be out of date or wrong in a clip."""
    path = folder() / "checks.json"
    found = json.loads(path.read_text()) if path.exists() else {}
    return [f"Outdated or wrong: \"{c['claim']}.\" {c['note']}" for c in found.get(clip_id, []) if c["status"] == "outdated"]


def facts() -> "Facts":
    d = folder()
    return _facts(d, (d / "clips.json").stat().st_mtime_ns, (d / "model.json").stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _facts(d, *_stamps):
    return Facts(json.loads((d / "clips.json").read_text()), json.loads((d / "model.json").read_text()))


class Facts:
    def __init__(self, data, model):
        self.clips, self.model, self.sample = data["clips"], model, data["sample"]
        self.places = {p["destination"]: p for p in data["places"]}
        self.cell = {(c["destination"], c["season"]): i for i, c in enumerate(model["cells"])}
        self.search, self.lock = None, threading.Lock()
        self.ai = sum(c.get("label_by") == "ai_estimate" for c in self.clips)

    def score(self, place, season, budget=None):
        i, s = self.cell[place, season], self.model["scores"][budget or "All"]
        n = sum(c["destination"] == place and c["season"] == season for c in self.clips)
        return {"place": place, "season": season, "p": s["mean"][i], "lo": s["lo"][i], "hi": s["hi"][i], "n": n, "draws": np.array(s["draws"][i])}

    def matching(self, places=None, season=None, budget=None):
        return [c for c in self.clips if (not places or c["destination"] in places) and (not season or c["season"] == season)
                and (not budget or c["budget"] == budget)]

    def find(self, q, pool, count=3):
        """The clips closest to the question, and how many come close. Sample quotes carry no meaning, so they are searched by words."""
        with self.lock:
            if self.search is None:
                self.search = search.Search(self.clips, meaning=not self.sample)
        ids = {c["clip_id"] for c in pool}
        return self.search.find(q, lambda c: c["clip_id"] in ids, count)


# ---- the answers -------------------------------------------------------------------------------------
pct = lambda v: f"{round(v * 100)}%"  # noqa: E731
rng = lambda s: f"{round(s['lo'] * 100)}–{pct(s['hi'])}"  # noqa: E731
count = lambda n, word="clip": f"{n} {word}{'' if n == 1 else 's'}"  # noqa: E731
say = lambda s: f"{pct(s['p'])} (likely {rng(s)}, {count(s['n']) if s['n'] else 'no clips, estimated from similar places'})"  # noqa: E731
CAN = "I can answer where to go, when to go, what to do in a place, how places compare, what goes wrong, and what the clips say."


def on_top(options) -> float:
    d = np.array([o["draws"] for o in options])
    return float((d[0] >= d.max(0)).mean())


def age(c) -> list[str]:
    """Sample clips carry no date and make no real claims, so they get no warnings."""
    return fresh.outdated(c["quote_text"], c["publish_date"]) if c.get("publish_date") else []


def quotes(clips, count=2, ranked=False):
    """Both sides when there are any, so the answer doesn't cherry-pick."""
    good, bad = [c for c in clips if c["viable"] > .5], [c for c in clips if c["viable"] < .5]
    mixed = [c for pair in zip(good, bad) for c in pair] or clips
    mixed = clips if ranked else mixed  # search results stay in order of how well they fit
    return [{"text": c["quote_text"], "channel": c["channel_or_pub"], "title": c["title"], "link": c.get("clip_link"), "date": c.get("publish_date"), "outdated": age(c) + corrections(c.get("clip_id")),
             "about": f"{c['destination']}, {c['season']}", "verdict": {1: "worked", 0: "didn't work"}.get(c["viable"], "sources disagree")} for c in mixed[:count]]


def link(text, **state):
    return {"text": text, "state": state}


def answer(q: str, before: dict | None = None, ask: dict | None = None) -> dict:
    f, ask = facts(), ask or understand(q, before)
    places = [p for p in ask["places"] if p in f.places]
    unknown = [p for p in ask["places"] if p not in f.places]
    season, budget = ask["season"], ask["budget"]
    out = {"ask": ask, "sample": f.sample, "ai": f.ai, "total": len(f.clips), "text": "", "rows": [], "quotes": [], "links": []}
    when = f" in {season}" if season else ""
    money = {"budget": " on a budget", "splurge": " for a splurge"}.get(budget, "")
    tool = ask["tool"]

    if places and re.search(LIVE, q, re.I):
        w, this = fresh.weather(places[0]), next(s for s, ms in SEASON_MONTHS.items() if date.today().month in ms)
        if season and season != this:
            out["text"] = f"Forecasts only reach 7 days ahead, so I can't say what {season} will be like. Ask me how {places[0]} scores in {season} instead."
            return out
        out["text"] = (f"{places[0]} is {w['now']}°C now. {w['sky']}. " if w["ok"] else f"I couldn't get the forecast. {w['why']} ") + fresh.warning_line(places[0])
        out["rows"] = [{"name": f"{date.fromisoformat(d['date']):%a %-d %b}", "value": f"{d['sky']}, {d['low']} to {d['high']}°C"
                        + (f", {d['snow_cm']} cm snow" if d["snow_cm"] else f", {d['rain_mm']} mm rain" if d["rain_mm"] else "")} for d in w.get("days", [])]
        out["links"], out["sample"] = [{"text": "Weather data by Open-Meteo", "href": "https://open-meteo.com/"}], False
    elif re.search(RATE, q, re.I):
        m = fresh.money(ask["country"] or "Japan")
        out["text"], out["sample"] = f"{m['text']}, at the {m['date']} rate." if m["ok"] else f"I couldn't get the exchange rate. {m['why']}", False
    elif tool == "none":
        out["text"] = f"The clips can't answer that. {CAN}"
    elif unknown and not places:
        out["text"] = f"I don't have any scores for {', '.join(unknown)} yet."
    elif tool == "trust":
        c = f.model["checks"]["nuts"]
        full = next(m for m in f.model["compare"] if m["name"] == "Bayesian, full")
        better = full["gain_lo"] > 0
        if places:
            rows = [f.score(places[0], s, budget) for s in SEASONS]
            out["rows"] = [{"name": r["season"], "value": say(r)} for r in rows]
            out["text"] = (f"{places[0]} rests on {count(sum(r['n'] for r in rows))}. A wide range means the clips can't pin it down yet.")
        else:
            out["text"] = (f"The scores come from {f.model['clips']} labeled clips across {f.model['episodes']} episodes. On channels it had never seen, the model "
                           f"{'beat' if better else 'did not clearly beat'} guessing the average. The sampler "
                           f"{'passed its checks' if c['worst_rhat'] <= 1.01 and not c['divergences'] else 'did not pass every check'}. "
                           "Treat the ranges as the real answer, not the single number.")
        out["links"] = [{"text": "See all the checks", "href": "model.html"}]
    elif tool == "things":
        place, kind = places[0], first(q, KIND_WORDS)
        pool = [t for t in things() if t["place"] == place and (not season or t["season"] == season) and (not kind or t["kind"] == kind)]
        what = {"eat": "to eat", "day trip": "for a day trip"}.get(kind, "to do")
        if not pool:
            out["text"] = f"Your videos and podcasts don't mention anything {what} in {place}{when} yet."
        else:
            pool.sort(key=lambda t: t["basis"] != "did")  # things a speaker really did come first
            out["text"] = (f"Speakers mention {count(len(pool), 'thing')} {what} in {place}{when}."
                           + (" Here are 6, starting with what they did themselves." if len(pool) > 6 else "")
                           + " An AI picked these from the transcripts, so check opening times and dates.")
            out["rows"] = [{"name": t["name"], "value": tip(t) + ("" if season else f" ({t['season']})")} for t in pool[:6]]
            out["quotes"] = [{"text": t["quote"], "channel": t["channel"], "title": t["title"], "link": t["link"], "date": t["date"], "about": f"{t['name']}, {t['season']}",
                              "outdated": fresh.outdated(t["quote"], t["date"]), "verdict": "did it" if t["basis"] == "did" else "suggested it"} for t in pool[:3]]
        out["links"] = [link(f"Show {place} on the map", place=place, **({"season": season} if season else {}))]
    elif tool == "rank_places":
        pool = [p for p, v in f.places.items() if not ask["country"] or v["country"] == ask["country"]]
        if not pool:
            out["text"] = f"I don't have any scores for {ask['country']} yet."
            return out
        best = {p: max((f.score(p, s, budget) for s in ([season] if season else SEASONS)), key=lambda r: r["p"]) for p in pool}
        top = sorted(best.values(), key=lambda r: -r["p"])[:5]
        out["rows"] = [{"name": r["place"] + ("" if season else f" in {r['season']}"), "value": say(r)} for r in top]
        sure = on_top(sorted(best.values(), key=lambda r: -r["p"]))
        where = f" in {ask['country']}" if ask["country"] else ""
        out["text"] = (f"{top[0]['place']} scores highest{where}{when or ' in ' + top[0]['season']}{money}, but "
                       f"{'it is a clear leader' if sure > .5 else 'the race is close'}: it comes first in {pct(sure)} of simulations.").replace("but it is", "and it is")
        out["quotes"] = quotes(f.matching([top[0]["place"]], top[0]["season"]))
        out["links"] = [link(f"Show {top[0]['place']} on the map", place=top[0]["place"], season=top[0]["season"], **({"country": ask["country"]} if ask["country"] else {}))]
    elif tool in ("rank_seasons", "place", "compare", "problems") and places:
        if tool == "rank_seasons":
            asked = seasons_in(q)
            rows = sorted((f.score(places[0], s, budget) for s in (asked if len(asked) > 1 else SEASONS)), key=lambda r: -r["p"])
            sure = on_top(rows)
            out["rows"] = [{"name": r["season"], "value": say(r)} for r in rows]
            out["text"] = (f"{rows[0]['season'].capitalize()} looks best for {places[0]}{money}. It beats the other options in {pct(sure)} of simulations"
                           f"{', so treat it as a lean, not a rule' if sure < .7 else ''}.")
            season = rows[0]["season"]
        elif tool == "place":
            rows = [f.score(places[0], s, budget) for s in ([season] if season else SEASONS)]
            r = max(rows, key=lambda r: r["p"])
            avg = f.model["average"]
            if season:
                side = "better than" if r["lo"] > avg else "worse than" if r["hi"] < avg else "not clearly different from"
                out["text"] = f"{places[0]} in {season}{money} scores {say(r)}. That's {side} the overall average of {pct(avg)}."
            else:
                out["text"] = f"{places[0]} scores highest in {r['season']}{money}, at {pct(r['p'])}."
                out["rows"] = [{"name": x["season"], "value": say(x)} for x in rows]
        elif tool == "compare":
            rows = [max((f.score(p, s, budget) for s in ([season] if season else SEASONS)), key=lambda r: r["p"]) for p in places]
            rows.sort(key=lambda r: -r["p"])
            out["rows"] = [{"name": r["place"] + ("" if season else f" in {r['season']}"), "value": say(r)} for r in rows]
            if len(rows) == 1:
                out["text"] = f"I only recognised {places[0]}, so there's nothing to compare it with."
            else:
                sure = on_top(rows)
                out["text"] = (f"{rows[0]['place']} comes out ahead{when}{money}, winning {pct(sure)} of simulations."
                               + (" That's close to a coin flip, so pick the one you'd enjoy more." if sure < 1 / len(rows) + .15 else ""))
        else:
            pool = [c for c in f.matching(places, season) if c["friction_tags"]]
            tally = {}
            for c in pool:
                for t in c["friction_tags"]:
                    tally[t] = tally.get(t, 0) + 1
            out["rows"] = [{"name": t.replace("_", " ").capitalize(), "value": count(n)} for t, n in sorted(tally.items(), key=lambda x: -x[1])[:5]]
            out["text"] = (f"These problems come up most in clips about {places[0]}{when}. The tags are keyword guesses unless you corrected them." if tally
                           else f"No clips mention a problem in {places[0]}{when}. That's thin evidence, not a clean bill of health.")
            out["quotes"] = quotes([c for c in pool if c["viable"] < 1])
        out["quotes"] = out["quotes"] or ([] if tool == "problems" else quotes(f.matching([rows[0]["place"]], season)))
        out["links"] = [link(f"Show {places[0]} on the map", place=places[0], **({"season": season} if season else {}))]
        if tool == "compare" and len(places) > 1:
            out["links"] = [link("Put them on the map as a route", route=places, **({"season": season} if season else {}))]
        if unknown:
            out["text"] += f" I don't have scores for {', '.join(unknown)}."
    else:  # evidence, or a problem with no place named
        found, n = f.find(q, f.matching(places, season, budget))
        out["quotes"] = quotes(found, 3, ranked=True)
        out["text"] = (f"{count(n)} may cover this{' in ' + ' or '.join(places) if places else ''}{when}. {'Here are the closest, so check they fit' if n > 1 else 'Check that it fits'} your question." if found
                       else f"No clips cover that. {CAN}")
        ask = out["ask"] = {**ask, "tool": "evidence"}
    return out
