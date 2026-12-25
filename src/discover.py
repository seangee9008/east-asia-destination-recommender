"""Find Japan episodes and propose them for approval. Reads public listings only; downloads no media.

  python src/discover.py            # writes data/proposed_episodes_<time>.csv and prints it
"""
from __future__ import annotations

import argparse
import html
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

import pandas as pd

from features import PLACES, SEASON_MONTHS, first_match, month_of
from ingest import bot_check, caption_type, list_rss, load_config, reject_reason, youtube_info
from schema import DATA, SEASONS

JAPAN = {d: rf"\b(?:{p[4]})\b" for d, p in PLACES.items() if p[0] == "Japan"}
JAPAN_RX = re.compile(r"\bjapan(?!ese)\b|🇯🇵|shinkansen|\bjr pass\b|" + "|".join(JAPAN.values()), re.I)
TRIP_RX = re.compile(r"\btrips?\b|travel|itinerary|\b\d+[- ]?(?:\w+ )?(?:days?|weeks?)\b|\ba week in\b|vacation|visit|tourist|explor|journey|adventure"
                     r"|backpack|cycl|hik(?:e|ing)|\bonsen\b|\bferry\b|\bguide\b|van ?life|getaway", re.I)
ADVICE_RX = re.compile(r"mistake|avoid|\btips?\b|before you (?:go|visit)|know before|worth it|honest|regret|overrated|underrated"
                       r"|don'?t (?:go|visit|do)|wish i knew|crowd|no tourists|lessons", re.I)
PROBLEM_RX = re.compile(r"mistake|regret|wrong|avoid|overrated|worst|honest|worth it|disappoint|\breality\b|\bhate|struggl|problem"
                        r"|nightmare|disaster|fail|crowd|too hot|\bheat\b|typhoon|rain(?:y|ed)?\b|don'?t (?:go|visit|do)|wish (?:i|we) knew", re.I)
LIST_RX = re.compile(r"\btop[ -]?(?:\d+|ten|five)\b|\bbest \d+\b|tier list|\branking\b"
                     r"|\b\d+\+? (?:\w+[ -]){0,3}(?:things|places|spots|tips|mistakes|reasons|foods?|facts|hacks|ways|rules|secrets|gems)\b", re.I)
OFF_TOPIC_RX = re.compile(
    r"no talking|ambien|asmr|walking tour|\bwalk(?:ing)?\b.*\b4k\b|\b4k\b.*\bwalk|relaxing|\blo-?fi\b|\bmusic\b|scenic drive"
    r"|business class|airlines?\b|airways|flight review|\banime\b|\bmanga\b|gaming|documentary|history of|\bnews\b|politic|crime|abandoned"
    r"|\bmov(?:e|ed|ing) to\b|\bliving in\b|\bi live\b|\bjobs?\b|salary|parenting|wildfire|earthquake|teach|learn japanese|podcast for learners|real estate|akiya"
    r"|\bcompilation\b|full movie|livestream|\blive\b|reacts?\b|street food|\bhauls?\b", re.I)
ABROAD_RX = re.compile(r"korea|seoul|busan|china|shanghai|taiwan|taipei|thailand|bangkok|vietnam|hong kong|singapore|bali|europe", re.I)
PROMO_RX = re.compile(r"sponsored by|paid (?:partnership|promotion)|in (?:partnership|collaboration) with|tourism (?:board|organi[sz]ation)"
                      r"|hosted by|#ad\b|complimentary|thank(?:s| you) to .{3,50} for (?:sponsoring|inviting|hosting)", re.I)
SEASON_WORDS = {
    "spring": r"\bspring\b|cherry blossom|sakura|golden week",
    "summer": r"\bsummer\b|rainy season|\bobon\b",
    "autumn": r"\bautumn\b|\bfall (?:trip|in|foliage|colou?rs|leaves|scenery|season)|\bin (?:the )?fall\b|\bkoyo\b",
    "winter": r"\bwinter\b|snow(?:y|iest)?\b|\bski(?:ing)?\b|new year"}


def trip_season(title: str, desc: str, published: date | None) -> tuple[str | None, str]:
    """When the trip happened. A title or description beats the upload date, which is only a guess."""
    for text in (title, desc[:600]):
        month = month_of(text)
        named = [s for s, rx in SEASON_WORDS.items() if re.search(rx, text, re.I)]
        if len(named) == 1:
            return named[0], "stated"
        if not named and month:
            return next(s for s, ms in SEASON_MONTHS.items() if month in ms), "stated"
    if published:
        return next(s for s, ms in SEASON_MONTHS.items() if published.month in ms), "guess from upload date"
    return None, "unknown"


def rate(title: str, desc: str = "") -> tuple[int, list[str], str | None]:
    """(score, reasons, reject). Scores how clearly this is a trip in Japan; length, date and views never count."""
    if LIST_RX.search(title):
        return 0, [], "numbered list"
    if OFF_TOPIC_RX.search(title):
        return 0, [], "off-topic title"
    if not JAPAN_RX.search(title):
        return 0, [], "title does not name Japan"
    if ABROAD_RX.search(title):
        return 0, [], "covers other countries"
    trip, advice = TRIP_RX.search(title), ADVICE_RX.search(title)
    if not trip and not advice:
        return 0, [], "title is not about a trip"
    place = first_match(title, JAPAN)
    head = desc[:600]
    points = [(3, "Japan in title"), (3 if trip else 0, "trip in title"), (2 if advice else 0, "advice in title"),
              (2 if place else 0, f"names {place}"),
              (2 if any(re.search(rx, title, re.I) for rx in SEASON_WORDS.values()) or month_of(title) else 0, "season in title"),
              (1 if JAPAN_RX.search(head) else 0, "Japan in description"), (1 if TRIP_RX.search(head) else 0, "trip in description"),
              (1 if re.search(r"\b(?:I|we|my|our)\b", head) else 0, "first person")]
    return sum(p for p, _ in points), [why for p, why in points if p], None


def search(queries: list[str], per_query: int) -> list[dict]:
    def one(q):
        try:
            return q, youtube_info(f"ytsearch{per_query}:{q}", extract_flat="in_playlist").get("entries") or []
        except Exception as err:
            print(f"  search failed: {q}: {str(err)[:100]}")
            return q, []
    found = {}
    with ThreadPoolExecutor(3) as pool:
        for q, entries in pool.map(one, queries):
            for e in entries:
                ep = found.setdefault(e["id"], {
                    "id": e["id"], "title": e.get("title") or "", "duration": int(e.get("duration") or 0), "kind": "youtube",
                    "channel": e.get("channel") or "", "url": e.get("url") or "", "description": e.get("description") or "", "found_by": []})
                ep["found_by"].append(q)
    return list(found.values())


def details(eps: list[dict], lookups: int = 30, pause: float = 1.5) -> list[dict]:
    """Date, full description and caption type need one request per video. Answers are cached, new requests go
    one at a time, and the first bot check ends them: pushing on would only prolong the block."""
    cache_path = DATA / "discover_cache_v2.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    left, blocked = lookups, False

    def one(ep):
        if ep["id"] in cache:
            return cache[ep["id"]]
        nonlocal left, blocked
        if blocked or left <= 0:
            return None
        left -= 1
        time.sleep(pause)
        try:
            i = youtube_info(ep["url"])
        except Exception as err:
            if bot_check(err):
                blocked = True
                print("  YouTube asked for a bot check, so lookups stopped. Try again in a few hours.")
                return None
            return {"error": str(err)[:120]}
        return {"upload_date": i.get("upload_date"), "description": (i.get("description") or "")[:3000], "duration": i.get("duration"),
                "width": i.get("width"), "height": i.get("height"), "captions": caption_type(i), "title": i.get("title"),
                "channel": i.get("channel")}
    got = [one(ep) for ep in eps]
    out = []
    for ep, i in zip(eps, got):
        if i is None:
            continue
        if "error" in i:
            print(f"  skipped {ep['title'][:60]}: {i['error']}")
            continue
        cache[ep["id"]] = i
        d = i["upload_date"]
        out.append({**ep, **{k: v for k, v in i.items() if v is not None and k != "upload_date"}, "captions": i["captions"],
                    "date": date(int(d[:4]), int(d[4:6]), int(d[6:])) if d else None})
    DATA.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False))
    return out


def judge(ep: dict) -> dict:
    """Hard rules first (length, Shorts, dates), then relevance."""
    desc = html.unescape(re.sub(r"<[^>]+>", " ", ep.get("description") or ""))
    score, why, reject = rate(ep["title"], desc)
    season, basis = trip_season(ep["title"], desc, ep.get("date"))
    region = first_match(ep["title"], JAPAN) or first_match(desc[:600], JAPAN) or "several / unstated"
    return {**ep, "score": score, "why": why, "reject": reject_reason(ep, {}) or reject, "season": season, "season_basis": basis,
            "region": region, "sponsored": int(bool(PROMO_RX.search(desc)))}


def choose(eps: list[dict], per_season: int, per_channel: int = 2, per_region: int = 2, problems: int = 2) -> list[dict]:
    """Clearest first within each season, limiting repeats of a channel or (per season) a region.
    The first `problems` picks per season go to episodes about what went wrong, or labels would be nearly all 1."""
    picked, channels = [], {}
    rank = lambda e: (-e["score"], e["season_basis"] != "stated", e["sponsored"], "unchecked" in (e.get("captions") or ""),
                      e.get("captions") != "creator captions", e["id"])  # noqa: E731
    pools = {s: sorted((e for e in eps if e["season"] == s), key=rank) for s in SEASONS}
    regions = {s: {} for s in SEASONS}
    for n in range(per_season):  # one per season per round, so no season uses up the good channels
        for s in SEASONS:
            pool = pools[s]
            if n < problems:  # stable sort: problem episodes with a stated season come first
                pool = sorted(pool, key=lambda e: (not PROBLEM_RX.search(e["title"]), e["season_basis"] != "stated"))
            for e in pool:
                if channels.get(e["channel"], 0) < per_channel and regions[s].get(e["region"], 0) < per_region:
                    picked.append(e)
                    pools[s].remove(e)
                    channels[e["channel"]] = channels.get(e["channel"], 0) + 1
                    regions[s][e["region"]] = regions[s].get(e["region"], 0) + 1
                    break
    return picked


def pinned_and_podcasts(cfg: dict) -> tuple[list[dict], list[dict]]:
    pinned, pods = [], []
    for src in cfg["sources"]:
        if src["country"] != "Japan" or src["kind"] != "rss":
            continue
        try:
            eps = list_rss(src, 400)
        except Exception as err:
            print(f"  listing failed: {src['name']}: {str(err)[:100]}")
            continue
        for ep in eps:
            ep = judge({**ep, "kind": "rss", "channel": src["name"], "source_id": src["id"], "found_by": ["podcast feed"],
                        "captions": "Whisper (audio)"})
            if src.get("smoke_title") and re.search(src["smoke_title"], ep["title"], re.I) and not reject_reason(ep, {}):
                pinned.append({**ep, "reject": None, "why": ["required episode"]})
            else:
                pods.append(ep)
    return pinned[:1], pods


def main(args) -> None:
    cfg = load_config()
    found = DATA / f"discover_search_{date.today()}.json"
    raw = json.loads(found.read_text()) if found.exists() else search(cfg["search"]["queries"], args.per_query)
    DATA.mkdir(parents=True, exist_ok=True)
    found.write_text(json.dumps(raw, ensure_ascii=False))
    quick = [{**e, "score": rate(e["title"], e["description"])[0]} for e in raw
             if e["duration"] >= 1200 and not rate(e["title"], e["description"])[2]]
    quick.sort(key=lambda e: (-e["score"], e["id"]))
    hard = [e for e in quick if PROBLEM_RX.search(e["title"])][:40]
    quick = hard + [e for e in quick if e not in hard]
    print(f"{len(raw)} search results, {len(quick)} pass the title and length rules, at most {args.lookups} new lookups")
    judged = [judge(e) for e in details(quick, args.lookups)]
    for e in judged:
        if not e["reject"] and not e["captions"]:
            e["reject"] = "no English speech to caption"
    pinned, pods = pinned_and_podcasts(cfg)
    if not pinned:
        print("WARNING: the required Trash Taste episode was not found")
    ok = [e for e in judged + pods if not e["reject"]]
    print("rejected:", pd.Series([e["reject"] for e in judged if e["reject"]], dtype=str).value_counts().to_dict())
    picks = pinned + choose(ok, args.per_season)
    rows = [{"approve": "", "title": e["title"], "channel": e["channel"], "date": e["date"], "minutes": e["duration"] // 60,
             "link": e["url"], "why": "; ".join(e["why"]), "score": e["score"], "season": e["season"], "season_basis": e["season_basis"],
             "region": e["region"], "transcript": e["captions"], "sponsored": e["sponsored"], "kind": e["kind"], "id": e["id"],
             "source_id": e.get("source_id", ""), "found_by": " | ".join(e["found_by"])} for e in picks]
    path = DATA / f"proposed_episodes_{datetime.now():%Y%m%d_%H%M%S}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    for i, r in enumerate(rows, 1):
        print(f"{i:2} [{r['season']}/{r['season_basis'][:6]}|{r['region']}|{r['transcript']}|sp{r['sponsored']}|{r['score']}] {r['title']} | "
              f"{r['channel']} | {r['date']} | {r['minutes']}m | {r['link']}")
    print(f"\n{len(ok)} eligible, {len(rows)} proposed in {path}. Nothing was downloaded.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-query", type=int, default=25)
    p.add_argument("--lookups", type=int, default=30, help="most new videos to look up per run")
    p.add_argument("--per-season", type=int, default=6)
    main(p.parse_args())
