"""Turn raw transcripts into reviewed, typed clips.

  python src/features.py draft --stage smoke   # transcribe, slice, suggest tags -> data/review_smoke.csv
  (fill in `viable` and fix tags in that CSV; delete the text in `keep` to drop a clip)
  python src/features.py build --stage smoke   # sentiment + anchors -> Parquet + DuckDB, then the gate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from schema import (BUDGETS, DATA, FRICTION, REGION_TIERS, SEASONS, STAGES, STYLES, center_sentiment, connect,
                    create_views, export_parquet, make_temporal_splits, print_gate, review_lock, run_gate, save_review, table_for,
                    write_clips)
from transcribe import low_confidence

MAX_CLIPS = 15          # per episode
WINDOW_WORDS = 90       # about 35 seconds of speech
CARRY_SEC = 90          # how long a named place still applies to later sentences (marked "inferred")
GAP_SEC = 20            # a longer silence, or a dropped segment, ends the clip so every quote stays continuous

# destination -> (country, region_tier, lat, lon, aliases). Extend this as sources mention new places.
PLACES = {
    "Tokyo": ("Japan", "major_hub", 35.68, 139.69, "tokyo|shinjuku|shibuya|asakusa|akihabara"),
    "Kyoto": ("Japan", "major_hub", 35.01, 135.77, "kyoto|arashiyama|gion|fushimi inari"),
    "Osaka": ("Japan", "major_hub", 34.69, 135.50, "osaka|dotonbori|namba|umeda"),
    "Hokkaido": ("Japan", "rural_nature", 43.06, 141.35, "hokkaido|sapporo|niseko|furano|hakodate|otaru|biei|asahikawa|kushiro|shiretoko|nemuro"),
    "Tohoku": ("Japan", "rural_nature", 38.27, 140.87, "tohoku|tōhoku|sendai|aomori|akita|yamagata|iwate|morioka|matsushima|fukushima|hirosaki|ginzan"),
    "Kyushu": ("Japan", "secondary_city", 33.59, 130.40, "kyushu|fukuoka|hakata|kagoshima|kumamoto|beppu|nagasaki|yufuin|miyazaki"),
    "Hokuriku": ("Japan", "secondary_city", 36.56, 136.66, "hokuriku|kanazawa|toyama|fukui|noto"),
    "Hiroshima": ("Japan", "secondary_city", 34.39, 132.46, "hiroshima|miyajima|onomichi|tomonoura"),
    "Okinawa": ("Japan", "rural_nature", 26.21, 127.68, "okinawa|naha|ishigaki"),
    "Nagano": ("Japan", "rural_nature", 36.65, 138.18, "nagano|hakuba|matsumoto|kamikochi|karuizawa|nozawa"),
    "Shikoku": ("Japan", "rural_nature", 33.84, 132.77, "shikoku|matsuyama|kochi|takamatsu|tokushima|naoshima|iya valley|dogo onsen"),
    "San'in": ("Japan", "rural_nature", 35.47, 133.05, "san'?in|tottori|shimane|izumo taisha|matsue"),
    "Takayama": ("Japan", "secondary_city", 36.14, 137.25, "takayama|shirakawa-?go|gifu|gujo"),
    "Nara": ("Japan", "secondary_city", 34.69, 135.80, "nara|yoshino"),
    "Ibaraki": ("Japan", "secondary_city", 36.34, 140.45, "ibaraki|mito|hitachi seaside"),
    "Niigata": ("Japan", "secondary_city", 37.92, 139.04, "niigata|myoko|yuzawa"),
    "Hakone": ("Japan", "rural_nature", 35.23, 139.11, "hakone"),
    "Mount Fuji": ("Japan", "rural_nature", 35.50, 138.76, "mount fuji|mt\\.? fuji|kawaguchiko|fujiyoshida|chureito|fujikyu|oishi park"),
    "Seoul": ("South Korea", "major_hub", 37.57, 126.98, "seoul|hongdae|gangnam|myeongdong|itaewon"),
    "Busan": ("South Korea", "major_hub", 35.18, 129.08, "busan|haeundae"),
    "Jeju": ("South Korea", "rural_nature", 33.50, 126.53, "jeju|hallasan|seogwipo"),
    "Gyeongju": ("South Korea", "secondary_city", 35.86, 129.22, "gyeongju"),
    "Jeonju": ("South Korea", "secondary_city", 35.82, 127.15, "jeonju"),
    "Gangwon": ("South Korea", "rural_nature", 37.75, 128.88, "gangwon|gangneung|sokcho|seoraksan|pyeongchang"),
    "Cheongju": ("South Korea", "secondary_city", 36.64, 127.49, "cheongju"),
    "Beijing": ("China", "major_hub", 39.90, 116.41, "beijing|forbidden city|badaling|mutianyu"),
    "Shanghai": ("China", "major_hub", 31.23, 121.47, "shanghai|the bund"),
    "Yunnan": ("China", "rural_nature", 25.04, 102.72, "yunnan|kunming|dali|lijiang|shangri-la|yuanyang"),
    "Sichuan": ("China", "secondary_city", 30.57, 104.07, "sichuan|chengdu|jiuzhaigou|leshan|daliangshan"),
    "Chongqing": ("China", "secondary_city", 29.56, 106.55, "chongqing"),
    "Shaanxi": ("China", "secondary_city", 34.34, 108.94, "shaanxi|xi'?an\\b|terracotta|huashan"),
    "Fujian": ("China", "secondary_city", 24.48, 118.09, "fujian|xiamen|fuzhou|tulou|quanzhou"),
    "Guangxi": ("China", "rural_nature", 25.27, 110.29, "guangxi|guilin|yangshuo"),
    "Xinjiang": ("China", "rural_nature", 43.83, 87.62, "xinjiang|urumqi|kashgar|turpan"),
}
MONTHS = {m: i for i, m in enumerate("january february march april may june july august september october "
                                     "november december".split(), 1)}
SEASON_MONTHS = {"spring": [3, 4, 5], "summer": [6, 7, 8], "autumn": [9, 10, 11], "winter": [12, 1, 2]}
SEASON_RX = {
    "spring": r"\bspring(?!s)\b|cherry blossom|sakura|golden week|yellow dust",
    "summer": r"\bsummer\b|rainy season|monsoon|jangma|\bobon\b",
    "autumn": r"\bautumn\b|fall (?:foliage|colou?rs|leaves)|in the fall|chuseok",
    "winter": r"\bwinter\b|ski season|seollal|spring festival|chinese new year|lunar new year"}
FRICTION_RX = {
    "crowds": r"crowd|packed|overtourism|queue|line up|lined up|too many (?:people|tourists)|shoulder to shoulder",
    "heat_humidity": r"humid|heat ?stroke|sweltering|boiling|so hot|too hot|\bheat\b|sweat",
    "rain_typhoon": r"typhoon|rainy|monsoon|pouring|downpour|flood",
    "cold_snow": r"freezing|snowed|blizzard|icy|so cold|too cold|snowstorm",
    "air_quality": r"yellow dust|fine dust|smog|air quality|\baqi\b|pm ?2\.5",
    "transit_gap": r"last (?:train|bus)|no (?:train|bus)|once (?:an hour|a day)|missed (?:the|my|our) (?:train|bus)|rent a car|need a car|transfers?\b|hours? (?:by|on the) bus",
    "booking_wall": r"sold out|reserv|book(?:ed|ing)? (?:in advance|ahead|weeks|months)|timed entry|time slot|lottery|12306",
    "payment_app": r"alipay|wechat pay|cash only|foreign card|card (?:was|got) (?:declined|rejected)|t-?money|wowpass|suica|pasmo|ic card|qr code",
    "language_signage": r"no english|language barrier|translat|couldn'?t read|signs? (?:are|were) (?:only )?in",
    "cost_spike": r"expensive|overpriced|price (?:hike|doubled|went up)|double the price|surge|rip-?off",
    "closure": r"\bclosed\b|shut down|under construction|out of season|not running|suspended"}
CAVEAT_RX = re.compile(r"\b(avoid|unless|except|packed|brutal|overrated|closed|sold out|skip|queues?|exhausting)\b", re.I)
# Smooth trips rarely use friction words. Without this, slicing would keep mostly failures and bias the labels.
SMOOTH_RX = re.compile(r"\b(easy|easily|smooth(?:ly)?|no (?:queue|line|wait|problem|crowds?)|quiet|empty|uncrowded|on time"
                       r"|worth it|comfortable|convenient|walked right in|recommend|perfect (?:weather|time)|worked fine)\b", re.I)
# How it turned out, good or bad, in plain words.
OUTCOME_RX = re.compile(r"\b(?:what a view|loved|so worth|hated|sucks|sucked|nightmare|never again|never want to|disappoint\w*|regret\w*|cancell?ed"
                        r"|overrated|underrated|dangerous|really bad|terrible|awful)\b", re.I)
CONCRETE_RX = re.compile(
    r"\b\d{1,2}:\d{2}\b|\b\d{1,2} ?(?:am|pm)\b|[¥₩$€]\s?\d[\d,.]*|\b\d[\d,.]*\s?(?:yen|won|yuan|rmb|dollars|bucks)\b"
    r"|\b\d+\s?(?:degrees|°|celsius|minutes?|hours?|days?|weeks?|months?|km|kilomet\w+|stops?|flights? of stairs)"
    r"|\b(?:suica|pasmo|icoca|t-?money|wowpass|naver|kakao|alipay|wechat|12306|trip\.com|klook|korail|didi|ktx|srt"
    r"|itx|shinkansen|jr pass|nozomi|hikari|g-train|maglev|limited express|smartex)\b"
    r"|\b\w+ (?:line|station|terminal)\b", re.I)
VAGUE_RX = re.compile(r"\b(magical|vibes?|amazing|incredible|beautiful|stunning|awesome|insane|breathtaking|hidden gem)\b", re.I)
AD_RX = re.compile(r"sponsor(?:ed|ing)?|promo code|use code|link in the description|percent off|% off|free trial"
                   r"|tourism (?:board|organi[sz]ation)|hosted (?:stay|us)|complimentary|paid partnership", re.I)
BUDGET_RX = {"budget": r"hostel|cheap|budget|dorm|convenience store|capsule hotel|guesthouse",
             "splurge": r"luxury|splurge|ryokan|five.star|first class|green car|gran ?class"}
STYLE_RX = {"family": r"\bkids?\b|children|stroller|toddler|my parents|elderly",
            "transit": r"train|bus|subway|station|transfer|ktx|shinkansen|metro",
            "slow": r"slow|walk(?:ed|ing)?|stairs|exhaust|wander"}

# Months when domestic holidays normally hit. Seollal, Spring Festival and Chuseok follow the lunar
# calendar, so both months they can fall in are flagged.
PEAK_MONTHS = {"Japan": {1, 4, 5, 8, 12}, "South Korea": {1, 2, 9, 10}, "China": {1, 2, 7, 8, 10}}

# A clip must describe doing something on a trip, or advise a traveller, and be about travel at all.
EXPERIENCE_RX = re.compile(
    r"\b(?:i|we|they)(?:'ve|'re|'m| have| had| are| am| were| was)?(?: \w+){0,2} (?:went|go(?:ing)?|gone|visit(?:ed|ing)?|took|tak(?:e|ing)|tried"
    r"|stay(?:ed|ing)?|walk(?:ed|ing)?|arriv(?:ed|ing)|rode|rid(?:e|ing)|dr(?:ove|ive|iving)|queued|wait(?:ed|ing)?|booked|landed|head(?:ed|ing)?"
    r"|hik(?:ed|ing)|cycled|cycling|climbed|explor(?:ed|ing)|travel(?:l?ed|l?ing)|made it|got (?:to|off|on|there)|transfer|checked)\b"
    r"|\b(?:let'?s (?:go|head|ride|take)|first time (?:in|visiting|we)|made it to|on our way|our (?:first|next|last) stop|heading (?:to|back))\b", re.I)
ADVICE_RX = re.compile(
    r"\b(?:recommend|avoid|make sure|don'?t (?:go|come|bother|expect|forget|visit)|you (?:should|can|could|need|have to|don'?t|will|won'?t|want|might)"
    r"|you'?(?:ll|d|re)|if you(?:'re| are| want| go| visit| plan)|worth (?:it|visiting|going|the)|skip|best (?:time|way)|(?:bad|good|worst) time to"
    r"|plan (?:ahead|for)|book (?:ahead|early|in advance)|(?:would|wouldn'?t) (?:go|do|come))\b", re.I)
# "Kanazawa in winter was quiet and easy": a verdict counts too, when the clip names the place.
VERDICT_RX = re.compile(
    r"\b(?:was|is|were|are|it'?s|felt|gets|got)(?: \w+){0,3} (?:quiet|easy|crowded|uncrowded|packed|empty|cheap|cheaper|expensive|hot|cold|humid|freezing"
    r"|worth|perfect|busy|smooth|closed|brutal|exhausting|comfortable|convenient|overrated|underrated|dangerous|slippery|miserable)\b", re.I)
TRAVEL_RX = re.compile(
    r"\b(?:trips?|travel\w*|tourists?|visit\w*|trains?|shinkansen|bus(?:es)?|ferr(?:y|ies)|flights?|airports?|stations?|hotels?|hostels?|ryokans?|onsens?"
    r"|temples?|shrines?|castles?|parks?|mountains?|trails?|hik\w+|beach\w*|islands?|villages?|town|city|views?|scenery|crowd\w*|queues?|rental|rent a car"
    r"|driv\w+|road|itinerary|sightsee\w*|weather|degrees|snow\w*|heat|season|festival|market|museum|tickets?|reservations?|ropeway|pagoda|stadium)\b", re.I)
AD_DROP_RX = re.compile(
    r"promo code|use (?:the )?code|link in (?:the )?(?:description|bio)|percent off|% off|free trial|terms (?:and conditions )?apply|brought to you by"
    r"|today'?s sponsor|this (?:episode|video) is sponsored|download the app|sign up (?:at|today|now)|\b\w+\.com\b|dot com|subscribe|patreon|merch\b"
    r"|buy (?:the|my|our) book|(?:my|our) (?:travel agency|own tours?)|coca-cola|ice cold|carvana", re.I)
HISTORY_RX = re.compile(
    r"\b(?:1[0-9]{3}s?|(?:\d+(?:st|nd|rd|th)|\w+) century|edo period|meiji|kamakura period|samurai|shogun\w*|emperor|dynasty|feudal"
    r"|world war|wwii|was (?:built|founded|established|constructed)|centuries|hundreds of years|generations?|legend(?:ary)?)\b", re.I)
NEWS_RX = re.compile(r"\b(?:according to|authorities|police|government|minister|announced|reported|installed|arrested|survey|per ?cent of|researchers)\b", re.I)
ELSEWHERE_RX = re.compile(r"\b(?:laos|thailand|bangkok|malaysia|indonesia|bali|vietnam|cambodia|korea|seoul|jeju|china|shanghai|taiwan|taipei|singapore"
                          r"|hong kong|philippines|india|london|england|the uk|paris|france|italy|germany|america|new york|australia|europe|switzerland)\b", re.I)


def drop_reason(text: str, place_in_clip: bool) -> str | None:
    """Why a clip is not worth a person's time. One reason each, checked in this order."""
    if AD_DROP_RX.search(text):
        return "ad or self-promotion"
    if ELSEWHERE_RX.search(text) and not place_in_clip:
        return "about another country"
    did, tip = bool(EXPERIENCE_RX.search(text)), bool(ADVICE_RX.search(text))
    if len(HISTORY_RX.findall(text)) >= 2 and not tip:
        return "history"
    if len(NEWS_RX.findall(text)) >= 2 or len(re.findall(r"\b\d+ ?(?:%|per ?cent)", text)) >= 3:  # a news story or a survey
        return "news"
    if place_in_clip and VERDICT_RX.search(text):
        return None
    topics = {m.lower() for m in TRAVEL_RX.findall(text)}
    if len(topics) < (1 if place_in_clip else 2):
        return "banter: hardly mentions travel"
    if not did and not tip:
        return "no experience or advice"
    return None


REVIEW_COLS = ["keep", "viable", "country", "destination", "region_tier", "season", "month", "budget", "style",
               "friction_tags", "local_or_repeat", "sponsored", "quote_text", "channel_or_pub", "title",
               "source_url", "start_sec", "publish_date", "duration_sec", "source_type",
               "episode_or_article_id", "clip_id", "clip_link", "transcript_type", "destination_basis", "season_basis",
               "label_from"]


def first_match(text: str, patterns: dict, default=None):
    return next((k for k, rx in patterns.items() if re.search(rx, text, re.I)), default)


def place_in(text: str, places: dict) -> str | None:
    """The place named most often, then earliest. Whole words only: "gion" must not match "region"."""
    hits = {d: [m.start() for m in re.finditer(rf"\b(?:{rx})\b", text, re.I)] for d, rx in places.items()}
    hits = {d: h for d, h in hits.items() if h}
    return min(hits, key=lambda d: (-len(hits[d]), hits[d][0])) if hits else None


def clip_link(url: str, start) -> str:
    """Timestamped on YouTube and on direct audio files. Podcast pages have no time links."""
    if start is None or pd.isna(start):
        return url
    if re.search(r"youtube\.com/watch|youtu\.be/", url):
        return f"{url}{'&' if '?' in url else '?'}t={int(start)}s"
    return f"{url}#t={int(start)}" if re.search(r"\.mp3(?:\?|$)", url) else url


def specificity(text: str) -> float:
    """Concrete tokens minus vague ones, per 100 words, scaled so 10 per 100 = 1.0."""
    words = max(len(text.split()), 1)
    raw = len(CONCRETE_RX.findall(text)) - len(VAGUE_RX.findall(text))
    return float(np.clip(raw / words * 10, 0, 1))


def caveat_rate(text: str) -> float:
    return len(CAVEAT_RX.findall(text)) / max(len(text.split()), 1) * 100


def month_of(text: str) -> int | None:
    # "may" and "march" are also ordinary words, so those two need a preposition.
    for name, i in MONTHS.items():
        rx = rf"\b(?:in|early|mid|late|during|of) {name}\b" if name in ("may", "march") else rf"\b{name}\b"
        if re.search(rx, text, re.I):
            return i
    return None


def season_of(text: str, month: int | None) -> str | None:
    if month:
        return next(s for s, ms in SEASON_MONTHS.items() if month in ms)
    return first_match(text, SEASON_RX)


def spoken(text: str) -> str:
    """Remove caption marks that nobody said: [Music], >>, and the lone "Heat." YouTube writes when it hears music."""
    text = " ".join(re.sub(r"\[\s*[\w ]{1,20}\s*\]|>>", " ", text).split())
    return "" if re.fullmatch(r"(?:heat[.,!]?\s*)+", text, re.I) else text


def windows(meta: dict) -> list[dict]:
    """Continuous stretches of speech. Prefers to stop at the end of a sentence."""
    if meta["source_type"] == "article":
        units = [{"start": None, "text": p.strip()} for p in meta["text"].split("\n") if len(p.split()) >= 5]
    else:
        units = [{**u, "text": t} for u in meta.get("segments") or [] if (t := spoken(u["text"]))]
    out, buf, start, n, last_end = [], [], None, 0, None

    def flush():
        nonlocal buf, n
        if n >= 25:
            out.append({"start": start, "end": last_end, "text": " ".join(buf)})
        buf, n = [], 0
    for u in units:
        gap = u["start"] is not None and last_end is not None and u["start"] - last_end > GAP_SEC
        if gap or low_confidence(u):
            flush()
        if low_confidence(u):
            continue
        if not buf:
            start = u["start"]
        buf.append(u["text"])
        n += len(u["text"].split())
        last_end = u.get("end")
        if n >= WINDOW_WORDS + 30 or (n >= WINDOW_WORDS - 20 and re.search(r"[.?!][\"')]*$", u["text"])):
            flush()
    flush()
    return out


def transcript_type(meta: dict) -> str:
    if meta["source_type"] == "article":
        return "article"
    return meta.get("transcript_type") or ("whisper" if meta.get("audio_path") else "unknown")


def slice_episode(meta: dict, why_dropped: dict | None = None) -> list[dict]:
    """Keep windows that are about a place in the country and describe a trip or advise a traveller."""
    places = {d: p[4] for d, p in PLACES.items() if p[0] == meta["country"]}
    titled = [d for d, rx in places.items() if re.search(rf"\b(?:{rx})\b", meta["title"], re.I)]
    last_place, last_at, found = None, None, []
    for i, w in enumerate(windows(meta)):
        text, at = w["text"], w["start"] if w["start"] is not None else i * 40
        here, basis = place_in(text, places), "stated"
        if here:
            last_place, last_at = here, (w["end"] if w["end"] is not None else at)
        elif ELSEWHERE_RX.search(text) and meta["country"] == "Japan":
            last_place = None  # the talk has moved abroad, so do not carry the old place on
        elif last_place and at - last_at <= CARRY_SEC:
            here, basis = last_place, "inferred"
        elif len(titled) == 1:
            here, basis = titled[0], "inferred"
        tags = [t for t, rx in FRICTION_RX.items() if re.search(rx, text, re.I)]
        spec = specificity(text)
        signal = bool(tags) or bool(SMOOTH_RX.search(text)) or bool(OUTCOME_RX.search(text))
        reason = drop_reason(text, basis == "stated" and bool(here)) or (None if here else "no place in Japan") or (
            None if signal or spec >= 0.3 else "nothing concrete, good or bad")
        if reason:
            if why_dropped is not None:
                why_dropped[reason] = why_dropped.get(reason, 0) + 1
            continue
        # The title says when the trip happened; a month in passing ("added in March 2025") may not.
        month, season, season_basis = month_of(text), meta.get("episode_season"), "episode title"
        if season:
            month = month if month in SEASON_MONTHS[season] else None
        else:
            season, season_basis = season_of(text, month), "clip"
        start = None if w["start"] is None else int(w["start"])
        key = f"{meta['episode_or_article_id']}|{start}|{text[:80]}"
        found.append({
            "clip_id": hashlib.sha1(key.encode()).hexdigest()[:16], "keep": "y", "viable": None,
            "country": meta["country"], "destination": here, "region_tier": PLACES[here][1],
            "season": season, "month": month, "budget": first_match(text, BUDGET_RX, "mid"),
            "style": first_match(text, STYLE_RX, "solo"), "friction_tags": "|".join(tags),
            "local_or_repeat": meta["local_or_repeat"],
            "sponsored": max(int(meta["sponsored"]), int(bool(AD_RX.search(text)))),
            "quote_text": text, "channel_or_pub": meta["channel_or_pub"], "title": meta["title"],
            "source_url": meta["source_url"], "start_sec": start, "publish_date": str(meta["publish_date"])[:10],
            "duration_sec": meta["duration_sec"], "source_type": meta["source_type"],
            "episode_or_article_id": meta["episode_or_article_id"], "clip_link": clip_link(meta["source_url"], start),
            "transcript_type": transcript_type(meta), "destination_basis": basis, "season_basis": season_basis if season else "",
            "label_from": "", "_rank": spec + 0.15 * signal + 0.1 * (basis == "stated")})
    return dedupe(found)[:MAX_CLIPS]


def dedupe(clips: list[dict], threshold: float = 0.6) -> list[dict]:
    """Best clips first; drop any that mostly repeat one already kept from the same episode."""
    clips = sorted(clips, key=lambda c: -c["_rank"])
    if len(clips) < 2:
        return clips
    from sklearn.feature_extraction.text import TfidfVectorizer
    x = TfidfVectorizer().fit_transform([c["quote_text"] for c in clips])
    sim, kept = (x @ x.T).toarray(), []
    for i in range(len(clips)):
        if all(sim[i, j] < threshold for j in kept):
            kept.append(i)
    return [clips[i] for i in kept]


def missing_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Rows without an exact quote, channel, title, date or working kind of link."""
    text = df[["quote_text", "channel_or_pub", "title", "publish_date", "clip_link"]].fillna("").astype(str)
    bad = (text.apply(lambda c: c.str.strip()) == "").any(axis=1) | ~text.clip_link.str.startswith("http")
    bad |= ~text.publish_date.str.match(r"\d{4}-\d\d-\d\d")
    bad |= text.clip_link.str.contains("youtube.com/watch") & ~text.clip_link.str.contains(r"[?&]t=\d+s$")
    return df[bad]


REVIEWED = ["viable", "destination", "region_tier", "season", "month", "budget", "style", "friction_tags", "local_or_repeat", "sponsored"]


def carry_labels(new: pd.DataFrame, old: pd.DataFrame, max_shift: int = 30, seen=()) -> tuple[pd.DataFrame, list[dict]]:
    """Copy a person's earlier labels onto the same words in the same episode. Returns (clips, labels not carried).
    A clip lasts about 35 seconds, so one starting more than 30 seconds away is mostly different speech."""
    words = lambda s: re.findall(r"[a-z0-9']+", str(s).lower())  # noqa: E731
    new, lost = new.copy(), []
    old = old[(old.keep.str.strip() != "") & (old.viable.str.strip() != "")]
    if "label_by" in old:
        old = old[old.label_by != "ai_estimate"]
    for r in old.itertuples():
        same = new[(new.episode_or_article_id == r.episode_or_article_id) & (new.label_from == "")]
        near = same[(pd.to_numeric(same.start_sec) - float(r.start_sec)).abs() <= max_shift]
        if near.empty:
            known = r.episode_or_article_id in {*seen, *new.episode_or_article_id}
            why = "the new rules made no clip from that part" if known else "episode not in this run"
            lost.append({"clip_id": r.clip_id, "viable": r.viable, "destination": r.destination, "why": why, "quote": r.quote_text})
            continue
        a = set(words(r.quote_text))
        share = near.quote_text.map(lambda q: len(a & set(words(q))) / max(1, min(len(a), len(set(words(q))))))
        if share.max() < 0.6:
            lost.append({"clip_id": r.clip_id, "viable": r.viable, "destination": r.destination, "quote": r.quote_text,
                         "why": f"the nearest new clip shares only {share.max():.0%} of its words"})
            continue
        for col in REVIEWED:
            new[col] = new[col].astype(object)
            new.loc[share.idxmax(), col] = getattr(r, col)
        new.loc[share.idxmax(), "label_from"] = r.clip_id
    return new, lost


def draft(args) -> None:
    import transcribe
    transcribe.run(args.stage)
    metas = sorted((DATA / "raw" / args.stage).glob("*/*.meta.json"))
    if not metas:
        sys.exit(f"Nothing in data/raw/{args.stage}. Run ingest.py fetch first.")
    rows, dropped, seen = [], {}, set()
    for path in metas:
        meta = json.loads(path.read_text())
        clips = slice_episode(meta, dropped)
        seen.add(meta["episode_or_article_id"])
        print(f"  {len(clips):3} clips  {meta['channel_or_pub']}: {meta['title'][:60]}")
        rows += clips
    print("  left out:", ", ".join(f"{v} {k}" for k, v in sorted(dropped.items(), key=lambda x: -x[1])))
    if not rows:
        sys.exit("No usable clips. Check the transcripts, or add places to PLACES.")
    new = pd.DataFrame(rows)[REVIEW_COLS].astype(object)
    new = new.where(new.notna(), "")
    with review_lock():
        merge_draft(new, args, seen)


def merge_draft(new: pd.DataFrame, args, seen=()) -> None:
    path = DATA / f"review_{args.stage}.csv"
    old = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None
    if old is not None:  # rows you already reviewed always win over a fresh draft
        new = new[~new.clip_id.isin(old.clip_id)]
    if args.carry and Path(args.carry).exists():
        labels = pd.read_csv(args.carry, dtype=str, keep_default_na=False)
        if old is not None:
            labels = labels[~labels.clip_id.isin(old.get("label_from", pd.Series(dtype=str)))]
        new, lost = carry_labels(new, labels, seen=seen)
        print(f"\n{(new.label_from != '').sum()} earlier labels carried over, {len(lost)} not:")
        for x in lost:
            print(f"  - viable={x['viable']} {x['destination']}: {x['why']}: \"{x['quote'][:90]}...\"")
        if lost:
            pd.DataFrame(lost).to_csv(DATA / f"labels_not_carried_{args.stage}.csv", index=False)
    if old is not None:
        new = pd.concat([old, new], ignore_index=True)
    if "clip_link" in new and len(bad := missing_sources(new[new.clip_link.fillna("") != ""] if old is not None else new)):
        sys.exit(f"{len(bad)} clips have no complete source: {list(bad.clip_id)[:5]}")
    save_review(new, path)
    print(f"\n{len(new)} clips in {path}\nFill in `viable` (0, 0.5 or 1) and any blank `season`. See LABELING.md.")


def add_sentiment(df: pd.DataFrame, engine: str) -> pd.DataFrame:
    if engine == "lexicon":  # offline tests only; never chosen automatically
        pos = df.quote_text.str.count(r"(?i)\b(?:love|great|easy|smooth|perfect|worth|quiet|comfortable)\b")
        neg = df.quote_text.str.count(r"(?i)\b(?:hate|awful|brutal|exhausting|sold out|avoid|miserable|packed)\b")
        df["net_sentiment"] = (pos - neg) / (pos + neg + 1)
        df["conviction"] = (pos + neg) / (pos + neg + 1)
        return df
    cache = DATA / "sentiment_cache.parquet"
    seen = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["clip_id", "net_sentiment", "conviction"])
    todo = df[~df.clip_id.isin(seen.clip_id)]
    if len(todo):
        from transformers import pipeline
        clf = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", top_k=None)
        rows = []
        for cid, res in zip(todo.clip_id, clf(todo.quote_text.tolist(), truncation=True, max_length=512, batch_size=16)):
            p = {r["label"].lower(): r["score"] for r in res}
            rows.append({"clip_id": cid, "net_sentiment": p["positive"] - p["negative"], "conviction": 1 - p["neutral"]})
        fresh = pd.DataFrame(rows)
        seen = pd.concat([seen, fresh], ignore_index=True) if len(seen) else fresh
        seen.to_parquet(cache)
    return df.merge(seen, on="clip_id", how="left")


def climate_table(destinations) -> pd.DataFrame:
    """2015-2024 monthly normals from Open-Meteo's archive (free, no key). Each place is downloaded once
    and saved straight away: the service limits requests, and a refusal must not lose earlier places."""
    cache = DATA / "climate.parquet"
    have = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["destination", "month", "high", "rain"])
    missing = [d for d in PLACES if d in set(destinations) - set(have.destination)]
    if missing:
        import time
        import requests
        DATA.mkdir(parents=True, exist_ok=True)
        for d in missing:
            _, _, lat, lon, _ = PLACES[d]
            r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=90, params={
                "latitude": lat, "longitude": lon, "start_date": "2015-01-01", "end_date": "2024-12-31",
                "daily": "temperature_2m_max,precipitation_sum", "timezone": "auto"})
            r.raise_for_status()
            day = pd.DataFrame(r.json()["daily"])
            day["month"] = pd.to_datetime(day.time).dt.month
            g = day.groupby("month")
            new = pd.DataFrame({"destination": d, "month": range(1, 13),
                                "high": g.temperature_2m_max.mean().values,
                                "rain": g.precipitation_sum.apply(lambda s: (s >= 1).sum() / 10).values})
            have = pd.concat([have, new], ignore_index=True) if len(have) else new
            have.to_parquet(cache)
            time.sleep(1)
    return have


def add_anchors(df: pd.DataFrame) -> pd.DataFrame:
    clim = climate_table(df.destination)

    def look(r):
        months = [int(r.month)] if pd.notna(r.month) else SEASON_MONTHS[r.season]
        c = clim[(clim.destination == r.destination) & clim.month.isin(months)]
        # Without a stated month a holiday cannot be pinned down, so leave it unknown rather than guess.
        peak = int(r.month in PEAK_MONTHS[r.country]) if pd.notna(r.month) else None
        return pd.Series({"climate_temp_high_c": c.high.mean(), "climate_rain_days": c.rain.mean(),
                          "peak_holiday_flag": peak}, dtype="object")
    return df.join(df.apply(look, axis=1))


def base_weight(r) -> float:
    """How much to trust a clip. Uses source quality and outside facts, never the label."""
    w = 0.6 + 0.8 * r.specificity_score
    w *= 0.5 if r.sponsored else 1.0
    w *= 1.25 if r.local_or_repeat else 1.0
    hot, wet = r.climate_temp_high_c, r.climate_rain_days
    checks = []
    if pd.notna(hot):
        if "heat_humidity" in r.friction_tags:
            checks.append(hot >= 27)
        if "cold_snow" in r.friction_tags:
            checks.append(hot <= 10)
    if pd.notna(wet) and "rain_typhoon" in r.friction_tags:
        checks.append(wet >= 9)
    if "crowds" in r.friction_tags and r.peak_holiday_flag == 1:
        checks.append(True)
    if checks:
        w *= 1.2 if all(checks) else 0.7
    return float(np.clip(w, 0.1, 2.0))


def validate_review(df: pd.DataFrame) -> list[str]:
    problems = []
    for col, allowed in {"season": SEASONS, "budget": BUDGETS, "style": STYLES, "region_tier": REGION_TIERS,
                         "destination": list(PLACES)}.items():
        wrong = df[~df[col].isin(allowed)]
        if len(wrong):
            problems.append(f"{col}: {len(wrong)} rows have {sorted(set(wrong[col]))[:6]}")
    v = pd.to_numeric(df.viable, errors="coerce")
    if (~v.between(0, 1)).any():
        problems.append(f"viable: {(~v.between(0, 1)).sum()} rows are not between 0 and 1")
    tags = {t for s in df.friction_tags for t in s.split("|") if t} - set(FRICTION)
    if tags:
        problems.append(f"friction_tags: unknown {sorted(tags)}")
    return problems


def build(args) -> None:
    path = DATA / f"review_{args.stage}.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Run draft first.")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[df.keep.str.strip() != ""]
    # Review files made before these columns existed still build.
    for col, value in (("transcript_type", "unknown"), ("destination_basis", "unknown"), ("label_by", "person")):
        df[col] = df[col].replace("", value) if col in df else value
    links = [clip_link(u, float(s) if s else None) for u, s in zip(df.source_url, df.start_sec)]
    df["clip_link"] = df.clip_link.where(df.clip_link != "", links) if "clip_link" in df else links
    unlabeled = (df.viable.str.strip() == "").sum()
    if unlabeled:
        print(f"  {unlabeled} clips have no `viable` label yet and are left out")
        df = df[df.viable.str.strip() != ""]
    if df.empty:
        sys.exit("No labeled clips. Fill in the `viable` column first.")
    problems = validate_review(df)
    if len(bad := missing_sources(df)):
        problems.append(f"{len(bad)} clips have no complete source: {list(bad.clip_id)[:5]}")
    if problems:
        sys.exit("Fix these in the review CSV:\n  " + "\n  ".join(problems))

    df = df.reset_index(drop=True)
    for c in ("viable", "month", "start_sec", "duration_sec", "local_or_repeat", "sponsored"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["friction_tags"] = df.friction_tags.map(lambda s: [t for t in s.split("|") if t])
    df["run_stage"] = args.stage
    df["specificity_score"] = df.quote_text.map(specificity)
    df["caveat_rate"] = df.quote_text.map(caveat_rate)
    df = add_anchors(add_sentiment(df, args.sentiment))
    df["sample_weight"] = df.apply(base_weight, axis=1)
    df["channel_centered_sentiment"] = 0.0  # replaced below, once the training split exists

    con = connect()
    write_clips(con, df, args.stage)
    make_temporal_splits(con, args.stage)
    table = table_for(args.stage)
    train = [r[0] for r in con.execute(f"SELECT clip_id FROM splits_{args.stage} WHERE split='train'").fetchall()]
    con.register("centered", center_sentiment(con, table, train))
    con.execute(f"UPDATE {table} SET channel_centered_sentiment = c.centered FROM centered c "
                f"WHERE c.clip_id = {table}.clip_id")
    export_parquet(con, args.stage)
    create_views(con, args.stage)
    print(f"\nGate for {table} ({len(df)} clips):")
    ok = print_gate(run_gate(con, args.stage))
    con.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, fn in (("draft", draft), ("build", build)):
        q = sub.add_parser(name)
        q.add_argument("--stage", choices=list(STAGES), required=True)
        if name == "draft":
            q.add_argument("--carry", help="an earlier review CSV whose labels to reuse where the clip still matches")
        if name == "build":
            q.add_argument("--sentiment", choices=["roberta", "lexicon"], default="roberta",
                           help="lexicon is for offline tests only")
        q.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)
