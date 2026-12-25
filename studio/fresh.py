"""Guardrails against out-of-date information.

1. Claims in clips age. `outdated` flags prices, rules, timetables, closures and weather remarks past their shelf life.
   It never changes the quote, the label or the score: the clip is still a true record of what someone said.
2. `live` fetches what can be checked now: weather (Open-Meteo), Japan's official warnings (JMA), exchange rates
   (Frankfurter, from European Central Bank data). Free, no keys. Only the place's coordinates are sent.

A source must prove it is current. An answer with an old timestamp counts as a failure and is reported as one, because
"no warnings" from a feed that stopped updating is worse than no answer.
"""
from __future__ import annotations

import re
import threading
import time
from datetime import date, datetime, timedelta, timezone

import requests

import store  # noqa: F401  (puts src/ on the path)
from features import PLACES

# ---- 1. claims that go out of date -------------------------------------------------------------------
# kind -> (days it can be trusted, pattern, what to do). The day counts are judgment calls, not measurements.
CLAIMS = {
    "Price": (180, r"[¥₩$€£]\s?\d|\b\d[\d,.]*\s?(?:yen|won|yuan|rmb|dollars|bucks|euros?|pounds)\b|\b(?:cheap(?:er|est)?|expensive|overpriced|price[sd]?|pricey|free entry)\b",
              "check today's price"),
    "Opening or closure": (90, r"\b(?:closed|closes|closing|reopen\w*|shut down|under construction|renovat\w+|suspended|opening hours|opens? (?:at|from|until))\b", "check it's open"),
    "Rule or booking": (180, r"\b(?:reserv\w+|book(?:ed|ing)? (?:ahead|early|in advance)|sold out|timed entry|lottery|visas?|tax.free|cash only|foreign cards?|alipay|wechat pay|12306"
                             r"|entry fee|tourist tax|banned|not allowed|limit(?:ed)? to)\b", "check the current rules"),
    "Transport": (180, r"\b(?:last (?:train|bus)|(?:jr|rail|bus|day|metro) pass|timetable|once (?:an hour|a day)|every \d+ minutes|departs?|leaves at|new line)\b", "check the timetable"),
    "Weather": (7, r"\b(?:degrees|celsius|humid\w*|snow(?:ed|ing|y|storm)?|rain(?:ed|ing|y)?|typhoon|freezing|sweltering|heat ?wave|blizzard|sunny)\b", "that was their trip, not a forecast"),
}
CLAIMS_RX = {k: re.compile(rx, re.I) for k, (_, rx, _) in CLAIMS.items()}


def as_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def ago(days: int) -> str:
    n, unit = (days // 365, "year") if days >= 730 else (days // 30, "month") if days >= 60 else (days, "day")
    return f"{n} {unit}{'' if n == 1 else 's'}"


def outdated(text: str, published, today: date | None = None) -> list[str]:
    """Warnings to show beside a quote. The trip was before the publish date, so a claim is at least this old."""
    said, today = as_date(published), today or date.today()
    out = []
    for kind, (shelf, _, todo) in CLAIMS.items():
        if not CLAIMS_RX[kind].search(text):
            continue
        if said is None:
            out.append(f"{kind}: no date, so {todo}")
        elif (days := (today - said).days) > shelf:
            out.append(f"{kind}: at least {ago(days)} old, {todo}")
    return out


def price_now(clip: dict, today: date | None = None) -> list[str]:
    """A price someone looked up by hand. It expires like any other price."""
    value, checked = str(clip.get("price_now") or "").strip(), as_date(clip.get("price_checked"))
    if not value:
        return []
    fine = checked and ((today or date.today()) - checked).days <= CLAIMS["Price"][0]
    return [f"Price now: {value} (checked {checked})" if fine else f"Price when last checked: {value} ({checked or 'no date'}), so check again"]


# ---- 2. live sources -----------------------------------------------------------------------------------
class Stale(Exception):
    """The source answered, but not with current information."""


_cache, _locks, _guard = {}, {}, threading.Lock()


def fetch(url: str, **params):
    r = requests.get(url, params=params, timeout=8, headers={"User-Agent": "trip-map/1.0"})
    r.raise_for_status()
    return r.json()


def cached(key, minutes: float, load):
    """Fresh answers are reused briefly. A failure is remembered for a minute, so a dead source can't slow every click.
    An old answer is never passed off as a new one."""
    with _guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        hit = _cache.get(key)
        if hit and time.time() < hit[0]:
            return hit[1]
        try:
            value, keep = {"ok": True, **load(), "checked": datetime.now(timezone.utc).isoformat(timespec="seconds")}, minutes * 60
        except Stale as err:
            value, keep = {"ok": False, "why": str(err)}, 60
        except Exception:
            value, keep = {"ok": False, "why": "The source didn't answer properly."}, 60
        _cache[key] = (time.time() + keep, value)
        return value


def must_be_recent(when: datetime, hours: float, name: str) -> None:
    age = datetime.now(timezone.utc) - when
    if age > timedelta(hours=hours) or age < -timedelta(hours=2):
        raise Stale(f"{name} last updated {when:%-d %B %Y}, so it can't be trusted as current.")


def sky(code: int) -> str:
    for top, name in ((0, "Clear"), (2, "Partly cloudy"), (3, "Cloudy"), (48, "Fog"), (57, "Drizzle"), (67, "Rain"), (77, "Snow"), (82, "Showers"), (86, "Snow showers"), (99, "Thunderstorms")):
        if code <= top:
            return name
    return "Unknown"


def weather(place: str) -> dict:
    _, _, lat, lon, _ = PLACES[place]

    def load():
        d = fetch("https://api.open-meteo.com/v1/forecast", latitude=lat, longitude=lon, timezone="auto", forecast_days=7,
                  current="temperature_2m,weather_code", daily="weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum")
        local = timezone(timedelta(seconds=d["utc_offset_seconds"]))
        must_be_recent(datetime.fromisoformat(d["current"]["time"]).replace(tzinfo=local), 3, "The forecast")
        now, day = d["current"]["temperature_2m"], d["daily"]
        if not -50 <= now <= 50:
            raise Stale("The forecast gave an impossible temperature.")
        days = [{"date": t, "sky": sky(c), "high": round(hi), "low": round(lo), "rain_mm": round(r), "snow_cm": round(s)} for t, c, hi, lo, r, s in
                zip(day["time"], day["weather_code"], day["temperature_2m_max"], day["temperature_2m_min"], day["precipitation_sum"], day["snowfall_sum"])]
        return {"now": round(now), "sky": sky(d["current"]["weather_code"]), "days": days}
    return cached(("weather", place), 30, load)


# Japan's warning areas start with a two-digit prefecture number. Tokyo's own code leaves out its remote islands.
AREAS = {"Tokyo": ["130010"], "Kyoto": ["26"], "Osaka": ["27"], "Hokkaido": ["01"], "Tohoku": ["02", "03", "04", "05", "06", "07"],
         "Kyushu": ["40", "41", "42", "43", "44", "45", "46"], "Hokuriku": ["16", "17", "18"], "Hiroshima": ["34"], "Okinawa": ["47"], "Nagano": ["20"],
         "Shikoku": ["36", "37", "38", "39"], "San'in": ["31", "32"], "Takayama": ["21"], "Nara": ["29"], "Niigata": ["15"], "Hakone": ["14"], "Mount Fuji": ["19", "22"]}
HAZARD = {2: "Snowstorm", 3: "Heavy rain", 5: "Storm", 6: "Heavy snow", 7: "High waves", 8: "Storm surge", 9: "Landslide", 10: "Heavy rain", 12: "Heavy snow",
          13: "Wind and snow", 14: "Thunderstorm", 15: "Strong wind", 16: "High waves", 17: "Snowmelt", 18: "Flood", 19: "Storm surge", 20: "Dense fog", 21: "Dry air",
          22: "Avalanche", 23: "Low temperature", 24: "Frost", 25: "Icing", 26: "Snow build-up", 29: "Landslide", 32: "Snowstorm", 33: "Heavy rain", 35: "Storm",
          36: "Heavy snow", 37: "High waves", 38: "Storm surge", 39: "Landslide", 43: "Heavy rain", 48: "Storm surge", 49: "Landslide"}
LEVELS = {1: "advisory", 2: "warning", 3: "urgent warning", 4: "emergency warning"}
JMA = "https://www.jma.go.jp/bosai/warning/data/r8/"  # the older data/warning/ files still answer, but stopped updating on 28 May 2026


def level_of(code: int) -> int:
    """JMA numbers warnings below 10, advisories 10 to 29, emergencies in the 30s and urgent warnings in the 40s."""
    return 2 if code < 10 else 1 if code < 30 else 4 if code < 40 else 3


def all_warnings() -> dict:
    def load():
        beat = datetime.fromisoformat(fetch(JMA + "map_time.json")["latestControlDatetime"].replace("Z", "+00:00"))
        must_be_recent(beat, 12, "Japan's warning feed")
        active = {}
        for report in fetch(JMA + "map.json"):
            for area in report["warning"].get("class10Items", []):
                for k in area["kinds"]:
                    # Anything not clearly cancelled or empty counts as active, so a new status word can't hide a warning.
                    if k.get("code") and k["status"] != "解除":
                        active.setdefault(area["areaCode"], set()).add(int(k["code"]))
        return {"areas": active}
    return cached("warnings", 10, load)


def warnings(place: str) -> dict:
    if place not in AREAS:
        return {"ok": False, "why": "Official warnings are only connected for Japan."}
    got = all_warnings()
    if not got["ok"]:
        return got
    codes = {c for area, cs in got["areas"].items() if area.startswith(tuple(AREAS[place])) for c in cs}
    found = {(level_of(c), HAZARD.get(c, "Unrecognized")) for c in codes}
    top = {}
    for level, name in found:
        top[name] = max(level, top.get(name, 0))
    items = [{"level": v, "text": f"{k} {LEVELS[v]}"} for k, v in sorted(top.items(), key=lambda x: (-x[1], x[0]))]
    return {"ok": True, "items": items, "wide": AREAS[place] != ["130010"], "checked": got["checked"]}


MONEY = {"Japan": ("JPY", "¥", 1000), "South Korea": ("KRW", "₩", 10000), "China": ("CNY", "CN¥", 100)}


def money(country: str) -> dict:
    code, sign, amount = MONEY[country]

    def load():
        d = fetch("https://api.frankfurter.dev/v1/latest", base="USD", symbols="JPY,KRW,CNY")
        must_be_recent(datetime.fromisoformat(d["date"]).replace(tzinfo=timezone.utc), 24 * 7, "The exchange rate")  # none on weekends or holidays
        if not all(d["rates"][c] > 0 for c in ("JPY", "KRW", "CNY")):
            raise Stale("The exchange rate looks wrong.")
        return {"rates": d["rates"], "date": d["date"]}
    got = cached("money", 360, load)
    return got if not got["ok"] else {"ok": True, "text": f"{sign}{amount:,} is about ${amount / got['rates'][code]:.2f}", "date": got["date"], "checked": got["checked"], "per_usd": got["rates"][code]}


OFFICIAL = {"Japan": [("Travel updates", "https://www.japan.travel/en/"), ("Rail pass prices", "https://japanrailpass.net/en/"), ("Weather warnings", "https://www.jma.go.jp/bosai/warning/")],
            "South Korea": [("Travel updates", "https://english.visitkorea.or.kr/")], "China": []}


def live(place: str) -> dict:
    if place not in PLACES:
        raise ValueError("I don't know that place.")
    country, out = PLACES[place][0], {}
    jobs = {"weather": lambda: weather(place), "warnings": lambda: warnings(place), "money": lambda: money(country)}
    threads = [threading.Thread(target=lambda k=k, f=f: out.update({k: f()})) for k, f in jobs.items()]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return {"place": place, **out, "official": [{"text": t, "href": u} for t, u in OFFICIAL[country]]}


def warning_line(place: str) -> str:
    w = warnings(place)
    if not w["ok"]:
        return f"I couldn't check for weather warnings. {w['why']}"
    around = " in the wider area" if w["wide"] else ""
    return f"Active now{around}: {', '.join(i['text'].lower() for i in w['items'])}." if w["items"] else "No official weather warnings right now."
