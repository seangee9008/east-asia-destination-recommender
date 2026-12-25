"""Things to do: check hand-picked suggestions against the transcripts, then publish them to the local site.

  .venv/bin/python src/things.py

Reads data/things_to_do_japan.psv, one suggestion per line, columns split by "|". `source` is a YouTube id or `clip:N`,
a clip_id in data/review_japan.csv. Every quote must appear word for word in its source, or nothing is written.

data/fact_checks_japan.psv (optional) says what an AI found when it looked each suggestion up. It never changes a tip, quote or label.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys

import pandas as pd

from features import PLACES, clip_link, spoken
from schema import DATA, ROOT, SEASONS

KINDS = ["see", "outdoors", "eat", "onsen", "shop", "event", "day trip"]
BASES = ["did", "suggested"]
STATUSES = ["confirmed", "partly", "outdated", "unverified"]
SITE = ROOT / "web" / "local"
PUBLIC = ["id", "place", "season", "kind", "basis", "name", "tip", "quote", "channel", "title", "date", "link", "sponsored", "wiki", "check"]
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", str(s))).strip()  # noqa: E731


def locate(quote: str, segments: list[dict]) -> float | None:
    """Start time of the caption where the quote begins, or None if those exact words were never said."""
    text, starts = "", []
    for s in segments:
        if words := clean(spoken(s["text"])):
            starts.append((len(text), s["start"]))
            text += words + " "
    at = text.find(clean(quote))
    return None if at < 0 or not clean(quote) else max(t for t in starts if t[0] <= at)[1]


def sources() -> dict[str, dict]:
    out = {}
    for p in (DATA / "raw" / "japan").glob("*/*.meta.json"):
        m = json.loads(p.read_text())
        out[m["episode_or_article_id"].split(":")[-1]] = m
    path = DATA / "review_japan.csv"
    if path.exists():
        for r in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
            out["clip:" + r["clip_id"]] = r
    return out


def check(rows: list[dict], known: dict[str, dict]) -> tuple[list[dict], list[str]]:
    good, bad = [], []
    for n, r in enumerate(rows, 2):
        src, why = known.get(r["source"]), None
        if None in r.values() or None in r:
            why = "wrong number of columns"
        elif src is None:
            why = f"unknown source {r['source']}"
        elif r["place"] not in PLACES or r["season"] not in SEASONS or r["kind"] not in KINDS or r["basis"] not in BASES:
            why = "unknown place, season, kind or basis"
        elif not r["name"].strip():
            why = "no name"
        elif "quote_text" in src:
            link = src["clip_link"] if clean(r["quote"]) and clean(r["quote"]) in clean(src["quote_text"]) else None
        else:
            at = locate(r["quote"], src["segments"])
            link = None if at is None else clip_link(src["source_url"], at)
        if why or not link:
            bad.append(f"line {n} ({r.get('name')}): {why or 'the quote is not in the source word for word'}")
            continue
        good.append({**{k: r[k].strip() for k in ("place", "season", "kind", "basis", "name", "tip")}, "quote": clean(r["quote"]),
                     "id": hashlib.sha1(f"{r['source']}|{r['place']}|{r['season']}|{r['name']}".encode()).hexdigest()[:12],
                     "channel": src["channel_or_pub"], "title": src["title"], "date": str(src["publish_date"])[:10], "link": link,
                     "sponsored": bool(int(src["sponsored"] or 0)) or "invited guest" in r["tip"],
                     "wiki": (r.get("wiki") or "").strip()})  # optional Wikipedia article for its photo and pin; "~" means the area only, so no pin
    return good, bad


def unsupported(r: dict) -> str | None:
    """Why a result can't be used. Anything but "unverified" needs a page that backs it up."""
    if r["status"] not in STATUSES or not r["note"] or not re.fullmatch(r"\d{4}-\d\d-\d\d", r["checked"]):
        return "needs a known status, a note and a date"
    if (r["link"] or r["status"] != "unverified") and not (r["link"].startswith("https://") and r["source"] in ("official", "guide")):
        return "needs a https link marked official or guide"
    return None


def fact_checks(rows: list[dict], good: list[dict]) -> list[str]:
    """Adds each result to its suggestion as `check`."""
    by, bad, seen = {(g["place"], g["season"], g["name"]): g for g in good}, [], set()
    for g in good:
        g["check"] = None
    for n, r in enumerate(rows, 2):
        if None in r.values() or None in r:
            bad.append(f"fact check line {n}: wrong number of columns")
            continue
        r = {k: v.strip() for k, v in r.items()}
        key, why = (r["place"], r["season"], r["name"]), None
        if key not in by:
            why = "no suggestion with that place, season and name"
        elif key in seen:
            why = "checked twice"
        else:
            why = unsupported(r)
        if why:
            bad.append(f"fact check line {n} ({r['name']}): {why}")
            continue
        seen.add(key)
        by[key]["check"] = {k: r[k] for k in ("status", "note", "link", "source", "checked")}
    return bad


def read(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE))


def main() -> None:
    path = DATA / "things_to_do_japan.psv"
    if not path.exists():
        sys.exit(f"{path} not found.")
    good, bad = check(read(path), sources())
    checks = DATA / "fact_checks_japan.psv"
    if not bad:  # a refused suggestion would only make its fact check look wrong too
        bad += fact_checks(read(checks) if checks.exists() else [], good)
    if len({g["id"] for g in good}) != len(good):
        bad.append("the same suggestion appears twice")
    if bad:
        sys.exit("Nothing written. Fix these:\n  " + "\n  ".join(bad))
    SITE.mkdir(parents=True, exist_ok=True)
    tmp = SITE / f"things.{os.getpid()}.tmp"
    tmp.write_text(json.dumps([{k: g[k] for k in PUBLIC} for g in good], ensure_ascii=False))
    os.replace(tmp, SITE / "things.json")
    print(f"{len(good)} things to do across {len({g['place'] for g in good})} places, {sum(bool(g['check']) for g in good)} looked up")


if __name__ == "__main__":
    main()
