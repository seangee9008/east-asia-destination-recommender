"""Vet sources and pull long-form transcripts, audio and articles into data/raw/.

  python src/ingest.py vet                      # score every source, download nothing
  python src/ingest.py fetch --stage smoke
  python src/ingest.py fetch --stage smoke --country Japan --episodes 3   # up to 3 from EVERY Japan source
  python src/ingest.py approved --file data/approved_episodes.csv   # only the episodes you approved
  python src/ingest.py fetch --stage full       # refuses to run until the smoke gate passes
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
import time
from datetime import date

import yaml

from schema import DATA, MIN_DURATION, ROOT, connect, print_gate, run_gate

RAW = DATA / "raw"
HEADERS = {"User-Agent": "podcast-client/1.0"}  # Acast answers 403 to the default python-requests one
WINDOW = (date(2024, 1, 1), date(2026, 12, 31))
SEASON_OF = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
             6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config" / "sources.yaml").read_text())


def parse_duration(value) -> int | None:
    """RSS durations arrive as '7260', '121:00' or '2:01:00'."""
    if value in (None, ""):
        return None
    try:
        total = 0
        for part in str(value).split(":"):
            total = total * 60 + int(float(part))
        return total
    except ValueError:
        return None


def reject_reason(ep: dict, src: dict) -> str | None:
    """Every hard rule in one place, used by both vet and fetch."""
    if "/shorts/" in (ep.get("url") or ""):
        return "shorts url"
    if ep.get("width") and ep.get("height") and ep["height"] > ep["width"]:
        return "vertical video"
    if not ep.get("duration"):
        return "unknown duration"
    if ep["duration"] < MIN_DURATION:
        return "under 20 min"
    if not ep.get("date"):
        return "unknown date"
    if not WINDOW[0] <= ep["date"] <= WINDOW[1]:
        return "outside 2024-2026"
    if src.get("exclude") and re.search(src["exclude"], ep["title"], re.I):
        return "excluded title"
    if src.get("include") and not re.search(src["include"], ep["title"], re.I):
        return "off-topic title"
    return None


def youtube_info(url: str, **opts) -> dict:
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True, **opts}) as y:
        return y.extract_info(url, download=False)


def list_youtube(src: dict, limit: int) -> list[dict]:
    """The channel listing has durations but no dates, so only long videos get a second request."""
    flat = youtube_info(src["url"], extract_flat="in_playlist", playlistend=limit).get("entries") or []
    out = []
    for e in sorted(flat, key=lambda e: -(e.get("duration") or 0)):
        ep = {"id": e["id"], "title": e.get("title") or "", "duration": int(e.get("duration") or 0),
              "url": e.get("url") or f"https://www.youtube.com/watch?v={e['id']}", "date": None}
        if ep["duration"] >= MIN_DURATION and "/shorts/" not in ep["url"]:
            try:
                full = youtube_info(ep["url"])
            except Exception as err:  # private, members-only or region-locked
                print(f"    skipped {ep['id']}: {str(err)[:90]}")
                continue
            d = full.get("upload_date")
            ep.update(date=date(int(d[:4]), int(d[4:6]), int(d[6:])) if d else None,
                      width=full.get("width"), height=full.get("height"))
            time.sleep(1)
        out.append(ep)
    return out


def list_rss(src: dict, limit: int) -> list[dict]:
    import feedparser
    import requests
    url = src.get("url")
    if not url:
        r = requests.get("https://itunes.apple.com/lookup", params={"id": src["itunes_id"]}, timeout=30)
        r.raise_for_status()
        url = r.json()["results"][0]["feedUrl"]
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    out = []
    for e in feedparser.parse(r.content).entries[:limit]:
        audio = next((x["href"] for x in e.get("enclosures", []) if x.get("href")), None)
        if not audio:
            continue
        stamp = e.get("published_parsed")
        out.append({"id": re.sub(r"\W+", "_", e.get("id") or audio)[-60:], "title": e.get("title", ""),
                    "duration": parse_duration(e.get("itunes_duration")), "url": e.get("link") or audio,
                    "audio": audio, "description": e.get("summary") or "", "date": date.fromtimestamp(calendar.timegm(stamp)) if stamp else None})
    return out


def list_episodes(src: dict, limit: int) -> list[dict]:
    eps = (list_youtube if src["kind"] == "youtube" else list_rss)(src, limit)
    for ep in eps:
        ep["reject"] = reject_reason(ep, src)
    return sorted(eps, key=lambda e: -(e["duration"] or 0))  # longest first


def pick_across_seasons(eps: list[dict], quota: int) -> list[dict]:
    """Round-robin over PUBLISH season, longest first in each. This is only a proxy: a winter trip
    can be uploaded in spring, so each clip's real season is confirmed at review."""
    buckets: dict[str, list] = {}
    for ep in eps:
        buckets.setdefault(SEASON_OF[ep["date"].month], []).append(ep)
    picked = []
    while len(picked) < quota and any(buckets.values()):
        for season in list(buckets):
            if buckets[season] and len(picked) < quota:
                picked.append(buckets[season].pop(0))
    return picked


def vet(args) -> None:
    import csv
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in load_config()["sources"]:
        if args.country and src["country"] != args.country:
            continue
        try:
            eps = list_episodes(src, args.limit)
        except Exception as err:
            print(f"ERROR   {src['name']}: {str(err)[:140]}")
            rows.append({"source": src["name"], "country": src["country"], "verdict": "error"})
            continue
        ok = [e for e in eps if not e["reject"]]
        seasons = sorted({SEASON_OF[e["date"].month] for e in ok})
        verdict = "keep" if len(ok) >= src["quota"] and len(seasons) >= 3 else "thin" if ok else "drop"
        why = {}
        for e in eps:
            why[e["reject"] or "usable"] = why.get(e["reject"] or "usable", 0) + 1
        print(f"{verdict.upper():7} {src['country']:12} {src['name']}: {why}, seasons {seasons}")
        rows.append({"source": src["name"], "country": src["country"], "lens": src["lens"], "verdict": verdict,
                     "usable": len(ok), "seasons": " ".join(seasons),
                     "examples": " | ".join(e["title"] for e in ok[:5])})
    path = DATA / "vet_report.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, ["source", "country", "lens", "verdict", "usable", "seasons", "examples"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {path}. Read the example titles: this checks format, not whether the advice is good.")


def parse_json3(raw: str) -> list[dict]:
    """YouTube's json3 captions -> [{start, end, text}]."""
    out = []
    for ev in json.loads(raw).get("events", []):
        text = "".join(s.get("utf8", "") for s in ev.get("segs") or []).replace("\n", " ").strip()
        if text:
            start = ev["tStartMs"] / 1000
            out.append({"start": start, "end": start + ev.get("dDurationMs", 0) / 1000, "text": text})
    return out


def fetch_youtube(ep: dict, folder) -> dict:
    """English captions if they exist, otherwise audio for Whisper."""
    import yt_dlp
    base = {"quiet": True, "no_warnings": True, "outtmpl": str(folder / "%(id)s.%(ext)s")}
    with yt_dlp.YoutubeDL({**base, "skip_download": True, "writesubtitles": True, "writeautomaticsub": True,
                           "subtitleslangs": ["en", "en-orig", "en-US", "en-GB"], "subtitlesformat": "json3"}) as y:
        y.extract_info(ep["url"], download=True)
    subs = sorted(folder.glob(f"{ep['id']}*.json3"))
    if subs:
        segments = parse_json3(subs[0].read_text())
        if segments:
            return {"segments": segments}
    with yt_dlp.YoutubeDL({**base, "format": "bestaudio/best"}) as y:
        info = y.extract_info(ep["url"], download=True)
        return {"audio_path": str(y.prepare_filename(info))}


def bot_check(err) -> bool:
    return any(x in str(err) for x in ("not a bot", "HTTP Error 429", "Too Many Requests"))


def caption_type(info: dict) -> str | None:
    """Creator-made English captions, else auto captions. None = no English speech, so a quote could not be
    checked against the audio: silent vlogs and translated captions are both left out."""
    auto = info.get("automatic_captions") or {}
    if not ("en-orig" in auto or ((info.get("language") or "").startswith("en") and "en" in auto)):
        return None
    made = any(k.split("-")[0] == "en" for k in info.get("subtitles") or {})
    return "creator captions" if made else "auto captions"


def read_captions(info: dict) -> tuple[list[dict], str]:
    """The creator's own English captions if there are any, otherwise YouTube's automatic ones."""
    import yt_dlp
    kind = caption_type(info)
    if not kind:
        raise ValueError("no English speech to caption")
    tracks = info["subtitles"] if kind == "creator captions" else info["automatic_captions"]
    order = ["en", "en-US", "en-GB"] if kind == "creator captions" else ["en-orig", "en"]
    lang = next((k for k in order if k in tracks), None) or next(k for k in tracks if k.split("-")[0] == "en")
    url = next(f["url"] for f in tracks[lang] if f.get("ext") == "json3")
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as y:
        segments = parse_json3(y.urlopen(url).read().decode("utf-8"))
    if not segments:
        raise ValueError("captions are empty")
    return segments, kind


def fetch_rss(ep: dict, folder) -> dict:
    import requests
    path = folder / f"{ep['id']}.mp3"
    if not path.exists():
        part = path.with_suffix(".part")
        with requests.get(ep["audio"], headers=HEADERS, stream=True, timeout=120) as r:
            r.raise_for_status()
            with part.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        part.rename(path)  # an interrupted download never looks finished
    return {"audio_path": str(path)}


def save(folder, key: str, record: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{key}.meta.json").write_text(json.dumps(record, ensure_ascii=False, indent=1, default=str))


def fetch_approved(args) -> None:
    """Fetch the approved list and nothing else. Safe to rerun: finished episodes are skipped."""
    import csv
    sources = {s["id"]: s for s in load_config()["sources"]}
    with open(args.file, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["approve"].strip().lower() == "y"]
    feeds, waiting, blocked = {}, [], False
    for r in rows:
        src = sources.get(r["source_id"], {})
        name = r["source_id"] or "youtube_search"
        folder, old = RAW / "japan" / name, RAW / "smoke" / name / f"{r['id']}.meta.json"
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / f"{r['id']}.meta.json").exists():
            print(f"  have {r['title'][:70]}")
            continue
        try:
            if r["kind"] == "rss" and old.exists():  # same audio, transcribed again with the better model
                body = {"audio_path": json.loads(old.read_text())["audio_path"]}
            elif old.exists():
                body = {"segments": json.loads(old.read_text())["segments"], "transcript_type": r["transcript"]}
            elif r["kind"] == "rss":
                if name not in feeds:
                    feeds[name] = {e["id"]: e for e in list_rss(src, 400)}
                body = fetch_rss(feeds[name][r["id"]], folder)
            else:
                if blocked:
                    waiting.append(r["title"])
                    continue
                time.sleep(args.pause)
                info = youtube_info(r["link"])
                segments, kind = read_captions(info)
                body = {"segments": segments, "transcript_type": kind}
        except Exception as err:
            if bot_check(err):
                blocked = True
                waiting.append(r["title"])
            else:
                print(f"  skipped {r['title'][:60]}: {str(err)[:120]}")
            continue
        save(folder, r["id"], {
            "country": "Japan", "source_type": src.get("source_type", "youtube_video"), "channel_or_pub": r["channel"].strip(),
            "episode_or_article_id": f"{r['source_id'] or 'yt'}:{r['id']}", "title": r["title"], "duration_sec": int(r["minutes"]) * 60,
            "publish_date": r["date"], "source_url": r["link"], "local_or_repeat": src.get("local_or_repeat", 0),
            "sponsored": int(r["sponsored"]), "episode_season": r["season"] if r["season_basis"] == "stated" else None, **body})
        print(f"  saved {r['title'][:70]}")
    if waiting:
        print(f"\nYouTube asked for a bot check. {len(waiting)} videos are still waiting; run this again in a few hours:")
        print("\n".join(f"  - {t[:80]}" for t in waiting))


def fetch(args) -> None:
    if args.stage == "full":
        try:
            con = connect(read_only=True)
            ok = print_gate(run_gate(con, "smoke"))
            con.close()
        except Exception as err:
            sys.exit(f"The smoke gate has not been run: {str(err)[:160]}")
        if not ok:
            sys.exit("The smoke gate failed. Fix it before the full scrape.")

    cfg, out = load_config(), RAW / args.stage
    smoke_done: dict[str, int] = {}
    for src in cfg["sources"]:
        if args.country and src["country"] != args.country:
            continue
        if args.stage == "smoke" and not args.episodes:
            anchor = bool(src.get("smoke_title"))
            if smoke_done.get(src["country"], 0) >= 1 and not anchor:
                continue
        print(f"{src['country']}: {src['name']}")
        folder = out / src["id"]
        folder.mkdir(parents=True, exist_ok=True)
        try:
            usable = [e for e in list_episodes(src, args.limit) if not e["reject"]]
        except Exception as err:
            print(f"  listing failed: {str(err)[:140]}")
            continue
        if args.stage == "smoke" and src.get("smoke_title"):
            pinned = [e for e in usable if re.search(src["smoke_title"], e["title"], re.I)]
            rest = [e for e in usable if e not in pinned]
            n = args.episodes or 1
            chosen = (pinned[:1] + pick_across_seasons(rest, n))[:n]
        else:
            chosen = pick_across_seasons(usable, args.episodes or (1 if args.stage == "smoke" else src["quota"]))
        for ep in chosen:
            if (folder / f"{ep['id']}.meta.json").exists():
                print(f"  have {ep['title'][:70]}")
            else:
                try:
                    body = (fetch_youtube if src["kind"] == "youtube" else fetch_rss)(ep, folder)
                except Exception as err:
                    print(f"  failed {ep['title'][:60]}: {str(err)[:120]}")
                    continue
                save(folder, ep["id"], {
                    "country": src["country"], "source_type": src["source_type"], "channel_or_pub": src["name"],
                    "episode_or_article_id": f"{src['id']}:{ep['id']}", "title": ep["title"],
                    "duration_sec": ep["duration"], "publish_date": ep["date"], "source_url": ep["url"],
                    "local_or_repeat": src["local_or_repeat"], "sponsored": src["sponsored"], **body})
                print(f"  saved {ep['title'][:70]} ({ep['duration'] // 60} min)")
            smoke_done[src["country"]] = smoke_done.get(src["country"], 0) + 1

    import trafilatura
    for art in cfg["articles"]:
        if args.country and art["country"] != args.country:
            continue
        folder = out / "articles"
        if (folder / f"{art['id']}.meta.json").exists():
            continue
        if not art.get("publish_date"):
            print(f"  skipped article {art['id']}: add its publish_date in config/sources.yaml")
            continue
        if not WINDOW[0] <= date.fromisoformat(str(art["publish_date"])) <= WINDOW[1]:
            print(f"  skipped article {art['id']}: outside 2024-2026")
            continue
        html = trafilatura.fetch_url(art["url"])
        text = trafilatura.extract(html) if html else None
        if not text or len(text.split()) < 600:
            print(f"  skipped article {art['id']}: no long-form text found")
            continue
        save(folder, art["id"], {
            "country": art["country"], "source_type": "article", "channel_or_pub": art["pub"],
            "episode_or_article_id": f"article:{art['id']}", "title": art["id"], "duration_sec": None,
            "publish_date": art["publish_date"], "source_url": art["url"], "text": text,
            "local_or_repeat": art["local_or_repeat"], "sponsored": art["sponsored"]})
        print(f"  saved article {art['id']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, fn in (("vet", vet), ("fetch", fetch)):
        q = sub.add_parser(name)
        q.add_argument("--limit", type=int, default=400, help="newest N uploads to scan per source")
        q.add_argument("--country", choices=["Japan", "South Korea", "China"])
        if name == "fetch":
            q.add_argument("--episodes", type=int, help="episodes per source, from every source")
            q.add_argument("--stage", choices=["smoke", "full"], required=True)
        q.set_defaults(fn=fn)
    q = sub.add_parser("approved")
    q.add_argument("--file", default=str(DATA / "approved_episodes.csv"))
    q.add_argument("--pause", type=float, default=8, help="seconds between YouTube videos")
    q.set_defaults(fn=fetch_approved)
    a = p.parse_args()
    a.fn(a)
