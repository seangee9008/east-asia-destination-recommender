"""Turn one pasted link into clips: look it up, check the rules, get the words, slice, save.

Clips that meet the project's rules go to data/review_japan.csv for labeling. Shorts and anything else outside the rules
go to data/evidence.csv: visible on the map, never used for training.
"""
from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import re
import socket
import subprocess
import time
from datetime import date
from urllib.parse import parse_qs, urljoin, urlparse

import requests

import store  # noqa: F401  (also puts src/ on the path)
import schema
from features import PLACES, slice_episode
from ingest import HEADERS, bot_check, read_captions, reject_reason, youtube_info

YOUTUBE = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
AUDIO = re.compile(r"\.(mp3|m4a|aac|ogg|opus|wav)$", re.I)
PAGE_MAX, AUDIO_MAX = 10 << 20, 700 << 20


class Refused(Exception):
    """A problem to show the person as it is."""


# ---- fetching ------------------------------------------------------------------------------------
def check_public(url: str) -> None:
    """Only ordinary public web addresses, so a link can't point this at something on the home network."""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise Refused("Paste a full link that starts with https://")
    try:
        found = socket.getaddrinfo(u.hostname, u.port or 443, proto=socket.IPPROTO_TCP)
    except (OSError, UnicodeError):
        raise Refused(f"Couldn't find {u.hostname}. Check the link and your connection.")
    if not all(ipaddress.ip_address(a[4][0].split("%")[0]).is_global for a in found):
        raise Refused("That link points to a private address.")


def get(url: str, stream=False):
    for _ in range(10):
        check_public(url)
        r = requests.get(url, headers=HEADERS, timeout=(15, 120), stream=True, allow_redirects=False)
        if r.is_redirect:
            url = urljoin(url, r.headers["location"])
            r.close()
            continue
        if r.status_code >= 400:
            raise Refused(f"{urlparse(url).hostname} answered with error {r.status_code}.")
        return r if stream else (read_limited(r), url)
    raise Refused("That link redirects too many times.")


def read_limited(r) -> bytes:
    out = b""
    for chunk in r.iter_content(1 << 16):
        out += chunk
        if len(out) > PAGE_MAX:
            raise Refused("That page is too large.")
    return out


def download(url: str, path, say) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    part, size = path.with_suffix(".part"), 0
    try:
        with get(url, stream=True) as r, part.open("wb") as f:
            total = int(r.headers.get("content-length") or 0)
            for chunk in r.iter_content(1 << 20):
                size += len(chunk)
                if size > AUDIO_MAX:
                    raise Refused("That audio file is over 700 MB.")
                f.write(chunk)
                say(f"Downloading audio, {size >> 20} of {total >> 20} MB" if total else f"Downloading audio, {size >> 20} MB")
        part.rename(path)
    finally:
        part.unlink(missing_ok=True)


# ---- looking up ----------------------------------------------------------------------------------
def look_up(url: str, given: dict) -> dict:
    """Title, channel, date, length and where the words are. Downloads no audio or video."""
    u = urlparse(url.strip())
    host = (u.hostname or "").lower()
    if host in YOUTUBE:
        ep = look_up_youtube(url)
    elif host.endswith("spotify.com"):
        raise Refused("Spotify doesn't let other apps read its audio. Paste the same episode's Apple Podcasts link instead.")
    elif host == "podcasts.apple.com":
        ep = look_up_apple(u)
    elif AUDIO.search(u.path):
        check_public(url)
        ep = {"kind": "podcast", "audio": url, "url": url, "title": None, "channel": None, "date": None, "duration": None}
    else:
        ep = look_up_page(url)
    for k in ("title", "channel"):
        ep[k] = (given.get(k) or "").strip() or ep.get(k)
    if given.get("date"):
        try:
            ep["date"] = date.fromisoformat(given["date"])
        except ValueError:
            raise Refused("Write the date as YYYY-MM-DD.")
    missing = [k for k in ("title", "channel", "date") if not ep.get(k)]
    if missing:
        raise Refused(f"NEED:{','.join(missing)}")
    ep["id"] = ep.get("id") or hashlib.sha1((ep.get("audio") or ep["url"]).encode()).hexdigest()[:16]
    return ep


def look_up_youtube(url: str) -> dict:
    u = urlparse(url)
    vid = u.path.strip("/") if u.hostname == "youtu.be" else (parse_qs(u.query).get("v") or [""])[0]
    short = re.match(r"/shorts/([\w-]+)", u.path)
    vid = short[1] if short else vid
    if not re.fullmatch(r"[\w-]{11}", vid):
        raise Refused("Paste a link to one video, not a channel or playlist.")
    try:
        info = youtube_info(f"https://www.youtube.com/watch?v={vid}")
    except Exception as err:
        if bot_check(err):
            raise Refused("YouTube is asking for a bot check right now. Try again in a few hours; trying repeatedly makes it last longer.")
        raise Refused(f"YouTube wouldn't open that video: {re.sub(r'^ERROR: *', '', str(err))[:160]}")
    d = info.get("upload_date")
    return {"kind": "youtube", "id": vid, "url": f"https://www.youtube.com/watch?v={vid}", "short": bool(short), "info": info,
            "title": info.get("title"), "channel": info.get("channel") or info.get("uploader"), "duration": info.get("duration"),
            "date": date(int(d[:4]), int(d[4:6]), int(d[6:])) if d else None, "width": info.get("width"), "height": info.get("height")}


def look_up_apple(u) -> dict:
    show, episode = re.search(r"/id(\d+)", u.path), parse_qs(u.query).get("i")
    if not show or not episode:
        raise Refused("That's a whole show. Open one episode and paste its link.")
    body, _ = get(f"https://itunes.apple.com/lookup?id={show[1]}&entity=podcastEpisode&limit=200")
    hit = next((e for e in json.loads(body)["results"] if str(e.get("trackId")) == episode[0] and e.get("episodeUrl")), None)
    if not hit:
        raise Refused("Apple only lists a show's newest 200 episodes, and this isn't one of them. Paste the audio file's link instead.")
    return {"kind": "podcast", "id": episode[0], "url": hit.get("trackViewUrl", "").split("&uo=")[0] or u.geturl(), "audio": hit["episodeUrl"],
            "title": hit["trackName"], "channel": hit["collectionName"], "date": date.fromisoformat(hit["releaseDate"][:10]),
            "duration": (hit.get("trackTimeMillis") or 0) // 1000 or None}


def look_up_page(url: str) -> dict:
    """An article, or a podcast page that names its own audio file."""
    import trafilatura
    body, url = get(url)
    page = body.decode("utf-8", "replace")
    if re.match(r"\s*(<\?xml[^>]*>\s*)?(<!--.*?-->\s*)*<rss", page, re.S):
        raise Refused("That's a whole podcast feed. Paste one episode's link.")
    found = re.search(r"""<meta[^>]+(?:og:audio|twitter:player:stream)["'][^>]+content=["']([^"']+)|<audio[^>]+src=["']([^"']+)""", page, re.I)
    about = trafilatura.extract_metadata(page, default_url=url)
    when = None
    try:
        when = date.fromisoformat((about.date or "")[:10]) if about else None
    except ValueError:
        pass
    ep = {"url": url, "title": about.title if about else None, "channel": (about.sitename or urlparse(url).hostname) if about else urlparse(url).hostname,
          "date": when, "duration": None}
    audio = urljoin(url, html.unescape(found[1] or found[2])) if found else None
    if audio and AUDIO.search(urlparse(audio).path):
        return {**ep, "kind": "podcast", "audio": audio}
    text = trafilatura.extract(page) or ""
    if len(text.split()) < 80:
        raise Refused("There's no article text or podcast audio on that page.")
    return {**ep, "kind": "article", "text": text}


# ---- rules ---------------------------------------------------------------------------------------
def country_of(text: str) -> str | None:
    n = {c: len(re.findall(rf"\b{c}\b", text, re.I)) for c in schema.COUNTRIES}
    for _, (c, _, _, _, rx) in PLACES.items():
        n[c] += len(re.findall(rf"\b(?:{rx})\b", text, re.I))
    best = max(n, key=n.get)
    return best if n[best] else None


def outside_rules(ep: dict, country: str) -> str | None:
    """Why these clips may be shown but not trained on. None means they may be labeled."""
    if ep.get("short"):
        return "it's a Short"
    if ep["kind"] == "article":
        if len(ep["text"].split()) < 600:
            return "the article is under 600 words"
        why = reject_reason({**ep, "duration": schema.MIN_DURATION}, {})
    else:
        why = reject_reason(ep, {})
    if why:
        return {"under 20 min": "it's under 20 minutes", "vertical video": "it's a vertical video", "unknown duration": "its length is unknown",
                "outside 2024-2026": "it wasn't published in 2024–2026"}.get(why, why)
    return None if country == "Japan" else f"it's about {country}, and the project is Japan-only for now"


def already_have(ep: dict) -> str | None:
    key = lambda t, c: re.sub(r"\W+", "", f"{t}{c}".lower())  # noqa: E731
    for path in [*(schema.DATA / "raw" / store.STAGE).glob("*/*.meta.json"), *(schema.DATA / "evidence").glob("*.meta.json")]:
        m = json.loads(path.read_text())
        if m["source_url"] == ep["url"] or m["episode_or_article_id"].endswith(f":{ep['id']}") or key(m["title"], m["channel_or_pub"]) == key(ep["title"], ep["channel"]):
            return m["title"]
    return None


# ---- words ---------------------------------------------------------------------------------------
def other_transcriber() -> bool:
    return subprocess.run(["pgrep", "-f", r"src/transcribe\.py|src/features\.py draft"], capture_output=True).returncode == 0


def audio_seconds(path) -> int:
    import av
    with av.open(str(path)) as f:
        return int((f.duration or 0) / 1_000_000)


def whisper(meta: dict, path, seconds, say) -> dict:
    """The pipeline's own transcriber and model, one episode at a time, never alongside another one."""
    import transcribe
    while other_transcriber():
        say("Waiting for the transcription that's already running")
        time.sleep(20)
    say(f"Transcribing {max(1, round((seconds or 0) / 60))} minutes of audio. This can take about as long as the audio.")
    transcribe.transcribe(meta, path, transcribe.load_model(3))
    return meta


def add(url: str, given: dict, say=print) -> dict:
    say("Looking up the link")
    ep = look_up(url, given)
    if have := already_have(ep):
        raise Refused(f"You already have this one: {have}")
    meta = {"source_type": {"youtube": "youtube_video", "podcast": "podcast_spotify", "article": "article"}[ep["kind"]],
            "channel_or_pub": ep["channel"], "episode_or_article_id": f"{'yt' if ep['kind'] == 'youtube' else 'added'}:{ep['id']}",
            "title": ep["title"], "publish_date": str(ep["date"]), "source_url": ep["url"], "local_or_repeat": 0, "sponsored": 0}
    work = schema.DATA / "added" / f"{ep['id']}.work.json"
    if ep["kind"] == "article":
        meta["text"] = ep["text"]
    elif ep["kind"] == "youtube":
        say("Reading the captions")
        try:
            meta["segments"], meta["transcript_type"] = read_captions(ep["info"])
        except Exception as err:
            if bot_check(err):
                raise Refused("YouTube is asking for a bot check right now. Try again in a few hours.")
            raise Refused("This video has no English captions, so its quotes couldn't be checked.")
    else:
        audio = schema.DATA / "added" / f"{ep['id']}{AUDIO.search(urlparse(ep['audio']).path)[0].lower() if AUDIO.search(urlparse(ep['audio']).path) else '.mp3'}"
        download(ep["audio"], audio, say)
        ep["duration"] = audio_seconds(audio) or ep["duration"]
        meta["audio_path"] = str(audio)
        if work.exists():
            meta = json.loads(work.read_text())  # transcribed before, then stopped
        else:
            whisper(meta, work, ep["duration"], say)
    meta["duration_sec"] = ep["duration"]
    say("Cutting it into clips")
    words = meta.get("text") or " ".join(s["text"] for s in meta["segments"])
    meta["country"] = country_of(f"{meta['title']} {words}")
    if not meta["country"]:
        raise Refused("It never names a place in Japan, South Korea or China.")
    why_not, dropped = outside_rules(ep, meta["country"]), {}
    clips = slice_episode(meta, dropped)
    top = ", ".join(f"{n} {k}" for k, n in sorted(dropped.items(), key=lambda x: -x[1])[:3])
    if why_not:
        folder, path = schema.DATA / "evidence", store.evidence_path()
        clips = [{**c, "why_not": why_not} for c in clips]
    else:
        folder, path = schema.DATA / "raw" / store.STAGE / "added", store.review_path()
        if bad := no_source(clips):
            raise Refused(f"{bad} clips have no complete source, so nothing was saved.")
    added = store.append(clips, path) if clips else 0
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{ep['id']}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    work.unlink(missing_ok=True)
    return {"title": meta["title"], "channel": meta["channel_or_pub"], "clips": added, "evidence_only": why_not, "left_out": top}


def no_source(clips) -> int:
    import pandas as pd
    from features import missing_sources
    return len(missing_sources(pd.DataFrame(clips))) if clips else 0
