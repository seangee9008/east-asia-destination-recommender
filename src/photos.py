"""Photos and map positions for places and things to do, from Wikipedia and Wikimedia Commons (free, no key).

  .venv/bin/python src/photos.py

Saves small copies in web/photos/, with each photo's author and license in photos.json. Only freely licensed files on
Commons are used. Photos already saved are not downloaded again. Requests contain article titles and nothing else.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from html import unescape

import requests

from schema import ROOT

OUT, WIDTH, PAUSE = ROOT / "web" / "photos", 960, 8  # seconds between downloads; faster gets refused
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "trip-map-photos/1.0"}
HERO = {"Tokyo": "Sensō-ji", "Kyoto": "Yasaka Pagoda", "Osaka": "Dōtonbori", "Hokkaido": "Blue Pond (Biei)", "Tohoku": "Ginzan Onsen", "Kyushu": "Mount Aso",
        "Hokuriku": "Kenroku-en", "Hiroshima": "Itsukushima Shrine", "Okinawa": "Kabira Bay", "Nagano": "Matsumoto Castle", "Shikoku": "Iya Valley",
        "San'in": "Tottori Sand Dunes", "Takayama": "Shirakawa, Gifu (village)", "Nara": "Tōdai-ji", "Ibaraki": "Hitachi Seaside Park",
        "Niigata": "Sado Island", "Hakone": "Lake Ashi", "Mount Fuji": "Mount Fuji"}
# Article -> a Commons file, where the article's own lead photo is a map, a collage or an office building. Empty means no photo.
PICK = {"Amami Ōshima": "Amami beach.jpg", "Lake Biwa": "Otsu Mangetsu-ji Ukimido View to Lake Biwa 6.jpg",
        "Lake Kawaguchi": "Mount Fuji from Lake Kawaguchi 20170206.jpg", "Matsuyama": "Botchan Train at Dogo Onsen Station.jpg",
        "Otaru": "Otaru Canal Dusk in summer.jpg", "Kurobe Gorge Railway": "Old Yamabiko Bridge over the Kurobe River.jpg",
        "Rausu, Hokkaido": "",
        "Sado Island": "Sado Shukunegi.jpg", "Mount Aso": "Kusasenrigahama, part of Mount Aso.JPG",
        "Kamishihoro, Hokkaido": "", "Nakasatsunai, Hokkaido": "", "Chitose, Hokkaido": "",
        "Toyama (city)": "", "Shirahama, Wakayama": ""}
plain = lambda s: re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()  # noqa: E731


def ask(**params) -> dict:
    r = requests.get(API, params={"action": "query", "format": "json", "formatversion": 2, **params}, headers=HEADERS, timeout=30)
    if r.status_code == 429:
        sys.exit("Wikimedia asked us to slow down. Nothing changed. Run it again in a few minutes.")
    r.raise_for_status()
    return r.json()["query"]


def articles(titles: list[str]) -> dict[str, dict]:
    """{asked title: {lat, lon, file}}. Missing articles are left out."""
    out = {}
    for i in range(0, len(titles), 40):
        q = ask(prop="coordinates|pageimages", piprop="name", pilimit=50, colimit=500, redirects=1, titles="|".join(titles[i:i + 40]))
        to = {m["from"]: m["to"] for k in ("normalized", "redirects") for m in q.get(k, [])}
        pages = {p["title"]: p for p in q["pages"] if not p.get("missing")}
        for t in titles[i:i + 40]:
            end = t
            for _ in range(3):
                end = to.get(end, end)
            if p := pages.get(end):
                c = (p.get("coordinates") or [{}])[0]
                out[t] = {"lat": c.get("lat"), "lon": c.get("lon"), "file": PICK.get(t, p.get("pageimage")), "page": end}
        time.sleep(PAUSE)
    return out


def details(files: list[str]) -> dict[str, dict]:
    out = {}
    for i in range(0, len(files), 40):
        q = ask(prop="imageinfo", iiprop="url|extmetadata", iiurlwidth=WIDTH, titles="|".join("File:" + f for f in files[i:i + 40]))
        back = {m["to"]: m["from"] for m in q.get("normalized", [])}
        for p in q["pages"]:
            info = (p.get("imageinfo") or [None])[0]
            if info and p.get("imagerepository") == "shared":  # on Commons, so freely licensed
                m = info["extmetadata"]
                out[back.get(p["title"], p["title"])[5:].replace("_", " ")] = {
                    "url": info["thumburl"], "by": plain(m.get("Artist", {}).get("value"))[:80] or "Unknown author",
                    "license": plain(m.get("LicenseShortName", {}).get("value")) or "see source", "source": info["descriptionurl"]}
        time.sleep(PAUSE)
    return out


def shrink(path) -> None:
    """A small copy for map pins and lists."""
    from PIL import Image, ImageOps
    small = path.with_suffix(".small.jpg")
    if not small.exists():
        ImageOps.fit(Image.open(path).convert("RGB"), (320, 240)).save(small, quality=80)


def main() -> None:
    path = ROOT / "web" / "local" / "things.json"
    wanted = {t["wiki"].lstrip("~") for t in json.loads(path.read_text()) if t["wiki"]} if path.exists() else set()
    found = articles(sorted(wanted | set(HERO.values())))
    info = details(sorted({a["file"].replace("_", " ") for a in found.values() if a["file"]}))
    OUT.mkdir(parents=True, exist_ok=True)
    result, stopped = {}, False
    for title, a in found.items():
        entry = {"lat": a["lat"], "lon": a["lon"]}
        d = info.get((a["file"] or "").replace("_", " "))
        if d:
            name = hashlib.sha1(d["source"].encode()).hexdigest()[:12] + ".jpg"
            if not (OUT / name).exists() and not stopped:
                r = requests.get(d["url"], headers=HEADERS, timeout=60)
                if r.status_code == 429:  # asked to slow down: keep what we have and stop asking
                    stopped = True
                elif r.ok and r.headers.get("Content-Type", "").startswith("image/"):
                    (OUT / name).write_bytes(r.content)
                time.sleep(PAUSE)
            if (OUT / name).exists():
                shrink(OUT / name)
                entry |= {"file": name, "by": d["by"], "license": d["license"], "source": d["source"]}
        result[title] = entry
    tmp = OUT / f"photos.{os.getpid()}.tmp"
    tmp.write_text(json.dumps({"places": HERO, "articles": result}, ensure_ascii=False, indent=1))
    os.replace(tmp, OUT / "photos.json")
    print(f"{sum('file' in e for e in result.values())} photos, {sum(e['lat'] is not None for e in result.values())} map positions, from {len(found)} articles")
    if gone := (wanted | set(HERO.values())) - set(found):
        print("No such article:", ", ".join(sorted(gone)))
    if none := [t for t, e in result.items() if "file" not in e]:
        print("No photo:", ", ".join(none))
    if none := [t for t, e in result.items() if e["lat"] is None]:
        print("No position:", ", ".join(none))
    if stopped:
        sys.exit("Wikimedia asked us to slow down. Run it again later to get the rest.")


if __name__ == "__main__":
    main()
