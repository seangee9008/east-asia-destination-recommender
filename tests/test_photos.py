import json
import sys
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import photos  # noqa: E402


class Reply:
    def __init__(self, status=200, content=b"", kind="image/jpeg"):
        self.status_code, self.ok, self.content, self.headers = status, status == 200, content, {"Content-Type": kind}


def jpeg():
    b = BytesIO()
    Image.new("RGB", (960, 640), "teal").save(b, "JPEG")
    return b.getvalue()


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Three articles, two with a usable photo. Nothing here touches the internet."""
    local = tmp_path / "web" / "local"
    local.mkdir(parents=True)
    (local / "things.json").write_text(json.dumps([{"wiki": "~Lake"}, {"wiki": "Gate"}, {"wiki": ""}]))
    monkeypatch.setattr(photos, "ROOT", tmp_path)
    monkeypatch.setattr(photos, "OUT", tmp_path / "web" / "photos")
    monkeypatch.setattr(photos, "HERO", {"Kyoto": "Temple"})
    monkeypatch.setattr(photos, "PAUSE", 0)
    monkeypatch.setattr(photos, "articles", lambda titles: {t: {"lat": 35.0, "lon": 135.0, "file": f"{t}.jpg"} for t in titles})
    monkeypatch.setattr(photos, "details", lambda files: {f: {"url": "https://x/" + f, "by": "A", "license": "CC BY 4.0", "source": "https://c/" + f}
                                                          for f in files if f != "Temple.jpg"})
    return tmp_path / "web" / "photos"


def test_photos_are_saved_once_with_credit(site, monkeypatch):
    asked = []
    monkeypatch.setattr(photos.requests, "get", lambda url, **k: asked.append((url, k["headers"])) or Reply(content=jpeg()))
    photos.main()
    photos.main()
    assert len(asked) == 2  # the "~" is dropped, a photo that isn't on Commons is never fetched, and nothing is fetched twice
    assert all(h == photos.HEADERS and "@" not in str(h) for _, h in asked)
    saved = json.loads((site / "photos.json").read_text())
    assert saved["places"] == {"Kyoto": "Temple"} and "file" not in saved["articles"]["Temple"]
    lake = saved["articles"]["Lake"]
    assert lake["by"] == "A" and lake["license"] == "CC BY 4.0" and lake["source"] == "https://c/Lake.jpg"
    assert Image.open(site / lake["file"].replace(".jpg", ".small.jpg")).size == (320, 240)


def test_stops_asking_when_told_to_slow_down(site, monkeypatch):
    asked = []
    monkeypatch.setattr(photos.requests, "get", lambda url, **k: asked.append(url) or Reply(429))
    with pytest.raises(SystemExit, match="slow down"):
        photos.main()
    assert len(asked) == 1 and not list(site.glob("*.jpg"))
    assert json.loads((site / "photos.json").read_text())["articles"]["Gate"]["lat"] == 35.0  # positions still saved


def test_only_commons_files_are_used(monkeypatch):
    page = lambda name, repo: {"title": f"File:{name}", "imagerepository": repo, "imageinfo": [{"thumburl": "u", "descriptionurl": "d",  # noqa: E731
                               "extmetadata": {"Artist": {"value": "<a href='x'>Ann &amp; Bo</a>"}, "LicenseShortName": {"value": "CC0"}}}]}
    monkeypatch.setattr(photos, "ask", lambda **k: {"pages": [page("Free.jpg", "shared"), page("Poster.jpg", "local")]})
    monkeypatch.setattr(photos.time, "sleep", lambda s: None)
    assert photos.details(["Free.jpg", "Poster.jpg"]) == {"Free.jpg": {"url": "u", "by": "Ann & Bo", "license": "CC0", "source": "d"}}


def test_a_refused_lookup_changes_nothing(site, monkeypatch):
    site.mkdir()
    (site / "photos.json").write_text("old")
    monkeypatch.setattr(photos, "articles", lambda titles: photos.ask(titles="|".join(titles)))
    monkeypatch.setattr(photos.requests, "get", lambda url, **k: Reply(429))
    with pytest.raises(SystemExit, match="slow down"):
        photos.main()
    assert (site / "photos.json").read_text() == "old"
