"""Offline checks for the trip report. Claude and every web page are stand-ins, so no plan usage and no internet."""
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import chat  # noqa: E402
import fresh  # noqa: E402
import schema  # noqa: E402
import trip  # noqa: E402

THINGS = [{"id": "t1", "place": "Kyoto", "season": "spring", "name": "Kiyomizu-dera", "tip": "Go early.", "wiki": "Kiyomizu-dera"},
          {"id": "t2", "place": "Kyoto", "season": "spring", "name": "Garden walk", "tip": "Bring water.", "wiki": "~Kyoto"},
          {"id": "t3", "place": "Tokyo", "season": "spring", "name": "Tower", "tip": "Go up.", "wiki": ""}]
SOON = date.today() + timedelta(days=30)
PAGES = {"https://temple.jp/fees": "Welcome. Admission: Adults ¥1,500 / Children ¥200. Open daily.", "https://guide.com/kyoto": "Hotels run ¥15,000 to ¥30,000 a night. Plan 2 to 3 days here.",
         "https://rail.jp": "東京 京都 14,170円 (指定席)", "https://new.jp": "The Moss Museum welcomes you. Entry is free."}
ANSWER = {"picks": [{"id": "t1", "price_yen": 1500, "status": "open", "booking": "advised", "note": "", "url": "https://temple.jp/fees", "quote": "Adults ¥1,500"},
                    {"id": "t2", "price_yen": 800, "status": "open", "booking": "required", "note": "Closed Mondays", "url": "https://temple.jp/fees", "quote": "Garden ¥800"},
                    {"id": "made-up", "price_yen": 1, "status": "open", "booking": "unknown", "note": "", "url": "https://temple.jp/fees", "quote": "x"}],
          "hotel": {"low_yen": 15000, "high_yen": 30000, "url": "https://guide.com/kyoto", "quote": "Hotels run ¥15,000 to ¥30,000 a night"},
          "stay": {"low_days": 2, "high_days": 3, "url": "https://guide.com/kyoto", "quote": "Plan 2 to 3 days here"},
          "ideas": [{"name": "Moss Museum", "name_in_quote": "Moss Museum", "why": "Calm.", "price_yen": 0, "wikipedia_title": None, "url": "https://new.jp", "quote": "The Moss Museum welcomes you. Entry is free."},
                    {"name": "Ghost Palace", "name_in_quote": "Ghost Palace", "why": "Big.", "price_yen": 100, "wikipedia_title": None, "url": "https://new.jp", "quote": "Ghost Palace opens at nine"},
                    {"name": "Kiyomizu-dera", "name_in_quote": "Admission", "why": "Again.", "price_yen": None, "wikipedia_title": None, "url": "https://temple.jp/fees", "quote": "Admission: Adults"}]}


@pytest.fixture(autouse=True)
def quiet(tmp_path, monkeypatch):
    def offline(*a, **k):
        raise OSError("tests never use the internet")
    monkeypatch.setattr(schema, "DATA", tmp_path)
    monkeypatch.setattr(chat, "folder", lambda: Path(__file__).resolve().parents[1] / "web" / "demo")
    monkeypatch.setattr(chat, "things", lambda: THINGS)
    monkeypatch.setattr(fresh, "fetch", offline)
    monkeypatch.setattr(trip.requests, "get", offline)
    monkeypatch.setattr(trip, "page_text", PAGES.get)
    fresh._cache.clear()
    trip._stop.clear()
    return tmp_path


def body(**change):
    return {"start": SOON.isoformat(), "people": 3, "level": "mid", "stops": [{"place": "Kyoto", "nights": 3, "picks": ["t1", "t2"]}, {"place": "Tokyo", "nights": 2, "picks": []}], **change}


@pytest.fixture
def claude(monkeypatch):
    said = {"summary": None, "asked": []}

    def ask(trip_id, prompt, shape, web=True, seconds=0):
        said["asked"].append(prompt)
        if not web:
            return {"summary": said["summary"]}
        if "legs" in shape["properties"]:
            return {"legs": [{"number": 0, "mode": "shinkansen", "minutes": 135, "price_yen": 14170, "url": "https://rail.jp", "quote": "Tokyo to Kyoto 14,170 yen"}]}
        return ANSWER if "Place: Kyoto" in prompt else {"picks": [], "hotel": {}, "stay": {}, "ideas": []}
    monkeypatch.setattr(trip, "ask_claude", ask)
    return said


@pytest.mark.parametrize("change", [{"start": "2020-01-01"}, {"start": "soon"}, {"people": 0}, {"people": True}, {"people": "2"}, {"level": "free"}, {"stops": []}, {"stops": "Kyoto"}, {"stops": ["Kyoto"]},
                                    {"stops": [{"place": "Paris", "nights": 1}]}, {"stops": [{"place": "Kyoto", "nights": 99}]}, {"stops": [{"place": "Kyoto", "nights": 1, "picks": ["t3"]}]},
                                    {"stops": [{"place": "Kyoto", "nights": 1, "picks": [["t1"]]}]}, {"stops": [{"place": "Kyoto", "nights": 1}] * 9}, {"stops": [{"place": "Kyoto", "nights": 30}] * 3}])
def test_bad_plans_are_refused(change, quiet):
    with pytest.raises(ValueError):
        trip.save(body(**change))
    assert not list(quiet.rglob("*.json"))


@pytest.mark.parametrize("bad", ["../../etc/passwd", "", None, "ABCDEF123456", "0" * 13])
def test_trip_names_cant_leave_the_folder(bad):
    with pytest.raises(ValueError, match="find that trip"):
        trip.load(bad)


def test_report_works_without_claude_or_internet():
    r = trip.build(trip.load(trip.save(body())["id"]))
    assert r["nights"] == 5 and r["summary_by"] == "rules" and [s["weather"]["kind"] for s in r["stops"]] == ["none", "none"]
    assert r["cost"]["missing"] == ["Kiyomizu-dera", "Garden walk", "Kyoto to Tokyo"] and r["cost"]["usd"] is None
    hotel = r["cost"]["rows"][0]
    assert (hotel["low"], hotel["high"], hotel["basis"]) == (14000 * 5 * 2, 28000 * 5 * 2, "My guess")  # three people need two rooms
    assert sum(r["odds"]["chances"]) == pytest.approx(1, abs=.001) and r["cost"]["low"] == sum(x["low"] for x in r["cost"]["rows"])


def test_only_what_the_page_shows_is_kept(claude):
    claude["summary"] = "word " * 60
    id_ = trip.save(body())["id"]
    trip.check(id_, lambda m: None)
    r = trip.build(trip.load(id_))
    kyoto = r["stops"][0]
    a, b = kyoto["picks"]
    assert (a["status"], a["price_yen"]) == ("confirmed", 1500)
    assert (b["status"], b["price_yen"], b["booking"], b["note"]) == ("unverified", None, "unknown", "")  # an unbacked claim shows nothing
    assert kyoto["hotel"]["low"] == 15000 and kyoto["stay"]["high"] == 3
    assert [i["name"] for i in kyoto["ideas"]] == ["Moss Museum"] and kyoto["ideas"][0]["price_yen"] == 0 and kyoto["ideas_dropped"] == 2
    leg, rows = r["legs"][0], {x["name"]: x for x in r["cost"]["rows"]}
    assert leg["status"] == "amount" and "14170円" in leg["quote"]  # the page's own words replace Claude's
    assert (rows["Between stops"]["low"], rows["Between stops"]["high"]) == (0, 14170 * 3)
    assert rows["Tickets"]["low"] == rows["Tickets"]["high"] == 4500 and r["cost"]["missing"] == ["Garden walk"]
    assert rows["Hotels"]["basis"].startswith("Looked up for 1 of 2")


def test_a_summary_with_a_made_up_number_is_thrown_away(claude):
    id_ = trip.save(body())["id"]
    claude["summary"] = "You have 5 nights. " + "A calm trip awaits you. " * 12
    trip.check(id_, lambda m: None)
    assert trip.build(trip.load(id_))["summary_by"] == "claude"
    n = len(claude["asked"])
    claude["summary"] = "Budget 987,654 yen. " + "A calm trip awaits you. " * 12
    trip.check(id_, lambda m: None)
    r = trip.build(trip.load(id_))
    assert r["summary_by"] == "rules" and "thrown away" in r["summary_note"]
    assert len(claude["asked"]) == n + 1  # lookups are reused, only the summary is asked again


def test_comments_cant_smuggle_in_numbers():
    s, known = {"place": "Kyoto", "picks": ["t1"]}, {t["id"]: t for t in THINGS}
    raw = {"picks": [{**ANSWER["picks"][0], "note": "The hall costs 999 yen more."}], "ideas": [{**ANSWER["ideas"][0], "why": "Entry is 700 yen."}, {**ANSWER["ideas"][0], "name": "Other", "name_in_quote": "Other"}]}
    got = trip.check_stop(raw, s, known, THINGS, {}, lambda titles: {})
    assert got["picks"]["t1"]["note"] == "" and got["picks"]["t1"]["price_yen"] == 1500 and [i["why"] for i in got["ideas"]] == [""] and got["ideas_dropped"] == 1
    assert trip.backed("Closed on 3 May", "Closed 3 May 2027") and trip.backed("Quiet early on.", "")


def test_stopping_saves_nothing(claude, monkeypatch):
    id_ = trip.save(body())["id"]
    trip.stop(id_)
    with pytest.raises(trip.Stopped):
        trip.check(id_, lambda m: None)
    assert trip.load(id_)["found"] is None and id_ not in trip._stop


def test_claude_gets_no_files_commands_or_keys(monkeypatch):
    seen = {}

    class Fake:
        pid, returncode = 1, 0

        def __init__(self, cmd, **k):
            seen.update(cmd=cmd, **k)

        def communicate(self, prompt, timeout):
            return json.dumps({"is_error": False, "structured_output": {"ok": 1}}), ""

        def poll(self):
            return 0

        def wait(self):
            return 0
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setattr(trip, "find_claude", lambda: "/bin/claude")
    monkeypatch.setattr(trip.subprocess, "Popen", Fake)
    assert trip.ask_claude("0" * 12, "hi", {}) == {"ok": 1}
    c = seen["cmd"]
    assert c[c.index("--tools") + 1] == "WebSearch,WebFetch" and "--strict-mcp-config" in c and c[c.index("--setting-sources") + 1] == ""
    assert "ANTHROPIC_API_KEY" not in seen["env"] and "viability" not in seen["cwd"] and "hi" not in c


@pytest.mark.parametrize("url", ["http://example.com", "https://127.0.0.1/", "https://localhost/", "https://192.168.1.1/", "https://10.0.0.5/x", "file:///etc/passwd", "https://user@8.8.8.8/", "https://8.8.8.8:8443/", "", None])
def test_links_cant_reach_this_computer(url):
    assert not trip.public_https(url)


def test_amounts_and_sellers():
    assert trip.has_amount("大人 １，５００円", 1500) and not trip.has_amount("¥11,500", 1500) and not trip.has_amount("¥15,000", 1500)
    assert trip.seller("https://www.kiyomizudera.or.jp/en", ["kiyomizudera.or.jp"]) == "official" and trip.seller("https://www.klook.com/x", []) == "reseller"
    assert trip.seller("https://www.env.go.jp/x", []) == "government" and trip.seller("https://notgo.jp", []) == "other" and trip.seller("https://evilklook.com", []) == "other"


def test_dates_weather_and_shorter_route(monkeypatch):
    today = date(2026, 12, 24)
    monkeypatch.setattr(trip, "normals", lambda p: [{"high": 9, "low": 1, "wet_share": .25}] * 12)
    monkeypatch.setattr(fresh, "weather", lambda p: {"ok": True, "checked": "now", "days": [{"date": (today + timedelta(days=i)).isoformat(), "high": 10 + i, "low": i, "rain_mm": i % 2, "snow_cm": 0} for i in range(7)]})
    assert trip.weather_for("Kyoto", today, 3, today) == {"kind": "forecast", "high": 13, "low": 0, "wet_days": 2, "days": 4, "checked": "now", "wet_share": .5}
    assert trip.weather_for("Kyoto", today + timedelta(days=5), 3, today)["kind"] == "typical"  # a half-covered stay is not a forecast
    assert trip.shorter_order(["Tokyo", "Kyushu", "Osaka", "Hiroshima"])["route"] == ["Tokyo", "Osaka", "Hiroshima", "Kyushu"] and trip.shorter_order(["Tokyo", "Kyoto"]) is None
    assert [len(d["do"]) for d in trip.by_day(today, 3, ["a", "b"])] == [1, 1, 0] and trip.span(date(2026, 12, 30), date(2027, 1, 2)) == "30 Dec 2026 – 2 Jan 2027"
