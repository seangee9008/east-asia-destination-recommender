"""Offline checks: python -m pytest -q studio"""
import json
import sys
import threading
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import fresh  # noqa: E402
import intake  # noqa: E402
import rank  # noqa: E402
import schema  # noqa: E402
import server  # noqa: E402
import store  # noqa: E402

def offline(url, **params):
    raise OSError("tests never use the internet")


GOOD = "We visited Kyoto in winter and it was quiet and easy, the 40 minute train from the station was on time and worth it."
FILL = " We walked around the temple and the market near the station for two hours and then took the bus back to our hotel."


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(schema, "DATA", tmp_path)
    monkeypatch.setattr(store, "_backed_up", False)
    server.UNDO.clear()
    fresh._cache.clear()
    monkeypatch.setattr(fresh, "fetch", offline)
    return tmp_path


def article(words=900, **change):
    text = "\n".join([GOOD + FILL * 3, "In summer Tokyo was packed and humid, avoid it, we waited 50 minutes in a queue." + FILL * 3] * (words // 150 + 1))
    return {"kind": "article", "url": "https://example.com/trip", "title": "Two weeks in Japan", "channel": "Example",
            "date": date(2025, 2, 1), "duration": None, "id": "abc", "text": text, **change}


def video(**change):
    return {"kind": "youtube", "id": "abcdefghijk", "url": "https://www.youtube.com/watch?v=abcdefghijk", "short": False, "info": {}, "title": "Kyoto trip",
            "channel": "Chan", "duration": 1500, "date": date(2025, 2, 1), "width": 1920, "height": 1080, **change}


def test_article_goes_to_the_review_file_unlabeled(monkeypatch):
    monkeypatch.setattr(intake, "look_up", lambda u, g: article())
    out = intake.add("https://example.com/trip", {}, lambda m: None)
    df = store.read()
    assert out["clips"] == len(df) > 0 and out["evidence_only"] is None
    assert set(df.viable) == {""} and set(df.country) == {"Japan"}
    with pytest.raises(intake.Refused, match="already have"):
        intake.add("https://example.com/trip", {}, lambda m: None)


@pytest.mark.parametrize("change,why", [({"short": True, "duration": 45}, "Short"), ({"duration": 600}, "20 minutes"),
                                        ({"date": date(2022, 1, 1)}, "2024"), ({"height": 3000}, "vertical")])
def test_clips_outside_the_rules_never_reach_training(monkeypatch, change, why):
    words = [{"start": i * 9, "end": i * 9 + 9, "text": GOOD + FILL * 3} for i in range(3)]
    monkeypatch.setattr(intake, "look_up", lambda u, g: video(**change))
    monkeypatch.setattr(intake, "read_captions", lambda info: (words, "creator captions"))
    out = intake.add("x", {}, lambda m: None)
    assert why in out["evidence_only"] and out["clips"] > 0
    assert store.read().empty and len(store.read(store.evidence_path())) == out["clips"]
    assert not list(schema.DATA.glob("raw/**/*.json"))  # the pipeline's own draft step can't pick it up either


def test_korea_is_shown_but_not_trained_on(monkeypatch):
    text = ("We visited Seoul in winter and it was quiet and easy, the 40 minute train was worth it." + FILL * 4 + "\n") * 10
    monkeypatch.setattr(intake, "look_up", lambda u, g: article(text=text, title="Seoul"))
    assert "South Korea" in intake.add("x", {}, lambda m: None)["evidence_only"] and store.read().empty


def test_bot_check_is_explained_and_not_retried(monkeypatch):
    calls = []

    def blocked(url):
        calls.append(url)
        raise RuntimeError("Sign in to confirm you're not a bot")
    monkeypatch.setattr(intake, "youtube_info", blocked)
    with pytest.raises(intake.Refused, match="bot check"):
        intake.look_up("https://youtu.be/abcdefghijk", {})
    assert len(calls) == 1


@pytest.mark.parametrize("url", ["http://127.0.0.1:8520/api/status", "http://localhost/x", "http://192.168.1.1/", "http://169.254.169.254/", "file:///etc/passwd", "http://[::1]/"])
def test_private_addresses_are_refused(url):
    with pytest.raises(intake.Refused):
        intake.check_public(url)


@pytest.mark.parametrize("url,message", [("https://open.spotify.com/episode/x", "Apple Podcasts"), ("https://www.youtube.com/@chan", "one video"),
                                         ("https://podcasts.apple.com/us/podcast/x/id123", "whole show")])
def test_links_that_cannot_work_say_what_to_do(url, message):
    with pytest.raises(intake.Refused, match=message):
        intake.look_up(url, {})


def seed(n=6):
    base = dict.fromkeys(store.REVIEW_COLS, "")
    base.update(keep="y", country="Japan", region_tier="major_hub", budget="mid", style="solo", sponsored="0", source_type="article", channel_or_pub="A",
                quote_text="q", title="t", publish_date="2025-01-01", clip_link="https://e.com", source_url="https://e.com")
    store.append([{**base, "clip_id": f"c{i}", "destination": ["Tokyo", "Kyoto"][i % 2], "season": ["winter", ""][i % 2], "month": "1" if i % 2 == 0 else "",
                   "episode_or_article_id": f"e{i // 3}"} for i in range(n)])


ANSWER = dict(season="winter", destination="Tokyo", budget="mid", style="solo", friction_tags=["crowds"], sponsored=False)


def test_label_undo_and_drop():
    seed()
    before = store.read()
    server.save_label({"clip_id": "c0", "viable": "1", **ANSWER, "season": "summer"})
    row = store.read().iloc[0]
    assert (row.viable, row.season, row.month, row.friction_tags) == ("1", "summer", "", "crowds")  # January can't be summer
    server.save_label({"clip_id": "c1", "drop": True})
    p = server.progress()
    assert p["need"]["clips"]["have"] == 1 and p["dropped"] == 1 and p["waiting"] == 4 and not p["ready"]
    server.undo()
    server.undo()
    assert store.read().equals(before)
    assert len(list(schema.DATA.glob("review_japan.backup-*.csv"))) == 1


@pytest.mark.parametrize("change", [{"viable": ""}, {"viable": "0.7"}, {"season": ""}, {"destination": "Paris"}, {"friction_tags": ["made_up"]}])
def test_bad_labels_change_nothing(change):
    seed()
    before = store.read()
    with pytest.raises(ValueError):
        store.label("c0", {"viable": "1", **ANSWER, **change})
    assert store.read().equals(before)


def test_another_programs_edit_is_kept():
    seed()
    first = [True]

    def edit(df):
        if first.pop() if first else False:  # someone else saves while we are working
            other = store.read()
            other.loc[3, "quote_text"] = "edited elsewhere"
            other.to_csv(store.review_path(), index=False)
        df.loc[0, "viable"] = "1"
        return df, None
    store.change(edit)
    df = store.read()
    assert df.viable[0] == "1" and df.quote_text[3] == "edited elsewhere"


def test_queue_hides_guesses_and_prefers_new_ground():
    seed()
    q = server.queue()
    assert len(q["clips"]) == 6 and not {"viable", "p_viable", "score"} & set(q["clips"][0])
    rows = [{"destination": d, "season": s, "country": "Japan", "region_tier": "major_hub", "budget": "mid", "channel_or_pub": c, "episode_or_article_id": c}
            for d, s, c in [("Tokyo", "winter", "a")] * 6 + [("Kyoto", "summer", "b")]]
    places = [{"destination": d, "country": "Japan", "region_tier": "major_hub"} for d in ("Tokyo", "Kyoto")]
    assert rank.next_clips(rows, [0, 1, 2, 3], [4, 5, 6], places, 1) == [6]


@pytest.fixture
def site():
    s = server.make(0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    port = s.server_address[1]

    def call(path, body=None, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    yield call
    s.shutdown()


def test_server_is_closed_to_other_sites(site):
    assert site("/api/status")[0] == 200 and site("/index.html")[0] == 200
    assert site("/api/status", Origin="https://evil.example")[0] == 403
    assert site("/api/status", Host="evil.example")[0] == 403  # DNS rebinding
    assert site("/api/undo", {}, **{"Content-Type": "text/plain"})[0] == 403
    assert site("/../data/review_japan.csv")[0] == 404 and site("/demo/.parts/fit.json")[0] == 404
    assert site("/api/update", {})[0] == 400  # not enough labels


def test_ask_uses_only_real_numbers_and_quotes(site, monkeypatch):
    import chat
    monkeypatch.setattr(chat, "folder", lambda: chat.WEB / "demo")
    status, raw = site("/api/ask", {"question": "Kyoto or Osaka in spring?"})
    a = json.loads(raw)
    f = chat.facts()
    assert status == 200 and a["ask"]["tool"] == "compare" and a["sample"]
    assert {r["name"]: r["value"] for r in a["rows"]} == {p: chat.say(f.score(p, "spring")) for p in ("Kyoto", "Osaka")}
    assert {q["text"] for q in a["quotes"]} <= {c["quote_text"] for c in f.clips}
    after = json.loads(site("/api/ask", {"question": "what about winter?", "before": a["ask"]})[1])
    assert after["ask"]["places"] == ["Kyoto", "Osaka"] and after["ask"]["season"] == "winter"


@pytest.mark.parametrize("q", ["Do I need a visa for Japan?", "did anyone try helicopter skiing", "What should I pack for Hokkaido? I like to pack light",
                               "Suggest a ramen place in Fukuoka"])
def test_ask_admits_what_it_cannot_answer(q, monkeypatch):
    import chat
    monkeypatch.setattr(chat, "folder", lambda: chat.WEB / "demo")
    a = chat.answer(q)
    assert ("can't answer" in a["text"] or "No clips cover" in a["text"]) and not a["rows"] and not a["quotes"]


def test_ask_rejects_junk(site):
    assert site("/api/ask", {"question": " "})[0] == 400 and site("/api/ask", {"question": "x" * 501})[0] == 400
    junk = {"tool": "rm -rf", "places": ["<script>"]}
    assert server.clean_context(junk) is None and server.clean_context({**junk, "tool": "place"})["places"] == []
    assert site("/api/ask", {"question": "what about winter?", "before": {"tool": "place", "places": ["<script>"]}})[0] == 200


@pytest.mark.parametrize("split", ["dev", "test", "reach_dev", "reach_test"])
def test_question_reading_has_not_slipped(split):
    import chat
    import evaluate_chat
    ok, n, wrong = evaluate_chat.grade(split, chat.understand)
    assert ok == n, [w["q"] for w, _ in wrong]


# ---- out-of-date information ----
@pytest.mark.parametrize("text,published,want", [
    ("It was 1,000 yen", "2024-06-01", "Price: at least 2 years old"), ("It was 1,000 yen", "2026-11-01", None),
    ("The museum is closed for repairs", "2026-08-01", "Opening or closure"), ("It was humid", "2026-08-01", "not a forecast"),
    ("The garden was quiet and lovely", "2024-01-01", None), ("It was 1,000 yen", "", "Price: no date")])
def test_old_claims_are_flagged(text, published, want):
    got = fresh.outdated(text, published, today=date(2026, 12, 24))
    assert (want is None and not got) or any(want in g for g in got)


def feeds(hours_old=0, code="06", status="発表"):
    now = datetime.now(timezone.utc) - timedelta(hours=hours_old)

    def fetch(url, **_):
        if "map_time" in url:
            return {"latestControlDatetime": now.strftime("%Y-%m-%dT%H:%M:%SZ")}
        if "map.json" in url:
            return [{"warning": {"class10Items": [{"areaCode": "260010", "kinds": [{"code": code, "status": status}]}, {"areaCode": "130020", "kinds": [{"code": "05", "status": "発表"}]}]}}]
        if "frankfurter" in url:
            return {"date": str(now.date()), "rates": {"JPY": 160, "KRW": 1300, "CNY": 7}}
        return {"utc_offset_seconds": 32400, "current": {"time": (now + timedelta(hours=9)).strftime("%Y-%m-%dT%H:%M"), "temperature_2m": 8, "weather_code": 0},
                "daily": {"time": ["2026-12-25"], "weather_code": [73], "temperature_2m_max": [5], "temperature_2m_min": [-1], "precipitation_sum": [4], "snowfall_sum": [6]}}
    return fetch


def test_live_conditions(site, monkeypatch):
    monkeypatch.setattr(fresh, "fetch", feeds())
    d = json.loads(site("/api/live?place=Kyoto")[1])
    assert d["weather"]["now"] == 8 and d["warnings"]["items"] == [{"level": 2, "text": "Heavy snow warning"}] and d["money"]["text"] == "¥1,000 is about $6.25"
    assert fresh.warnings("Tokyo")["items"] == []  # the storm is on Tokyo's remote islands
    assert site("/api/live?place=Atlantis")[0] == 400


def test_a_feed_that_stopped_updating_is_not_trusted(monkeypatch):
    monkeypatch.setattr(fresh, "fetch", feeds(hours_old=24 * 200))
    d = fresh.live("Kyoto")
    assert not any(d[k]["ok"] for k in ("weather", "warnings", "money"))
    assert "couldn't check" in fresh.warning_line("Kyoto") and "No official" not in fresh.warning_line("Kyoto")


def test_no_internet_is_reported_not_hidden():
    import chat
    assert not any(fresh.live("Kyoto")[k]["ok"] for k in ("weather", "warnings", "money"))
    a = chat.answer("what's the weather in Osaka tomorrow")
    assert "couldn't get the forecast" in a["text"] and "couldn't check" in a["text"] and not a["rows"]


def test_unknown_warning_codes_still_show(monkeypatch):
    monkeypatch.setattr(fresh, "fetch", feeds(code="77", status="something new"))
    assert "Unrecognized" in fresh.warnings("Kyoto")["items"][0]["text"]
    fresh._cache.clear()
    monkeypatch.setattr(fresh, "fetch", feeds(status="解除"))
    assert fresh.warnings("Kyoto")["items"] == []


def test_age_flags_never_touch_labels():
    seed()
    store.change(lambda df: (df.assign(quote_text="It was 1,000 yen", publish_date="2024-01-01"), None))
    before = store.read()
    assert all(c["outdated"] for c in server.queue()["clips"]) and all(c["outdated"] for c in server.evidence()["clips"])
    assert store.read().equals(before)


def test_looked_up_prices_expire_too():
    clip = {"price_now": "3,140 yen", "price_checked": "2026-12-24"}
    assert fresh.price_now(clip, date(2027, 1, 5)) == ["Price now: 3,140 yen (checked 2026-12-24)"]
    assert "check again" in fresh.price_now(clip, date(2027, 9, 1))[0] and fresh.price_now({}) == []


def test_labeling_keeps_extra_columns():
    seed()
    store.change(lambda df: (df.assign(price_now="3,140 yen", quote_raw="raw"), None))
    server.save_label({"clip_id": "c0", "viable": "1", **ANSWER})
    assert set(store.read().price_now) == {"3,140 yen"} and set(store.read().quote_raw) == {"raw"}


def test_a_persons_answer_replaces_an_ai_estimate():
    seed()
    store.change(lambda df: (df.assign(viable="0", label_by="ai_estimate"), None))
    before = store.read()
    server.save_label({"clip_id": "c0", "viable": "1", **ANSWER})
    assert list(store.read().label_by[:2]) == ["person", "ai_estimate"]
    server.undo()
    assert store.read().equals(before)


def test_ask_lists_things_to_do(tmp_path, monkeypatch):
    import chat
    for n in ("clips.json", "model.json"):
        (tmp_path / n).write_text((chat.WEB / "demo" / n).read_text())
    monkeypatch.setattr(chat, "folder", lambda: tmp_path)
    assert "don't mention" in chat.answer("what is there to do in Kyoto in spring?")["text"]
    base = dict(place="Kyoto", season="spring", kind="see", channel="C", title="T", date="2025-01-01", link="https://e.com", quote="q", tip="Go early.")
    (tmp_path / "things.json").write_text(json.dumps([{**base, "name": "Told about", "basis": "suggested"}, {**base, "name": "Went to", "basis": "did"},
                                                      {**base, "name": "Snack", "kind": "eat", "basis": "did", "season": "summer"}]))
    a = chat.answer("what is there to do in Kyoto in spring?")
    assert [r["name"] for r in a["rows"]] == ["Went to", "Told about"] and [q["verdict"] for q in a["quotes"]] == ["did it", "suggested it"]
    assert [r["name"] for r in chat.answer("what should I eat in Kyoto?")["rows"]] == ["Snack"]
    assert chat.understand("what goes wrong in Kyoto?")["tool"] == "problems" and server.clean_context(a["ask"])["tool"] == "things"


def test_ask_passes_on_a_failed_fact_check():
    import chat
    said = {"tip": "All in the Daimaru store."}
    assert chat.tip(said) == chat.tip({**said, "check": None}) == chat.tip({**said, "check": {"status": "confirmed", "note": "Yes."}}) == said["tip"]
    assert chat.tip({**said, "check": {"status": "outdated", "note": "They moved."}}).endswith("Correction: They moved.")
    assert "Couldn't verify" in chat.tip({**said, "check": {"status": "unverified", "note": "?"}})


def test_a_quote_carries_its_correction(tmp_path, monkeypatch):
    import chat
    monkeypatch.setattr(chat, "folder", lambda: tmp_path)
    assert chat.corrections("a") == []
    (tmp_path / "checks.json").write_text(json.dumps({"a": [{"claim": "It costs ¥300", "status": "outdated", "note": "It's ¥470."},
                                                            {"claim": "It opens at 9", "status": "confirmed", "note": "Yes."}]}))
    assert chat.corrections("a") == ['Outdated or wrong: "It costs ¥300." It\'s ¥470.'] and chat.corrections("b") == []
