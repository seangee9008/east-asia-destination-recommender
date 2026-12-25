"""Offline checks for finding and proposing episodes."""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import discover  # noqa: E402


def ep(i, title, channel="c", season_month=7, **kw):
    return discover.judge({"id": f"v{i}", "title": title, "channel": channel, "duration": 1500, "url": "https://y/watch?v=1",
                           "description": "", "date": date(2025, season_month, 1), "captions": "auto captions", **kw})


def test_loose_titles_are_rejected():
    for bad in ("Solo Travel vs. Group Travel ft. Ryotaro Sakurai", "Top 10 Places to Visit in Japan", "15 Mistakes Tourists Make in Japan",
                "Tokyo Walking Tour 4K", "Japan Airlines Business Class Trip", "3 Days Osaka to Korea by Ferry", "Japanese Food Is Great",
                "What Caused Japan's Worst Wildfire in 50 Years This Week?", "Japan's Bumping Men at Train Stations", "Parenting in Japan: Tips"):
        assert discover.rate(bad)[2], bad
    for good in ("10 Days in Tohoku: winter road trip", "Japan Travel Mistakes We Made", "A Week in Kyushu"):
        assert not discover.rate(good)[2], good


def test_rank_ignores_length_and_date():
    a, b = ep(1, "Tohoku winter trip"), ep(2, "Tohoku winter trip", duration=9000, date=date(2026, 7, 1))
    assert a["score"] == b["score"] > ep(3, "Japan trip")["score"]


def test_hard_rules_still_apply():
    assert ep(1, "Japan trip", duration=1199)["reject"] and ep(1, "Japan trip", date=date(2023, 5, 1))["reject"]
    assert ep(1, "Japan trip", url="https://y/shorts/1")["reject"] and not ep(1, "Japan trip")["reject"]


def test_season_prefers_what_is_stated():
    assert discover.trip_season("Hokkaido in winter", "", date(2025, 7, 1)) == ("winter", "stated")
    assert discover.trip_season("Japan trip", "", date(2025, 7, 1)) == ("summer", "guess from upload date")


def test_choice_covers_seasons_and_limits_repeats():
    eps = [ep(f"{m}{i}", "Tokyo trip" if i < 5 else "Kyushu trip", channel=f"c{m}{i // 2}", season_month=m) for m in (1, 4, 7, 10) for i in range(8)]
    got = discover.choose(eps, 4)
    assert {e["season"] for e in got} == {"spring", "summer", "autumn", "winter"} and len(got) == 16
    for s in ("spring", "winter"):
        assert sum(e["region"] == "Tokyo" for e in got if e["season"] == s) == 2


def test_caption_type():
    assert discover.caption_type({"subtitles": {"en-GB": []}, "automatic_captions": {"en-orig": []}}) == "creator captions"
    assert discover.caption_type({"language": "en", "automatic_captions": {"en": []}}) == "auto captions"
    assert discover.caption_type({"language": "th", "automatic_captions": {"en": []}}) is None
    assert discover.caption_type({"subtitles": {"en": []}}) is None  # silent video with on-screen text


def test_some_picks_are_about_what_went_wrong():
    eps = [ep(i, "Tohoku summer trip", channel=f"c{i}") for i in range(5)] + [ep(9, "Japan trip mistakes", channel="m")]
    assert any("mistakes" in e["title"] for e in discover.choose(eps, 2))


def test_bot_check_stops_lookups(tmp_path, monkeypatch):
    calls = []

    def refuse(url, **kw):
        calls.append(url)
        raise RuntimeError("Sign in to confirm you're not a bot")
    monkeypatch.setattr(discover, "DATA", tmp_path)
    monkeypatch.setattr(discover, "youtube_info", refuse)
    assert discover.details([{"id": str(i), "url": str(i), "title": "t"} for i in range(5)], pause=0) == [] and len(calls) == 1
