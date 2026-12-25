import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import things  # noqa: E402

SRC = {"vid": {"segments": [{"start": 5, "text": "We walked up to"}, {"start": 9.5, "text": "<font color=#fff>the old castle</font> at noon"}], "channel_or_pub": "C",
               "title": "T", "publish_date": "2025-01-02", "source_url": "https://www.youtube.com/watch?v=vid", "sponsored": 0},
       "clip:a": {"quote_text": "the view was really cool", "clip_link": "https://e.com/ep", "channel_or_pub": "P", "title": "E",
                  "publish_date": "2024-01-02", "sponsored": "1"}}
ROW = dict(source="vid", place="Kyoto", season="spring", kind="see", basis="did", name="Castle", tip="Go early.", quote="the old castle at noon")


def test_quotes_get_the_right_moment():
    (a, b), bad = things.check([ROW, {**ROW, "source": "clip:a", "quote": "the view was"}], SRC)
    assert not bad and a["link"].endswith("t=9s") and a["quote"] == "the old castle at noon" and not a["sponsored"]
    assert b["link"] == "https://e.com/ep" and b["sponsored"]
    assert things.check([{**ROW, "quote": "walked up to the old"}], SRC)[0][0]["link"].endswith("t=5s")


@pytest.mark.parametrize("change", [{"quote": "the ancient castle"}, {"quote": ""}, {"source": "gone"}, {"place": "Paris"}, {"season": ""},
                                    {"kind": "nap"}, {"basis": "heard"}, {"name": " "}])
def test_anything_unsupported_is_refused(change):
    good, bad = things.check([{**ROW, **change}], SRC)
    assert not good and len(bad) == 1


def test_one_bad_line_leaves_the_site_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(things, "DATA", tmp_path)
    monkeypatch.setattr(things, "SITE", tmp_path / "site")
    monkeypatch.setattr(things, "sources", lambda: SRC)
    path, head = tmp_path / "things_to_do_japan.psv", "|".join(ROW)
    path.write_text(head + "\n" + "|".join(ROW.values()) + "\n")
    things.main()
    saved = (tmp_path / "site" / "things.json").read_text()
    assert json.loads(saved)[0]["name"] == "Castle"
    path.write_text(path.read_text() + "|".join({**ROW, "name": "Moat", "quote": "never said"}.values()) + "\n")
    with pytest.raises(SystemExit, match="Moat"):
        things.main()
    assert (tmp_path / "site" / "things.json").read_text() == saved


FACT = dict(place="Kyoto", season="spring", name="Castle", status="outdated", note="It moved.", link="https://e.com/a", source="official", checked="2026-12-24")


def test_a_fact_check_is_added_without_touching_the_suggestion():
    (g,), _ = things.check([ROW], SRC)
    before = dict(g)
    assert things.fact_checks([FACT], [g]) == []
    assert g.pop("check") == {k: FACT[k] for k in ("status", "note", "link", "source", "checked")} and g == before
    assert things.fact_checks([], [g]) == [] and g["check"] is None
    assert things.fact_checks([{**FACT, "status": "unverified", "link": "", "source": ""}], [g]) == []


@pytest.mark.parametrize("change", [{"status": "true"}, {"note": ""}, {"link": ""}, {"link": "http://e.com"}, {"link": "javascript:alert(1)"}, {"source": "blog"},
                                    {"checked": "today"}, {"name": "Moat"}, {"season": "winter"}, {"checked": None}])
def test_a_fact_check_without_backing_is_refused(change):
    good, _ = things.check([ROW], SRC)
    assert len(things.fact_checks([{**FACT, **change}], good)) == 1 and good[0]["check"] is None


def test_the_same_suggestion_is_not_checked_twice():
    good, _ = things.check([ROW], SRC)
    assert "twice" in things.fact_checks([FACT, FACT], good)[0]
