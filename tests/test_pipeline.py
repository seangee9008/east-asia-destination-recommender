"""Offline checks on synthetic data: python -m pytest -q"""
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]


def run(tmp, *cmd, ok=True):
    env = {**os.environ, "VIABILITY_DATA": str(tmp), "VIABILITY_MODELS": str(tmp / "models")}
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    run(tmp, "tests/synthetic.py")
    run(tmp, "src/features.py", "draft", "--stage", "smoke")
    assert "No labeled clips" in run(tmp, "src/features.py", "build", "--stage", "smoke", ok=False)
    run(tmp, "tests/synthetic.py", "--label")
    assert "FAIL" not in run(tmp, "src/features.py", "build", "--stage", "smoke", "--sentiment", "lexicon")
    return tmp


# Each row corrupts the good table; the named check must fail.
@pytest.mark.parametrize("sql,check", [
    ("ALTER TABLE clips_smoke ADD COLUMN extra INTEGER", "1b"),
    ("ALTER TABLE clips_smoke ALTER COLUMN season DROP NOT NULL; UPDATE clips_smoke SET season = NULL", "1d"),
    ("UPDATE clips_smoke SET season = 'monsoon'", "1f"),
    ("UPDATE clips_smoke SET friction_tags = ['made_up']", "1f"),
    ("UPDATE clips_smoke SET duration_sec = 1199 WHERE source_type != 'article'", "2 "),
    ("UPDATE clips_smoke SET duration_sec = NULL WHERE source_type != 'article'", "2 "),
    ("UPDATE clips_smoke SET source_url = 'https://youtube.com/shorts/x'", "2 "),
    ("UPDATE splits_smoke SET split = 'test' WHERE clip_id = (SELECT min(clip_id) FROM splits_smoke WHERE split = 'train')", "3 "),
    ("UPDATE clips_smoke SET viable = 1.2", "4 "),
    ("UPDATE clips_smoke SET sample_weight = 0", "4 "),
    ("UPDATE clips_smoke SET title = ''", "5 "),
    ("UPDATE clips_smoke SET clip_link = 'https://www.youtube.com/watch?v=x' WHERE start_sec IS NOT NULL", "5 "),
])
def test_gate_catches(built, monkeypatch, sql, check):
    import duckdb
    import schema
    monkeypatch.setattr(schema, "DATA", built)
    con = duckdb.connect()
    con.execute(f"ATTACH '{built / 'viability.duckdb'}' AS src (READ_ONLY)")
    con.execute("CREATE TABLE splits_smoke AS FROM src.splits_smoke")
    schema.create_table(con, "clips_smoke")
    con.execute("INSERT INTO clips_smoke FROM src.clips_smoke")
    assert all(ok for _, ok, _ in schema.run_gate(con))
    con.execute(sql)
    assert check in [n[:2] for n, ok, _ in schema.run_gate(con) if not ok]


def test_centering_uses_training_clips_only(built, monkeypatch):
    import schema
    monkeypatch.setattr(schema, "DB", built / "viability.duckdb")
    con = schema.connect(read_only=True)
    df = con.execute("SELECT * FROM clips_smoke JOIN splits_smoke USING (clip_id)").df()
    tr = df[df.split == "train"]
    want = df.net_sentiment - df.channel_or_pub.map(tr.groupby("channel_or_pub").net_sentiment.mean()).fillna(tr.net_sentiment.mean())
    assert np.allclose(df.channel_centered_sentiment, want)
    con.close()


def test_reject_rules():
    from ingest import parse_duration, reject_reason
    ep = {"url": "https://y/watch", "duration": 1200, "date": date(2025, 1, 1), "title": "Japan trip"}
    assert reject_reason(ep, {}) is None
    for change in ({"duration": 1199}, {"duration": None}, {"url": "https://y/shorts/a"}, {"date": date(2023, 12, 31)},
                   {"date": None}, {"width": 1080, "height": 1920}):
        assert reject_reason({**ep, **change}, {})
    assert reject_reason(ep, {"include": "korea"}) and reject_reason(ep, {"exclude": "japan"})
    assert [parse_duration(x) for x in ("2:01:00", "121:00", "7260", "", "x")] == [7260, 7260, 7260, None, None]


def test_text_features():
    from features import month_of, season_of, specificity
    assert month_of("it may rain") is None and month_of("we went in May") == 5
    assert season_of("the hot springs were nice", None) is None and season_of("in winter", None) == "winter"
    assert specificity("The 7:40 am train took 95 minutes") > specificity("magical amazing vibes everywhere")


def test_train_and_app(built):
    out = run(built, "src/train.py", "--stage", "smoke")
    assert "Leave-one-channel-out" in out
    run(built, "-c", "from streamlit.testing.v1 import AppTest\n"
        "a = AppTest.from_file('app.py', default_timeout=60).run()\n"
        "assert not a.exception, a.exception\n"
        "assert any('Not enough data' in w.value for w in a.warning) and len(a.info) == 2\n"
        "assert not any('model ' in c.value and '%' in c.value for c in a.caption)\n"
        "import json; d = json.loads(a.get('plotly_chart')[0].proto.spec)['data']\n"
        "assert len(d) == 1 and 'right' not in str(d[0].get('textposition'))  # disagreement marks stay inside their cell\n"
        "a.sidebar.selectbox[0].select('Japan').run(); assert not a.exception, a.exception\n"
        "[t.set_value(True) for t in a.sidebar.toggle]; a.run(); assert not a.exception, a.exception\n")


def test_smooth_trips_survive_slicing():
    from features import slice_episode
    say = lambda t: {"start": 0, "end": 9, "text": t + " and then we kept on talking about it" * 12}  # noqa: E731
    meta = {"country": "Japan", "source_type": "youtube_video", "channel_or_pub": "x", "episode_or_article_id": "x",
            "title": "x", "duration_sec": 2000, "publish_date": "2025-01-01", "source_url": "u",
            "local_or_repeat": 0, "sponsored": 0, "segments": [say("Kanazawa in winter was quiet and easy")]}
    clips = slice_episode(meta)
    assert len(clips) == 1 and clips[0]["destination"] == "Hokuriku" and clips[0]["friction_tags"] == ""


def test_japan_only_fetch_takes_several_per_source(tmp_path, monkeypatch):
    import types
    import ingest
    eps = [{"id": f"e{i}", "title": t, "duration": 3000 + i, "url": f"https://x/{i}", "date": date(2025, 1 + i, 1), "reject": None}
           for i, t in enumerate(["a", "Our Brutally Honest Review of Japan", "b", "c", "d"])]
    monkeypatch.setattr(ingest, "RAW", tmp_path)
    monkeypatch.setattr(ingest, "list_episodes", lambda src, limit: [dict(e) for e in eps])
    for fn in ("fetch_rss", "fetch_youtube"):
        monkeypatch.setattr(ingest, fn, lambda ep, folder: {"segments": []})
    ingest.fetch(types.SimpleNamespace(stage="smoke", country="Japan", episodes=3, limit=9))
    japan = {s["id"] for s in ingest.load_config()["sources"] if s["country"] == "Japan"}
    assert {p.name for p in (tmp_path / "smoke").iterdir()} == japan
    assert all(len(list((tmp_path / "smoke" / j).glob("*.meta.json"))) == 3 for j in japan)
    assert (tmp_path / "smoke/trash_taste/e1.meta.json").exists()  # the pinned episode


def test_podcast_download_names_its_client(tmp_path, monkeypatch):
    """Acast refuses the default python-requests User-Agent with a 403."""
    import contextlib
    import types
    import ingest
    import requests
    sent = {}

    def fake_get(url, **kw):
        sent.update(kw.get("headers") or {})
        return contextlib.nullcontext(types.SimpleNamespace(
            raise_for_status=lambda: None, iter_content=lambda size: [b"mp3"]))

    monkeypatch.setattr(requests, "get", fake_get)
    out = ingest.fetch_rss({"id": "e1", "audio": "https://x/e1.mp3"}, tmp_path)
    assert sent.get("User-Agent") and "python-requests" not in sent["User-Agent"]
    assert Path(out["audio_path"]).read_bytes() == b"mp3"
