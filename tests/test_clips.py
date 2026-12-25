"""Offline checks for transcripts, clip rules, sources, label carry-over, the accuracy sheet and the dashboard."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import accuracy  # noqa: E402
import features as f  # noqa: E402
import ingest  # noqa: E402
import schema  # noqa: E402

GOOD = ("We took the train to Kanazawa in winter and walked to the market from the station, it was quiet and easy, and I would "
        "recommend going early because the museum queue was forty minutes long by the time we left that day.")


def meta(segs, **kw):
    return {"country": "Japan", "source_type": "youtube_video", "channel_or_pub": "ch", "episode_or_article_id": "yt:x", "title": "Japan trip",
            "duration_sec": 2000, "publish_date": "2025-01-01", "source_url": "https://www.youtube.com/watch?v=x", "local_or_repeat": 0,
            "sponsored": 0, "transcript_type": "auto captions", "segments": segs, **kw}


def seg(t, text, **kw):
    return {"start": t, "end": t + 10, "text": text, **kw}


def test_creator_captions_win(monkeypatch):
    import types
    import yt_dlp
    raw = json.dumps({"events": [{"tStartMs": 0, "dDurationMs": 5, "segs": [{"utf8": "hi"}]}]}).encode()
    asked = []

    class Fake:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def urlopen(self, url):
            asked.append(url)
            return types.SimpleNamespace(read=lambda: raw)
    monkeypatch.setattr(yt_dlp, "YoutubeDL", Fake)
    track = lambda u: [{"ext": "json3", "url": u}]  # noqa: E731
    both = {"subtitles": {"en-GB": track("made")}, "automatic_captions": {"en-orig": track("auto")}}
    assert ingest.read_captions(both)[1] == "creator captions" and asked == ["made"]
    assert ingest.read_captions({**both, "subtitles": {}})[1] == "auto captions" and asked[-1] == "auto"
    with pytest.raises(ValueError):
        ingest.read_captions({"subtitles": {"en": track("x")}, "automatic_captions": {}})


def test_low_confidence_is_dropped_and_ends_the_clip():
    bad = seg(10, "garbled words nobody said", logprob=-1.5)
    out = f.windows(meta([seg(0, GOOD, logprob=-0.2), bad, seg(20, GOOD, logprob=-0.2)]))
    assert len(out) == 2 and not any("garbled" in w["text"] for w in out)


def test_quotes_are_exact_and_continuous():
    segs = [seg(i * 10, GOOD) for i in range(6)]
    full = " ".join(s["text"] for s in segs)
    assert all(w["text"] in full for w in f.windows(meta(segs)))
    assert len(f.windows(meta([seg(0, GOOD), seg(500, GOOD)]))) == 2  # a long silence splits


def test_place_matching():
    places = {d: p[4] for d, p in f.PLACES.items() if p[0] == "Japan"}
    assert f.place_in("this region has its own religion", places) is None
    assert f.place_in("Tokyo was fine but Sendai, oh Sendai", places) == "Tohoku"


def test_stated_and_inferred():
    plain = GOOD.replace("Kanazawa", "town")
    clips = f.slice_episode(meta([seg(0, GOOD), seg(10, plain.replace("market", "castle").replace("museum", "ferry") + " We drove along the coast road.")]))
    assert {c["destination_basis"] for c in clips} == {"stated", "inferred"} or len(clips) == 1
    assert f.slice_episode(meta([seg(0, plain)])) == []  # no place at all
    assert f.slice_episode(meta([seg(0, plain)], title="Kanazawa trip"))[0]["destination_basis"] == "inferred"
    far = f.slice_episode(meta([seg(0, GOOD), seg(400, plain)]))
    assert [c["start_sec"] for c in far] == [0]  # too long ago to carry the place


@pytest.mark.parametrize("text,why", [
    (GOOD + " Use code JAPAN for ten off.", "ad"),
    ("The temple was founded in 1603 in the Edo period and the shogun lived in the castle for centuries near the town", "history"),
    ("We walked to the temple in Laos with a guide and the village was a long trip from the city", "another country"),
    ("Yeah I like sausages, so spicy, my friend always says that, it is so funny, honestly", "banter"),
    ("Police announced the station museum was reported closed according to the government", "news")])
def test_junk_is_dropped(text, why):
    assert why in f.drop_reason(text, False)
    assert f.drop_reason(GOOD, True) is None


def test_every_clip_has_its_source():
    clips = pd.DataFrame(f.slice_episode(meta([seg(75, GOOD)])))
    assert clips.clip_link[0].endswith("&t=75s") and f.missing_sources(clips).empty
    for col in ("quote_text", "channel_or_pub", "title", "publish_date", "clip_link"):
        assert len(f.missing_sources(clips.assign(**{col: ""}))) == 1, col
    assert len(f.missing_sources(clips.assign(clip_link="https://www.youtube.com/watch?v=x"))) == 1
    assert f.clip_link("https://a/e.mp3?u=1", 9).endswith("#t=9") and f.clip_link("https://shows/e", 9) == "https://shows/e"


def test_labels_carry_only_to_the_same_words():
    new = pd.DataFrame(f.slice_episode(meta([seg(75, GOOD)]))).astype(object)
    row = {**new.iloc[0].to_dict(), "clip_id": "old", "viable": "0", "start_sec": "80", "season": "autumn", "keep": "y"}
    old = pd.DataFrame([row, {**row, "clip_id": "far", "start_sec": "900"}, {**row, "clip_id": "blank", "viable": ""}])
    got, lost = f.carry_labels(new, old)
    assert (got.viable[0], got.season[0], got.label_from[0]) == ("0", "autumn", "old") and [x["clip_id"] for x in lost] == ["far"]
    got, lost = f.carry_labels(new, old.head(1).assign(quote_text="completely different sentence about noodles"))
    assert got.viable.isna().all() and len(lost) == 1


def test_accuracy_needs_a_person(tmp_path, monkeypatch):
    monkeypatch.setattr(accuracy, "DATA", tmp_path)
    clips = pd.concat([pd.DataFrame(f.slice_episode(meta([seg(75, GOOD)])))] * 30, ignore_index=True)
    clips.to_csv(tmp_path / "review_japan.csv", index=False)
    accuracy.sheet("japan")
    path = tmp_path / "accuracy_check_japan.csv"
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert len(s) == 20 and (s[accuracy.ASK] == "").all().all() and s.link.str.startswith("http").all()
    with pytest.raises(SystemExit, match="No accuracy figure"):
        accuracy.score("japan")
    with pytest.raises(SystemExit, match="left alone"):
        accuracy.sheet("japan")


def test_not_enough_data_and_marker():
    assert not schema.enough_data(99, 50) and not schema.enough_data(500, 9) and schema.enough_data(100, 10)
    assert schema.cell_text(0.75, 3, True, True) == "75%<br>◆" and schema.cell_text(0.75, 3, False, False) == "n=3"


def test_approved_fetch_takes_only_approved_and_stops_at_bot_check(tmp_path, monkeypatch, capsys):
    import types
    cols = dict(channel="c", date="2025-01-01", minutes="30", season="winter", season_basis="stated", sponsored="0", kind="youtube", source_id="", transcript="")
    rows = [{**cols, "approve": a, "id": i, "title": i, "link": f"https://www.youtube.com/watch?v={i}"} for a, i in (("y", "one"), ("n", "two"), ("y", "three"), ("y", "four"))]
    pd.DataFrame(rows).to_csv(tmp_path / "a.csv", index=False)
    asked = []

    def info(url):
        asked.append(url[-3:])
        if len(asked) == 2:
            raise RuntimeError("Sign in to confirm you're not a bot")
        return {}
    monkeypatch.setattr(ingest, "RAW", tmp_path)
    monkeypatch.setattr(ingest, "youtube_info", info)
    monkeypatch.setattr(ingest, "read_captions", lambda i: ([seg(0, "hi")], "auto captions"))
    ingest.fetch_approved(types.SimpleNamespace(file=str(tmp_path / "a.csv"), pause=0))
    assert asked == ["one", "ree"] and "2 videos are still waiting" in capsys.readouterr().out
    saved = list((tmp_path / "japan").glob("*/*.meta.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text())["transcript_type"] == "auto captions"


def test_transcription_is_gentle_and_never_redone(tmp_path, monkeypatch):
    import faster_whisper
    import transcribe
    used, done, rests = {}, [], []
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda *a, **k: used.update(k))
    monkeypatch.setattr(transcribe, "DATA", tmp_path)
    monkeypatch.setattr(transcribe, "transcribe", lambda meta, path, model: done.append(meta["title"]))
    monkeypatch.setattr(transcribe.time, "sleep", rests.append)
    folder = tmp_path / "raw" / "japan" / "s"
    folder.mkdir(parents=True)
    for t, segs in (("a", []), ("b", []), ("finished", [seg(0, "hi")])):
        (folder / f"{t}.meta.json").write_text(json.dumps(meta(segs, title=t, audio_path="x.mp3")))
    transcribe.run("japan", threads=16, rest_min=5)
    assert sorted(done) == ["a", "b"] and rests == [300]
    assert used["device"] == "cpu" and used["cpu_threads"] == 4


def test_clear_speech_is_not_called_low_confidence():
    from transcribe import low_confidence
    assert not low_confidence({"logprob": -0.26, "no_speech": 0.81, "compression": 1.6})
    assert low_confidence({"logprob": -0.6, "no_speech": 0.81}) and low_confidence({"logprob": -0.9}) and low_confidence({"compression": 2.5})


def test_import_adds_once_and_never_changes_existing_rows(tmp_path, monkeypatch):
    import import_clips
    monkeypatch.setattr(import_clips, "DATA", tmp_path)
    base = f.slice_episode(meta([seg(75, GOOD)]))[0]
    mine = {**base, "clip_id": "mine", "viable": "1"}
    pd.DataFrame([mine])[f.REVIEW_COLS].to_csv(tmp_path / "review_japan.csv", index=False)
    rows = [{**base, "clip_id": i, "viable": "1", "publish_date": d, "gist": "g"} for i, d in (("new", "2023-04-21"), ("old", "2022-04-29"), ("mine", "2024-01-01"))]
    pd.DataFrame(rows).drop(columns=["clip_link", "transcript_type"]).to_csv(tmp_path / "c.csv", index=False)
    assert import_clips.add(tmp_path / "c.csv") == 1 and import_clips.add(tmp_path / "c.csv") == 0
    got = pd.read_csv(tmp_path / "review_japan.csv", dtype=str, keep_default_na=False).set_index("clip_id")
    assert list(got.index) == ["mine", "new"] and list(got.viable) == ["1", ""] and got.gist["new"] == "g"
    assert got.transcript_type["new"] == "uploaded" and f.missing_sources(got.reset_index()).empty


def test_draft_and_site_share_one_lock(tmp_path, monkeypatch):
    """A label saved on the site while clips are being drafted must survive."""
    import threading
    import types
    sys.path.insert(0, str(ROOT / "studio"))
    import store
    monkeypatch.setattr(schema, "DATA", tmp_path)
    monkeypatch.setattr(f, "DATA", tmp_path)
    first = pd.DataFrame(f.slice_episode(meta([seg(75, GOOD)])))[f.REVIEW_COLS].fillna("")
    first.to_csv(tmp_path / "review_japan.csv", index=False)
    more = first.assign(clip_id="second", start_sec="900")
    saving, finish = threading.Event(), threading.Event()

    def slow_label(df):
        saving.set()
        finish.wait(5)
        df.loc[0, "viable"] = "1"
        return df, None
    site = threading.Thread(target=store.change, args=(slow_label,))
    site.start()
    assert saving.wait(5)

    def draft():
        with schema.review_lock():
            f.merge_draft(more, types.SimpleNamespace(stage="japan", carry=None))
    drafting = threading.Thread(target=draft)
    drafting.start()
    drafting.join(0.3)
    assert drafting.is_alive()  # waits for the site to finish
    finish.set()
    site.join(5)
    drafting.join(5)
    got = pd.read_csv(tmp_path / "review_japan.csv", dtype=str, keep_default_na=False)
    assert list(got.clip_id) == [first.clip_id[0], "second"] and list(got.viable) == ["1", ""]


def test_a_label_does_not_move_to_the_next_clip():
    new = pd.DataFrame(f.slice_episode(meta([seg(75, GOOD)]))).astype(object)
    old = pd.DataFrame([{**new.iloc[0].to_dict(), "clip_id": "old", "viable": "1", "start_sec": "29", "keep": "y"}])
    got, lost = f.carry_labels(new, old)  # same words, but 46 seconds away
    assert got.viable.isna().all() and "no clip" in lost[0]["why"]


def test_plain_outcomes_count_and_surveys_do_not():
    text = "We made it to Chureito Pagoda from the station on foot in the snow and got to the top just in time for the light. What a view, honestly."
    assert f.slice_episode(meta([seg(0, text + " We walked back down to the station and took the train.")]))
    assert f.drop_reason("50% found the station hard, 13% said tourist spots were busy, 12% had trouble with trains and you should know", False) == "news"


def test_caption_marks_are_not_speech():
    assert f.spoken(">> So good. [music] Really.") == "So good. Really." and f.spoken("Heat. Heat.") == "" and f.spoken("[Music]") == ""
    assert f.spoken("The heat was awful") == "The heat was awful" and f.spoken("holy [ __ ] it rained") == "holy it rained"


def test_ai_estimates_never_carry_over_as_a_persons_label():
    old = pd.DataFrame([{"keep": "y", "viable": "1", "label_by": "ai_estimate"}])
    new = pd.DataFrame([{"clip_id": "n", "label_from": "", "viable": ""}])
    got, lost = f.carry_labels(new, old)
    assert got.viable[0] == "" and lost == []
