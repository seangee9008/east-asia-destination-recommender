"""Offline checks for the blind check: python -m pytest -q studio/test_blind.py"""
import json
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import blind  # noqa: E402
import schema  # noqa: E402
import store  # noqa: E402


@pytest.fixture(autouse=True)
def clips(tmp_path, monkeypatch):
    monkeypatch.setattr(schema, "DATA", tmp_path)
    monkeypatch.setattr(store, "_backed_up", False)
    monkeypatch.setattr(blind, "TARGET", 4)
    base = {**dict.fromkeys(store.REVIEW_COLS, ""), "keep": "y", "destination": "Tokyo", "season": "winter", "title": "t", "channel_or_pub": "c"}
    store.append([{**base, "clip_id": f"c{i}", "quote_text": f"quote {i}", "episode_or_article_id": f"e{i // 2}", "viable": "1" if i % 3 else "0", "friction_tags": "SECRETTAG",
                   "note": "SECRETNOTE", "gist": "SECRETGIST", "label_by": "ai_estimate" if i < 6 else "person", "label_confidence": "SECRETLEVEL", "label_reason": "SECRETREASON"} for i in range(8)])


def finish(answer=lambda clip: "1"):
    v = blind.view()
    while v["clip"]:
        v = blind.save({"clip_id": v["clip"]["clip_id"], "answer": answer(v["clip"])})
    return v


def test_nothing_about_the_ai_is_sent_before_the_end():
    v = blind.view()
    for n in range(4):
        assert v["done"] == n and v["results"] is None and "SECRET" not in json.dumps(v) and "viable" not in v["clip"]
        v = blind.save({"clip_id": v["clip"]["clip_id"], "answer": "1"})
    assert v["results"]["checked"] == 4 and v["clip"] is None and not v["undo"]
    with pytest.raises(ValueError):
        blind.save({"clip_id": "c0", "answer": "1"})


def test_only_ai_labels_are_sampled_and_the_review_file_is_untouched():
    before = store.review_path().read_bytes()
    finish()
    assert set(blind.answers().clip_id) <= {f"c{i}" for i in range(6)} and blind.answers().clip_id.is_unique
    assert store.review_path().read_bytes() == before


def test_order_holds_after_a_break_and_undo():
    first = blind.view()["clip"]["clip_id"]
    second = blind.save({"clip_id": first, "answer": "0"})["clip"]["clip_id"]
    assert second != first and blind.view()["clip"]["clip_id"] == second
    assert blind.undo()["clip"]["clip_id"] == first
    with pytest.raises(ValueError):
        blind.undo()


@pytest.mark.parametrize("body", [{"clip_id": "c7", "answer": "1"}, {"clip_id": "nope", "answer": "1"}, {"clip_id": "c0", "answer": "0.5"}])
def test_bad_answers_are_refused(body):
    with pytest.raises(ValueError):
        blind.save(body)
    assert blind.answers().empty


def test_agreement_numbers():
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: the textbook example, kappa 0.40
    a, b = [1] * 25 + [0] * 25, [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert blind.kappa(a, b) == pytest.approx(.4) and blind.kappa([1, 1], [1, 1]) is None
    lo, hi = blind.wilson(35, 50)
    assert (round(lo, 3), round(hi, 3)) == (.562, .809)


def test_using_my_answers():
    with pytest.raises(ValueError):
        blind.use_mine()
    ids = []
    v = finish(lambda c: ids.append(c["clip_id"]) or ("?" if len(ids) == 1 else "0"))
    assert v["unused"] == 4 and v["results"]["cant_tell"] == 1
    assert blind.use_mine()["unused"] == 0
    df = store.read().set_index("clip_id")
    assert (df.loc[ids[0], "keep"], df.loc[ids[0], "viable"]) == ("", "")
    assert set(df.loc[ids[1:], "viable"]) == {"0"} and set(df.loc[ids[1:], "label_by"]) == {"person"} and set(df.loc[ids, "label_reason"]) == {""}
    assert (df.drop(ids).label_by == "ai_estimate").sum() == 2 and set(blind.answers().ai) <= {"0", "1"}
    assert len(list(schema.DATA.glob("review_japan.backup-*.csv"))) == 1 and blind.view()["results"]["checked"] == 4
