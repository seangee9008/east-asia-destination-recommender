"""Offline checks for search. A tiny stand-in replaces the language model, so nothing is downloaded."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import schema  # noqa: E402
import search  # noqa: E402

CLIPS = [{"clip_id": "a", "quote_text": "It was shoulder to shoulder the whole way", "friction_tags": [], "destination": "Kyoto"},
         {"clip_id": "b", "quote_text": "The ramen was cheap", "friction_tags": "cost_spike", "destination": "Tokyo"},
         {"clip_id": "c", "quote_text": "Sold out tickets everywhere", "friction_tags": ["booking_wall"], "destination": "Tokyo"}]
TOPICS = [("shoulder", "busy"), ("ramen", "food"), ("sold out", "tickets")]


@pytest.fixture
def pretend(tmp_path, monkeypatch):
    calls = []

    def embed(texts):
        calls.append(list(texts))
        v = np.array([[float(any(w in t.lower() for w in words)) for words in TOPICS] + [.01] for t in texts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    monkeypatch.setattr(schema, "DATA", tmp_path)
    monkeypatch.setattr(search, "model", lambda: ("tok", "net"))
    monkeypatch.setattr(search, "embed", embed)
    return calls


def test_finds_by_meaning_without_shared_words(pretend):
    s = search.Search(CLIPS)
    assert s.by_words("was it busy").max() == 0
    assert [c["clip_id"] for c in s.find("was it busy")[0]] == ["a"]
    assert s.find("was it busy", lambda c: c["destination"] == "Tokyo") == ([], 0)
    assert s.find("football stadium") == ([], 0)


def test_each_clip_is_read_once_and_a_damaged_file_is_rebuilt(pretend, tmp_path):
    first = search.Search(CLIPS).vectors
    n = len(pretend)
    assert np.allclose(search.Search(CLIPS).vectors, first) and len(pretend) == n
    search.Search([*CLIPS, {**CLIPS[0], "clip_id": "d", "quote_text": "New food clip"}])
    assert pretend[-1] == ["New food clip"]
    (tmp_path / "search_vectors.npz").write_bytes(b"broken")
    assert np.allclose(search.Search(CLIPS).vectors, first)


def test_works_without_the_model(monkeypatch):
    monkeypatch.setattr(search, "model", lambda: None)
    s = search.Search(CLIPS)
    assert s.vectors is None and s.find("any sold out tickets")[0][0]["clip_id"] == "c" and s.find("was it busy")[1] == 0
    assert search.Search([]).find("anything") == ([], 0)


def test_long_clips_are_searched_in_parts():
    text = " ".join(f"w{i}" for i in range(100))
    p = search.pieces(text)
    assert p[0] == text and len(p) > 3 and p[-1].endswith("w99") and search.pieces("short clip") == ["short clip"]


def test_benchmark_is_sound():
    d = json.loads((Path(__file__).parent / "search_questions.json").read_text())
    assert not {q["q"] for q in d["dev"]} & {q["q"] for q in d["test"]} and any(not q["answers"] for q in d["test"])


def test_search_results_keep_their_order():
    import chat
    clip = lambda i, v: {"quote_text": f"q{i}", "viable": v, "channel_or_pub": "c", "title": "t", "destination": "Kyoto", "season": "spring"}  # noqa: E731
    ranked = [clip(0, 0.0), clip(1, 1.0), clip(2, 1.0)]
    assert [q["text"] for q in chat.quotes(ranked, 3, ranked=True)] == ["q0", "q1", "q2"]
