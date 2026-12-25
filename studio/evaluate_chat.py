"""How often does the chatbot read a question correctly? Score the held-out half only once the rules are settled.

  .venv/bin/python studio/evaluate_chat.py dev|test|hard|reach_dev|reach_test
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import chat  # noqa: E402

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text())
SLOTS = ["places", "season", "budget", "country"]


def right(want, got) -> bool:
    if want["tool"] != got.get("tool"):
        return False
    if want["tool"] in ("none", "evidence"):
        return True  # what matters is that it searched, or declined
    empty = lambda v: v or None  # noqa: E731
    return sorted(want.get("places") or []) == sorted(got.get("places") or []) and all(empty(want.get(s)) == empty(got.get(s)) for s in SLOTS[1:])


def grade(split, read):
    rows = [(w, read(w["q"])) for w in QUESTIONS[split]]
    wrong = [(w, g) for w, g in rows if not right(w, g)]
    return len(rows) - len(wrong), len(rows), wrong


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    ok, n, wrong = grade(split, chat.understand)
    print(f"{split}: {ok}/{n}")
    for w, g in wrong:
        print("  ", w["q"], "\n      want", {k: v for k, v in w.items() if k != "q"}, "\n      got ", {k: v for k, v in g.items() if v})
