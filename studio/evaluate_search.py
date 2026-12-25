"""Which search finds the right clips? Settings are chosen on `dev`; `test` is scored once with them fixed.

  .venv/bin/python studio/evaluate_search.py

Questions and answers are in search_questions.json. Claude wrote both, reading every clip before any search was run.
They were not checked by a person, so treat small differences as noise.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import search  # noqa: E402
import store  # noqa: E402

HERE = Path(__file__).parent


def methods(s):
    return {"words": s.by_words, "meaning, whole clip": lambda q: s.by_meaning(q, False), "meaning, parts": s.by_meaning,
            "both (used)": s.rank}


def measure(score, questions, ids):
    out = []
    for item in questions:
        want = {ids[a] for a in item["answers"] if a in ids}
        if not want:
            continue
        order = np.argsort(-score(item["q"]), kind="stable")
        hit = np.array([i in want for i in order])
        ap = (np.cumsum(hit) / np.arange(1, len(hit) + 1))[hit].mean()
        out.append((hit[:3].any(), hit[:3].sum() / min(3, len(want)), ap))
    return np.array(out, float)


if __name__ == "__main__":
    data = json.loads((HERE / "search_questions.json").read_text())
    clips = store.read().to_dict("records")
    ids = {c["clip_id"]: i for i, c in enumerate(clips)}
    s, rng = search.Search(clips), np.random.default_rng(0)
    results = {}
    for split in sys.argv[1:] or ["dev", "test"]:
        base = None
        for name, f in methods(s).items():
            m = measure(f, data[split], ids)
            base = m if base is None else base
            boot = (m - base)[rng.integers(0, len(m), (4000, len(m)))].mean(1)
            lo, hi = np.percentile(boot[:, 2], [2.5, 97.5])
            results.setdefault(split, {})[name] = {"questions": len(m), "found_in_top_3": round(m[:, 0].mean(), 3), "top_3_right": round(m[:, 1].mean(), 3),
                                                   "average_precision": round(m[:, 2].mean(), 3), "gain": round((m - base)[:, 2].mean(), 3),
                                                   "gain_over_words": [round(lo, 3), round(hi, 3)]}
            print(f"{split:5}{name:21} found in top 3: {m[:, 0].mean():.0%}   top 3 right: {m[:, 1].mean():.0%}   avg precision {m[:, 2].mean():.3f}   vs words {lo:+.3f} to {hi:+.3f}")
        for name, near in (("words", lambda q: s.by_words(q).max() > search.SHARED), ("meaning (used)", lambda q: s.by_meaning(q).max() >= search.CLOSE)):
            none, some = [near(q["q"]) for q in data[split] if not q["answers"]], [near(q["q"]) for q in data[split] if q["answers"]]
            results[split][f"cutoff: {name}"] = {"declined_when_nothing_fits": f"{len(none) - sum(none)}/{len(none)}", "answered_when_something_fits": f"{sum(some)}/{len(some)}"}
            print(f"      cutoff on {name}: declined {len(none) - sum(none)}/{len(none)} with no answer, answered {sum(some)}/{len(some)} with one")
    if set(results) == {"dev", "test"}:
        text = json.dumps({"model": search.MODEL, "clips": len(clips), "results": results}, indent=1)
        (HERE / "search_results.json").write_text(text)
        (HERE.parent / "web" / "demo" / "search.json").write_text(text)  # scores only, no quotes
