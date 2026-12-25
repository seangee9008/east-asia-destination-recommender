"""Does smart ordering beat labeling at random, or straight down the file? Tested on made-up clips with known answers.

  .venv/bin/python studio/evaluate_queue.py      # writes web/demo/labeling.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "studio"), str(ROOT / "web")]
import make_sample  # noqa: E402
import rank  # noqa: E402

COUNTS, DATASETS = [20, 40, 60, 100, 150, 200, 300], 60


def estimate(v, sd2, rows, y):
    """Most likely effects given these labels, with the same priors as the ranking (Newton's method)."""
    x, b = v.x[rows], np.zeros(len(sd2))
    for _ in range(12):
        p = 1 / (1 + np.exp(-x @ b))
        b += np.linalg.solve((x.T * (p * (1 - p))) @ x + np.diag(1 / sd2), x.T @ (y[rows] - p) - b / sd2)
    return 1 / (1 + np.exp(-v.targets @ b))


def main():
    errors = {k: np.zeros((DATASETS, len(COUNTS))) for k in ("Smart order", "Random order", "Down the file")}
    for d in range(DATASETS):
        places, clips, truth = make_sample.generate(seed=100 + d)
        true = np.array([truth[f"{p['destination']}|{s}"] for p in places for s in rank.SEASONS])
        y, n, rng = np.array([c["viable"] for c in clips]), len(clips), np.random.default_rng(d)
        v = rank.Value(clips, places)
        sd2 = np.square(v.sd)
        orders = {"Smart order": [rank.next_clips(clips, [], list(range(n)), places, COUNTS[-1])],
                  "Random order": [rng.permutation(n) for _ in range(5)], "Down the file": [np.arange(n)]}
        for name, tries in orders.items():
            for j, k in enumerate(COUNTS):
                errors[name][d, j] = np.mean([np.sqrt(np.mean((estimate(v, sd2, o[:k], y) - true) ** 2)) for o in tries])
    out = {"counts": COUNTS, "datasets": DATASETS, "series": [
        {"name": k, "error": e.mean(0).round(4).tolist(), "se": (e.std(0, ddof=1) / np.sqrt(DATASETS)).round(4).tolist()} for k, e in errors.items()]}
    gap = errors["Random order"] - errors["Smart order"]
    out["gap"], out["gap_se"] = gap.mean(0).round(4).tolist(), (gap.std(0, ddof=1) / np.sqrt(DATASETS)).round(4).tolist()
    (ROOT / "web" / "demo" / "labeling.json").write_text(json.dumps(out))
    print("labels       ", COUNTS)
    for s in out["series"]:
        print(f"{s['name']:14}", s["error"])
    print("smart gain    ", out["gap"], "+/-", out["gap_se"])


if __name__ == "__main__":
    main()
