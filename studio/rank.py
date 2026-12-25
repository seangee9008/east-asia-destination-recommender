"""Which clip should a person label next? The one that would shrink the map's uncertainty most.

Uses the same effects as bayes/model.py in a linear approximation, where the value of a label can be worked out without
knowing the answer. After each pick the uncertainty is updated, so the next pick covers something new.
"""
from __future__ import annotations

import numpy as np

SPREAD = {"season": .3, "country_season": .3, "tier": .3, "place": .45, "place_season": .55, "budget": .3, "channel": .5, "episode": .4}
KEYS = {"season": ("season",), "country_season": ("country", "season"), "tier": ("region_tier",), "place": ("destination",),
        "place_season": ("destination", "season"), "budget": ("budget",), "channel": ("channel_or_pub",),
        "episode": ("episode_or_article_id",)}
NOISE = 1 / .21  # what one yes/no label is worth, on the log-odds scale
SEASONS = ["spring", "summer", "autumn", "winter"]


class Value:
    def __init__(self, clips: list[dict], places: list[dict], spread=None):
        self.places, self.index, self.sd = places, {}, [1.0]
        self.spread = {**SPREAD, **(spread or {})}
        self.x = [self.effects(c) for c in clips]
        targets = [self.effects({**p, "season": s}) for p in places for s in SEASONS]
        n = len(self.sd)
        dense = lambda rows: np.array([[r.get(i, 0.0) for i in range(n)] for r in rows]).reshape(-1, n)  # noqa: E731
        self.x, self.targets = dense(self.x), dense(targets)
        self.cov = np.diag(np.square(self.sd))

    def effects(self, clip) -> dict:
        """Which effects a clip touches. An unknown season is spread evenly over all four."""
        out = {0: 1.0}
        options = [clip["season"]] if clip.get("season") in SEASONS else SEASONS
        for s in options:
            row = {**clip, "season": s}
            for f, cols in KEYS.items():
                if all(row.get(c) for c in cols):
                    key = (f, *(row[c] for c in cols))
                    if key not in self.index:
                        self.index[key] = len(self.sd)
                        self.sd.append(self.spread[f])
                    i = self.index[key]
                    out[i] = out.get(i, 0) + 1 / len(options)
        return out

    def learn(self, i: int) -> None:
        s = self.cov @ self.x[i]
        self.cov -= np.outer(s, s) / (NOISE + self.x[i] @ s)

    def gains(self) -> np.ndarray:
        s = self.x @ self.cov
        return np.square(s @ self.targets.T).mean(1) / (NOISE + (s * self.x).sum(1))

    def order(self, waiting: list[int], count: int) -> list[int]:
        waiting, picked = list(waiting), []
        while waiting and len(picked) < count:
            best = waiting[int(np.argmax(self.gains()[waiting]))]
            picked.append(best)
            waiting.remove(best)
            self.learn(best)
        return picked


def next_clips(clips: list[dict], labeled: list[int], waiting: list[int], places: list[dict], count=10, spread=None) -> list[int]:
    v = Value(clips, places, spread)
    for i in labeled:
        v.learn(i)
    return v.order(waiting, count)
