"""Write web/demo/clips.json and truth.json: MADE-UP clips drawn from a known model. Never report these scores.

  .venv/bin/python web/make_sample.py

Because the true chances are known, bayes/fit.py can check whether its ranges really contain them.
truth.json is used only for that check; the model never sees it.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from features import PLACES  # noqa: E402
from schema import BUDGETS, FRICTION, SEASONS  # noqa: E402

CONFLICT = 0.08  # share of clips labeled 0.5
SPONSOR_LIFT = 0.9  # sponsored clips sound better than the trip was (log-odds)


def generate(seed=11, episodes=84):
    """(places, clips, true chance per place and season)"""
    rng = np.random.default_rng(seed)
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    names, info = list(PLACES), PLACES
    countries = sorted({p[0] for p in info.values()})
    tiers = sorted({p[1] for p in info.values()})
    season = rng.normal(0, .3, 4)
    country_season = {(c, s): rng.normal(0, .5) for c in countries for s in range(4)}
    tier = {t: rng.normal(0, .3) for t in tiers}
    place = {d: rng.normal(0, .5) for d in names}
    place_season = {(d, s): rng.normal(0, .6) for d in names for s in range(4)}
    budget = np.array([.15, .1, -.25])
    cell = lambda d, s: (.35 + season[s] + country_season[info[d][0], s] + tier[info[d][1]]  # noqa: E731
                         + place[d] + place_season[d, s])
    seen = lambda x: CONFLICT / 2 + (1 - CONFLICT) * sig(x)  # noqa: E731  (average label, counting 0.5s)

    channels = [(f"Sample channel {i + 1}", countries[i % 3], rng.normal(0, .6)) for i in range(14)]
    popular = {d: (3.0 if info[d][1] == "major_hub" else 1.0) * rng.gamma(2, .5) for d in names}
    clips = []
    for e in range(episodes):
        name, country, lean = channels[e % len(channels)]
        mood, here = rng.normal(0, .4), [d for d in names if info[d][0] == country]
        w = np.array([popular[d] for d in here])
        visited = rng.choice(here, size=rng.integers(1, 4), replace=False, p=w / w.sum())
        s, b = int(rng.integers(4)), int(rng.choice(3, p=[.3, .5, .2]))
        for _ in range(rng.integers(4, 10)):
            d, sponsored = str(rng.choice(visited)), int(rng.random() < .15)
            p = sig(cell(d, s) + budget[b] + lean + mood + SPONSOR_LIFT * sponsored)
            y = 0.5 if rng.random() < CONFLICT else float(rng.random() < p)
            tags = rng.choice(FRICTION, size=rng.integers(0, 2) if y == 1 else rng.integers(1, 3), replace=False)
            outcome = {1: "the trip worked", .5: "sources disagree", 0: "the trip did not work"}[y]
            clips.append({
                "clip_id": f"sample{len(clips)}", "destination": d, "country": country, "region_tier": info[d][1],
                "season": SEASONS[s], "budget": BUDGETS[b], "viable": y, "friction_tags": tags.tolist(),
                "sponsored": sponsored, "channel_or_pub": name, "episode_or_article_id": f"sample-episode-{e}",
                "title": f"Sample episode {e}", "clip_link": None,
                "quote_text": f"Placeholder quote: {d} in {SEASONS[s]}, {outcome}."})
    mix = [np.mean([c["budget"] == b for c in clips]) for b in BUDGETS]
    truth = {f"{d}|{SEASONS[s]}": float(sum(m * seen(cell(d, s) + b) for m, b in zip(mix, budget)))
             for d in names for s in range(4)}
    places = [{"destination": d, "country": p[0], "region_tier": p[1], "lat": p[2], "lon": p[3]} for d, p in info.items()]
    return places, clips, truth


def main():
    places, clips, truth = generate()
    out = HERE / "demo"
    out.mkdir(exist_ok=True)
    (out / "clips.json").write_text(json.dumps({"sample": True, "places": places, "clips": clips}, indent=0))
    (out / "truth.json").write_text(json.dumps(truth, indent=0))
    print(f"{len(places)} places, {len(clips)} made-up clips, {len({c['episode_or_article_id'] for c in clips})} episodes")


if __name__ == "__main__":
    main()
