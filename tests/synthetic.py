"""SYNTHETIC data for exercising the code offline. Every channel is named SYNTHETIC; never report its scores.

  VIABILITY_DATA=/tmp/v python tests/synthetic.py [--stage full]
"""
import argparse
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import PLACES  # noqa: E402
from schema import DATA  # noqa: E402

GOOD = ["In {m} {p} was easy and quiet, the {n} minute train from the station was smooth and worth it.",
        "We walked around {p} in {m}, about {n} degrees, comfortable, and tapped the transit card on the local line."]
BAD = ["In {m} {p} was brutal, packed and humid, a {n} minute queue, and the timed entry was sold out so skip it.",
       "Avoid {p} in {m}: the last bus left at 5:10 pm, cash only, no english signs, exhausting, closed after {n} minutes."]
NOISE = ("lunch hotel luggage friend story menu coffee market river bridge museum laugh camera shoes morning ticket window "
         "garden song shop corner noodles umbrella map lantern harbor street jacket phone temple breakfast hill").split()
MONTHS = "January February April June July August October November December".split()


def make(stage, seed=0):
    rng = random.Random(seed)
    per, eps = (2, 2) if stage == "smoke" else (4, 7)
    out = DATA / "raw" / stage / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    for ci, country in enumerate(["Japan", "South Korea", "China"]):
        places = [p for p, v in PLACES.items() if v[0] == country]
        for c in range(per):
            for e in range(eps):
                article, t, segs = c == per - 1, 0.0, []
                for _ in range(14):
                    kind = rng.random() < 0.55
                    kw = dict(m=rng.choice(MONTHS), p=rng.choice(places), n=rng.randint(5, 95))
                    text = [rng.choice(GOOD if kind else BAD).format(**kw)] + [
                        " ".join(rng.choices(NOISE, k=20)) for _ in range(4)]
                    for s in text:
                        segs.append({"start": t, "end": t + 7, "text": s})
                        t += 7
                key = f"{ci}_{c}_{e}"
                rec = {"country": country, "source_type": "article" if article else "youtube_video",
                       "channel_or_pub": f"SYNTHETIC {country} {c}", "episode_or_article_id": f"syn:{key}",
                       "title": f"synthetic {key}", "duration_sec": None if article else 3000,
                       "publish_date": str(date(2024, 1, 10) + timedelta(days=rng.randint(0, 1000))),
                       "source_url": f"https://example.com/{key}" if article else f"https://www.youtube.com/watch?v=SYNTHETIC{key}",
                       "local_or_repeat": c % 2, "sponsored": int(c == 1)}
                rec.update({"text": "\n".join(s["text"] for s in segs)} if article else {"segments": segs})
                (out / f"{key}.meta.json").write_text(json.dumps(rec))
    pd.DataFrame([{"destination": d, "month": m, "high": 18 + 12 * (1 - abs(m - 7) / 3), "rain": 6 + m % 6}
                  for d in PLACES for m in range(1, 13)]).to_parquet(DATA / "climate.parquet")


def label(stage, seed=0):
    """Fill the review CSV the way a person would, with 10% noise."""
    rng, path = random.Random(seed), DATA / f"review_{stage}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = df.quote_text.str.count("brutal|Avoid") > df.quote_text.str.count("easy and quiet|comfortable")
    df["viable"] = [str(0.5 if rng.random() < 0.1 else float(not b if rng.random() > 0.1 else b)) for b in bad]
    df.loc[df.season == "", "season"] = "summer"
    df.to_csv(path, index=False)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--stage", default="smoke")
    a.add_argument("--label", action="store_true")
    a = a.parse_args()
    (label if a.label else make)(a.stage)
