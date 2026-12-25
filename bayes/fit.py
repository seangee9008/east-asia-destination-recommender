"""Fit, check and export the Bayesian model for the site.

  python bayes/fit.py all                     # made-up demo clips -> web/demo/model.json
  python bayes/fit.py all --source japan      # your labeled clips -> web/local/ (private, git-ignored)

The parts can run separately, and at the same time: `fit`, `compare`, `simulate`, then `export`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "bayes")]
warnings.filterwarnings("ignore", category=FutureWarning)
from model import FACTORS, WHO, Design, build, flatten, metropolis, nuts, sigmoid, stack  # noqa: E402
from schema import BUDGETS, SEASONS, connect, enough_data, table_for  # noqa: E402

WEB, SITE_DRAWS = ROOT / "web", 400
NO_PLACE_SEASON = tuple(f for f in FACTORS if f != "place_season")
clean = lambda a, d=3: np.round(np.asarray(a, float), d).tolist()  # noqa: E731


def load(source):
    if source == "demo":
        return json.loads((WEB / "demo" / "clips.json").read_text())
    from features import PLACES
    try:
        con = connect(read_only=True)
        df = con.execute(f"SELECT * FROM {table_for(source)}").df()
        con.close()
    except Exception as err:
        sys.exit(f"No labeled clips for '{source}' yet: {str(err)[:120]}")
    if not enough_data(len(df), df.episode_or_article_id.nunique()):
        sys.exit(f"Not enough data: {len(df)} clips from {df.episode_or_article_id.nunique()} episodes.")
    if df.channel_or_pub.nunique() < 3:
        sys.exit("Not enough data: comparing models on unseen channels needs at least 3 channels.")
    cols = ["clip_id", "destination", "country", "region_tier", "season", "budget", "viable", "friction_tags", "sponsored",
            "channel_or_pub", "episode_or_article_id", "title", "publish_date", "clip_link", "quote_text", "label_by"]
    df = df[cols].assign(friction_tags=df.friction_tags.map(list), publish_date=df.publish_date.astype(str).str[:10])
    places = [{"destination": d, "country": p[0], "region_tier": p[1], "lat": p[2], "lon": p[3]}
              for d, p in PLACES.items() if p[0] in set(df.country)]
    data = {"sample": False, "places": places, "clips": json.loads(df.to_json(orient="records"))}
    out = WEB / "local"
    out.mkdir(parents=True, exist_ok=True)
    (out / "clips.json").write_text(json.dumps(data))
    return data


def setup(source):
    data = load(source)
    clips = pd.DataFrame(data["clips"])
    grid = pd.DataFrame([{**{k: p[k] for k in ("destination", "country", "region_tier")}, "season": s, "budget": b, "sponsored": 0}
                         for p in data["places"] for s in SEASONS for b in BUDGETS])
    mix = clips.budget.value_counts(normalize=True).reindex(BUDGETS).fillna(0).to_numpy()
    return clips, grid, mix


def part(source, name):
    path = WEB / ("demo" if source == "demo" else "local") / ".parts"
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{name}.json"


def cell_chances(design, post, grid):
    """Draws x (place-season) x budget, for an unsponsored clip from a typical channel and episode."""
    return sigmoid(design.eta(post, grid)).reshape(-1, len(grid) // len(BUDGETS), len(BUDGETS))


# ---- fit -----------------------------------------------------------------------------------------
def run_fit(source):
    import arviz as az
    clips, grid, mix = setup(source)
    design, rng = Design(clips, grid), np.random.default_rng(0)
    t = time.time()
    idata = nuts(build(design))
    nuts_sec = time.time() - t
    t = time.time()
    walk = metropolis(design, draws=1000, tune=2000, thin=8)
    walk_sec = time.time() - t
    post = flatten(idata)
    raw_walk = metropolis(design, draws=250, tune=1000)  # every single step, to show how it moves

    names = ["intercept", "sponsor"] + ["sigma_" + f for f in design.levels]
    ours = az.from_dict({k: v for k, v in walk.items()})
    checks = {}
    for key, d, sec, steps in (("nuts", idata, nuts_sec, 1000), ("metropolis", ours, walk_sec, 8000)):
        ess, rhat = az.ess(d), az.rhat(d)
        checks[key] = {"seconds": round(sec, 1), "steps": steps, "chains": 4,
                       "worst_rhat": round(float(max(rhat[v].max() for v in rhat)), 3),
                       "lowest_ess": round(float(min(ess[v].min() for v in ess))),
                       "params": [{"name": n, "rhat": round(float(rhat[n]), 3), "ess": round(float(ess[n]))} for n in names]}
    checks["nuts"]["divergences"] = int(idata.sample_stats.diverging.sum())

    chance = cell_chances(design, post, grid)
    versions = {"All": chance @ mix, **{b: chance[..., i] for i, b in enumerate(BUDGETS)}}
    cells = grid.iloc[::len(BUDGETS)][["destination", "season"]].reset_index(drop=True)
    pick = rng.choice(len(chance), SITE_DRAWS, replace=False)  # same draws everywhere, so places stay correlated
    scores = {b: {"mean": clean(v.mean(0)), "lo": clean(np.quantile(v, .05, 0)), "hi": clean(np.quantile(v, .95, 0)),
                  "draws": np.round(v[pick].T * 100).astype(int).tolist()} for b, v in versions.items()}
    other = (cell_chances(design, stack(walk), grid) @ mix).mean(0)

    # Would data simulated from the fitted model look like the real clips?
    eta = post["intercept"][:, None] + post["sponsor"][:, None] * design.sponsored
    for f, c in design.codes.items():
        eta = eta + post["sigma_" + f][:, None] * post["z_" + f][:, c]
    use = rng.choice(len(eta), 1000, replace=False)
    fake = (rng.random((1000, len(clips))) < sigmoid(eta[use])).astype(float)
    fake[rng.random(fake.shape) < (clips.viable == .5).mean()] = .5
    spread = lambda keys, least: group_spread(clips, keys, least)  # noqa: E731
    stats = {"Share that worked": lambda y: y.mean(-1), "Spread between channels": spread(["channel_or_pub"], 5),
             "Spread between place-seasons": spread(["destination", "season"], 5)}
    ppc = []
    for name, fn in stats.items():
        sim, seen = fn(fake), float(fn(clips.viable.to_numpy()[None])[0])
        if np.isfinite(sim).all() and np.ptp(sim) > 0:
            h, edges = np.histogram(sim, 24)
            ppc.append({"name": name, "counts": h.tolist(), "edges": clean(edges, 4), "observed": round(seen, 4),
                        "above": round(float((sim >= seen).mean()), 3)})

    prior = {"intercept": rng.normal(0, 1, 4000), "sponsor": np.zeros(4000)}
    for f, levels in design.levels.items():
        prior["sigma_" + f], prior["z_" + f] = np.abs(rng.normal(0, .7, 4000)), rng.normal(size=(4000, len(levels)))
    before, after = (np.histogram(v, 20, (0, 1), density=True)[0] for v in
                     ((cell_chances(design, prior, grid) @ mix).ravel(), versions["All"].ravel()))

    q = lambda v: clean(np.quantile(v, [.05, .25, .5, .75, .95]))  # noqa: E731
    paid = sigmoid(design.eta(post, grid.assign(sponsored=1))).mean(1) - sigmoid(design.eta(post, grid)).mean(1)
    trace = lambda d: {n: clean(np.asarray(d[n])[:, :250]) for n in ("sigma_place_season", "intercept") if n in d}  # noqa: E731
    result = {
        "clips": len(clips), "episodes": clips.episode_or_article_id.nunique(), "channels": clips.channel_or_pub.nunique(),
        "average": round(float(clips.viable.mean()), 3), "cells": cells.to_dict("records"), "scores": scores,
        "metropolis_mean": clean(other), "checks": checks, "ppc": ppc,
        "prior": {"before": clean(before), "after": clean(after)},
        "sigma": [{"name": f, "q": q(post["sigma_" + f])} for f in design.levels],
        "sponsor": {"q": q(paid), "above_zero": round(float((paid > 0).mean()), 3), "clips": int(clips.sponsored.sum())},
        "trace": {"nuts": trace({n: idata.posterior[n].values for n in names}), "metropolis": trace(raw_walk)}}
    if source == "demo":
        truth = json.loads((WEB / "demo" / "truth.json").read_text())
        t = np.array([truth[f"{r.destination}|{r.season}"] for r in cells.itertuples()])
        result["truth"] = clean(t)
        result["truth_inside"] = {str(k): round(float(((np.quantile(versions["All"], .5 - k / 200, 0) <= t)
                                                       & (t <= np.quantile(versions["All"], .5 + k / 200, 0))).mean()), 3) for k in (50, 90)}
    part(source, "fit").write_text(json.dumps(result))
    c = checks
    print(f"NUTS {nuts_sec:.0f}s, worst R-hat {c['nuts']['worst_rhat']}, lowest ESS {c['nuts']['lowest_ess']}, "
          f"{c['nuts']['divergences']} divergences\nMetropolis {walk_sec:.0f}s, worst R-hat {c['metropolis']['worst_rhat']}, "
          f"lowest ESS {c['metropolis']['lowest_ess']}\nLargest gap between the two in any score: "
          f"{np.abs(other - versions['All'].mean(0)).max():.3f}\nTruth inside ranges: {result.get('truth_inside')}")
    if c["nuts"]["worst_rhat"] > 1.02 or c["nuts"]["divergences"]:
        print("WARNING: the main sampler has not settled. Don't trust these ranges yet.")


def group_spread(clips, keys, least):
    group, _ = pd.factorize(clips[keys].agg("|".join, axis=1))
    hot = np.eye(group.max() + 1)[group]
    hot = hot[:, hot.sum(0) >= least]
    return lambda y: (y @ hot / hot.sum(0)).std(-1)


# ---- compare -------------------------------------------------------------------------------------
def doubled(x, y):
    """scikit-learn wants 0/1 labels: each clip becomes a success and a failure, weighted by its label."""
    return np.vstack([x, x]), np.r_[np.ones(len(y)), np.zeros(len(y))], np.r_[y, 1 - y]


def simple_models(tr, te):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    y, base = tr.viable.to_numpy(float), tr.viable.mean()
    cols = ["destination", "season"]
    raw = te[cols].merge(tr.groupby(cols).viable.mean().reset_index(), "left", cols).viable.fillna(base).to_numpy()

    def features(df):
        d = df.assign(place_season=df.destination + "|" + df.season, country_season=df.country + "|" + df.season)
        return pd.get_dummies(d[["season", "country", "region_tier", "destination", "budget", "place_season", "country_season"]]
                              ).assign(sponsored=df.sponsored).astype(float)
    a = features(tr)
    b = features(te).reindex(columns=a.columns, fill_value=0).to_numpy()
    a, groups = a.to_numpy(), tr.channel_or_pub

    def fit(model, i=slice(None)):
        x2, y2, w = doubled(a[i], y[i])
        return model.fit(x2[w > 0], y2[w > 0], sample_weight=w[w > 0])
    strengths, loss = [.01, .03, .1, .3, 1, 3], []
    for c in strengths:  # tuned inside the training channels only
        folds = GroupKFold(min(4, groups.nunique())).split(a, groups=groups)
        loss.append(np.mean([((y[v] - fit(LogisticRegression(C=c, max_iter=2000), t).predict_proba(a[v])[:, 1]) ** 2).mean() for t, v in folds]))
    models = {"Logistic regression": LogisticRegression(C=strengths[int(np.argmin(loss))], max_iter=2000),
              "Random forest": RandomForestClassifier(300, min_samples_leaf=10, random_state=0),
              "Gradient boosting": GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=.05, subsample=.8, random_state=0)}
    return {"Overall average": np.full(len(te), base), "Plain place-season average": raw,
            **{k: fit(m).predict_proba(b)[:, 1] for k, m in models.items()}}


def run_compare(source):
    from sklearn.model_selection import GroupKFold
    clips, grid, _ = setup(source)
    y, rng = clips.viable.to_numpy(float), np.random.default_rng(0)
    folds = list(GroupKFold(min(5, clips.channel_or_pub.nunique())).split(clips, groups=clips.channel_or_pub))
    preds = {}
    for tr, te in folds:
        for k, p in simple_models(clips.iloc[tr], clips.iloc[te]).items():
            preds.setdefault(k, np.empty(len(clips)))[te] = p
    for name, factors in (("Bayesian, no place-season link", NO_PLACE_SEASON), ("Bayesian, full", tuple(FACTORS))):
        design = Design(clips, grid, factors)
        model, out = build(design), np.empty(len(clips))
        for k, (tr, te) in enumerate(folds):
            post = flatten(nuts(model, use=np.isin(np.arange(len(clips)), tr), draws=500, tune=500, chains=2, seed=k))
            out[te] = sigmoid(design.eta(post, clips.iloc[te], rng)).mean(0)
        preds[name] = out
    part(source, "compare").write_text(json.dumps(summarise(y, preds, clips.episode_or_article_id, rng)))


def summarise(y, preds, episodes, rng):
    """Brier score and its gain over the overall average. Ranges resample whole episodes."""
    group, _ = pd.factorize(episodes)
    pick = rng.multinomial(group.max() + 1, np.full(group.max() + 1, 1 / (group.max() + 1)), 4000)[:, group]
    base, rows = (y - preds["Overall average"]) ** 2, []
    for name, p in preds.items():
        err = (y - p) ** 2
        gain = (pick * (base - err)).sum(1) / pick.sum(1)
        cut = np.clip(p, .01, .99)
        bins = pd.DataFrame({"p": p, "y": y, "b": np.minimum((p * 5).astype(int), 4)}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        rows.append({"name": name, "brier": round(err.mean(), 4), "log_loss": round(-(y * np.log(cut) + (1 - y) * np.log(1 - cut)).mean(), 4),
                     "gain": round((base - err).mean(), 4), "gain_lo": round(np.quantile(gain, .025), 4), "gain_hi": round(np.quantile(gain, .975), 4),
                     "bins": bins.round(3).to_dict("records")})
        print(f"{name:32} Brier {err.mean():.4f}  gain {rows[-1]['gain']:+.4f} [{rows[-1]['gain_lo']:+.4f}, {rows[-1]['gain_hi']:+.4f}]")
    return rows


# ---- simulate ------------------------------------------------------------------------------------
def run_simulate(source, sets=100):
    """Invent datasets from the prior, fit each one, and count how often the ranges contain the invented truth."""
    clips, grid, mix = setup(source)
    design, rng = Design(clips, grid), np.random.default_rng(5)
    true = {"intercept": rng.normal(0, 1, sets), "sponsor": rng.normal(0, 1, sets)}
    for f, levels in design.levels.items():
        true["sigma_" + f], true["z_" + f] = np.abs(rng.normal(0, .7, sets)), rng.normal(size=(sets, len(levels)))
    eta = true["intercept"][:, None] + true["sponsor"][:, None] * design.sponsored
    for f, c in design.codes.items():
        eta = eta + true["sigma_" + f][:, None] * true["z_" + f][:, c]
    y = (rng.random(eta.shape) < sigmoid(eta)).astype(float)
    fits = metropolis(design, y=y, chains=sets, draws=300, tune=1200, thin=6, seed=6)
    truth = cell_chances(design, true, grid) @ mix
    levels = [20, 40, 50, 60, 80, 90, 95]
    hit = np.empty((len(levels), sets))
    for i in range(sets):
        p = cell_chances(design, {k: v[i] for k, v in fits.items()}, grid) @ mix
        for j, k in enumerate(levels):
            lo, hi = np.quantile(p, [.5 - k / 200, .5 + k / 200], axis=0)
            hit[j, i] = ((lo <= truth[i]) & (truth[i] <= hi)).mean()
    se = hit.std(1) / np.sqrt(sets)
    part(source, "simulate").write_text(json.dumps({"sets": sets, "levels": levels, "actual": clean(hit.mean(1)), "se": clean(se, 4)}))
    print("Promised vs actual coverage:", dict(zip(levels, clean(hit.mean(1)))))


def run_export(source):
    fit, compare, simulate = (json.loads(part(source, n).read_text()) for n in ("fit", "compare", "simulate"))
    out = part(source, "x").parent.parent / "model.json"
    out.write_text(json.dumps({**fit, "compare": compare, "simulate": simulate}, separators=(",", ":")))
    print(f"Wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")


PARTS = {"fit": run_fit, "compare": run_compare, "simulate": run_simulate, "export": run_export}
if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("part", choices=["all", *PARTS])
    a.add_argument("--source", default="demo", choices=["demo", "smoke", "japan", "full"])
    a = a.parse_args()
    if a.part != "all":
        PARTS[a.part](a.source)
    else:  # the three slow parts don't need each other, so they run side by side
        load(a.source)
        jobs = [subprocess.Popen([sys.executable, __file__, n, "--source", a.source]) for n in ("fit", "compare", "simulate")]
        if any([j.wait() for j in jobs]):
            sys.exit("A part failed, so nothing was exported.")
        run_export(a.source)
