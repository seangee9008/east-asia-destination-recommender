"""Quick checks: python -m pytest -q bayes"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
import fit  # noqa: E402
from model import Design, metropolis, sigmoid, stack  # noqa: E402


def clips(n, **cols):
    base = dict(season="spring", country="Japan", region_tier="major_hub", destination="Tokyo", budget="mid",
                channel_or_pub="a", episode_or_article_id="e", viable=1.0, sponsored=0)
    return pd.DataFrame({k: cols.get(k, [v] * n) for k, v in base.items()})


def test_metropolis_matches_exact_answer():
    """With only an intercept left, the posterior can be worked out on a grid."""
    df = clips(40, viable=[1.0] * 27 + [0.5] * 4 + [0.0] * 9)
    post = stack(metropolis(Design(df, df), draws=4000, tune=1000))
    a = np.linspace(-3, 4, 4001)
    logp = 29 * a - 40 * np.logaddexp(0, a) - a ** 2 / 2
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mean = (w * a).sum()
    assert post["intercept"].mean() == pytest.approx(mean, abs=.03)
    assert post["intercept"].std() == pytest.approx(np.sqrt((w * (a - mean) ** 2).sum()), rel=.08)
    assert abs(post["sponsor"].mean()) < .08 and post["sponsor"].std() == pytest.approx(1, rel=.08)  # no data: prior


def test_thin_places_are_pulled_in_and_unseen_ones_are_wider():
    names = ["Tokyo"] * 30 + ["Kyoto"] * 30 + ["Osaka"] * 2
    df = clips(62, destination=names, viable=[1.0] * 24 + [0.0] * 6 + [1.0] * 9 + [0.0] * 21 + [1.0] * 2)
    grid = clips(4, destination=["Tokyo", "Kyoto", "Osaka", "Nara"])
    design = Design(df, grid)
    p = sigmoid(design.eta(stack(metropolis(design, draws=3000, tune=1500)), grid))
    mean, sd = p.mean(0), p.std(0)
    assert mean[1] < mean[2] < 0.95 and mean[0] > mean[1]  # Osaka's 100% from two clips is not believed
    assert sd[3] > sd[2] > sd[0]


def test_new_channel_adds_uncertainty_shared_by_its_clips():
    df = clips(40, channel_or_pub=["a", "b"] * 20, viable=[1.0, 0.0] * 20)
    design = Design(df, df)
    post = stack(metropolis(design, draws=500, tune=500))
    new = clips(2, channel_or_pub=["new", "new"])
    typical, simulated = design.eta(post, new), design.eta(post, new, np.random.default_rng(0))
    assert simulated.std() > typical.std() and np.allclose(simulated[:, 0], simulated[:, 1])


def test_half_labels_count_as_half():
    x, y, w = fit.doubled(np.zeros((3, 1)), np.array([1, .5, 0]))
    assert (w * y).sum() == 1.5 and w.sum() == 3


def test_simple_models_never_see_test_labels():
    df = clips(60, channel_or_pub=list("abcdef") * 10, season=["spring", "summer"] * 30, viable=[1.0, 0.0, 1.0] * 20)
    tr, te = df.iloc[:48], df.iloc[48:]
    a, b = fit.simple_models(tr, te), fit.simple_models(tr, te.assign(viable=1 - te.viable))
    assert all(np.allclose(a[k], b[k]) for k in a)
