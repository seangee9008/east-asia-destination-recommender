"""Bayesian hierarchical model of trip viability, fitted two ways: PyMC's NUTS and a Metropolis sampler from scratch.

log-odds(trip worked) = intercept + sponsor_lift * sponsored + one effect per factor below
effect[level] = sigma[factor] * z[level],   z ~ Normal(0, 1),   sigma ~ HalfNormal(0.7)

A small sigma pulls a factor's levels together, so places with few clips lean on everything they share with the rest.
The data choose how much. A 0.5 label counts as half a success and half a failure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FACTORS = {
    "season": ["season"], "country_season": ["country", "season"], "tier": ["region_tier"],
    "place": ["destination"], "place_season": ["destination", "season"], "budget": ["budget"],
    "channel": ["channel_or_pub"], "episode": ["episode_or_article_id"],
}
WHO = ("channel", "episode")  # who is talking, as opposed to what the trip was like
SIGMA_PRIOR, SPONSOR_PRIOR, INTERCEPT_PRIOR = 0.7, 1.0, 1.0


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Design:
    """Turns clips into integer codes. `grid` adds levels nobody has talked about yet, so they get honest wide ranges."""

    def __init__(self, clips: pd.DataFrame, grid: pd.DataFrame, factors=tuple(FACTORS)):
        self.levels, self.codes = {}, {}
        for f in factors:
            a = self.key(clips, f)
            both = pd.concat([a, self.key(grid, f)]) if set(FACTORS[f]) <= set(grid) else a
            levels = pd.Index(sorted(both.unique()))
            if len(levels) > 1:  # a factor with one level only duplicates the intercept
                self.levels[f] = levels
                self.codes[f] = levels.get_indexer(a)
        self.y = clips.viable.to_numpy(float)
        self.sponsored = clips.sponsored.to_numpy(float)

    @staticmethod
    def key(df, f):
        cols = FACTORS[f]
        return df[cols[0]].astype(str) if len(cols) == 1 else df[cols].astype(str).agg("|".join, axis=1)

    def eta(self, post: dict, df: pd.DataFrame, rng=None) -> np.ndarray:
        """Log-odds, draws x rows. With `rng`, a new channel and episode are simulated; without, they are typical (0)."""
        out = post["intercept"][:, None] + post["sponsor"][:, None] * df.sponsored.to_numpy(float)
        for f, levels in self.levels.items():
            sigma = post["sigma_" + f][:, None]
            if f in WHO:
                if rng is not None:  # clips from one new channel or episode share one simulated effect
                    group, n = pd.factorize(self.key(df, f))[0], self.key(df, f).nunique()
                    out = out + (sigma * rng.normal(size=(len(sigma), n)))[:, group]
            else:
                out = out + sigma * post["z_" + f][:, levels.get_indexer(self.key(df, f))]
        return out


def build(design: Design):
    """The PyMC version. `use` switches clips off, so cross-validation reuses one model."""
    import pymc as pm
    with pm.Model() as model:
        use = pm.Data("use", np.ones(len(design.y)))
        eta = pm.Normal("intercept", 0, INTERCEPT_PRIOR) + pm.Normal("sponsor", 0, SPONSOR_PRIOR) * design.sponsored
        for f, levels in design.levels.items():
            eta = eta + pm.HalfNormal("sigma_" + f, SIGMA_PRIOR) * pm.Normal("z_" + f, 0, 1, shape=len(levels))[design.codes[f]]
        pm.Potential("fit", (use * (design.y * eta - pm.math.log1pexp(eta))).sum())
    return model


def nuts(model, use=None, draws=1000, tune=1000, chains=4, seed=1):
    import pymc as pm
    with model:
        if use is not None:
            pm.set_data({"use": use.astype(float)})
        return pm.sample(draws, tune=tune, chains=chains, cores=min(chains, 2), target_accept=0.95, random_seed=seed,
                         progressbar=False, compute_convergence_checks=False)


def flatten(idata) -> dict:
    """Chains stacked end to end: {name: draws x levels}."""
    return {k: v.values.reshape(-1, *v.shape[2:]) for k, v in idata.posterior.items()}


def metropolis(design: Design, y=None, chains=4, draws=4000, tune=2000, thin=1, seed=2) -> dict:
    """Metropolis from scratch in numpy. Propose a small random step; accept it with probability min(1, new / old).

    Levels of one factor don't share clips, so each level gets its own accept/reject at the same time.
    `y` may be chains x clips, which fits a different simulated dataset in every chain.
    """
    rng = np.random.default_rng(seed)
    y = np.broadcast_to(design.y if y is None else y, (chains, len(design.y))).astype(float)
    row = np.arange(chains)[:, None]
    loglik = lambda eta: y * eta - np.logaddexp(0, eta)  # noqa: E731
    scalar_prior = {"intercept": INTERCEPT_PRIOR, "sponsor": SPONSOR_PRIOR}
    x = {k: rng.normal(0, 1, (chains, 1)) for k in scalar_prior}
    for f, levels in design.levels.items():
        x["log_" + f] = np.log(rng.uniform(.2, 1.2, (chains, 1)))
        x["z_" + f] = rng.normal(0, 1, (chains, len(levels)))
    step = {k: np.full(v.shape, .5) for k, v in x.items()}
    total = lambda: (x["intercept"] + x["sponsor"] * design.sponsored  # noqa: E731
                     + sum(np.exp(x["log_" + f]) * x["z_" + f][:, c] for f, c in design.codes.items()))
    eta = total()
    ll = loglik(eta)
    keep = {k: [] for k in x}
    for i in range(tune + draws * thin):
        for k in x:
            old = x[k]
            new = old + step[k] * rng.normal(size=old.shape)
            if k.startswith("z_"):
                f = k[2:]
                codes, m = design.codes[f], old.shape[1]
                eta_new = eta + np.exp(x["log_" + f]) * (new - old)[:, codes]
                ll_new = loglik(eta_new)
                gain = np.bincount((row * m + codes).ravel(), (ll_new - ll).ravel(), chains * m).reshape(chains, m)
                gain += (old ** 2 - new ** 2) / 2
            else:
                if k.startswith("log_"):
                    f = k[4:]
                    eta_new = eta + (np.exp(new) - np.exp(old)) * x["z_" + f][:, design.codes[f]]
                    prior = lambda v: v - np.exp(2 * v) / (2 * SIGMA_PRIOR ** 2)  # noqa: E731  half-normal, on the log scale
                else:
                    eta_new = eta + (new - old) * (design.sponsored if k == "sponsor" else 1)
                    prior = lambda v, s=scalar_prior[k]: -v ** 2 / (2 * s ** 2)  # noqa: E731
                ll_new = loglik(eta_new)
                gain = (ll_new - ll).sum(1, keepdims=True) + prior(new) - prior(old)
            ok = np.log(rng.random(old.shape)) < gain
            x[k] = np.where(ok, new, old)
            moved = ok[:, design.codes[k[2:]]] if k.startswith("z_") else ok
            eta, ll = np.where(moved, eta_new, eta), np.where(moved, ll_new, ll)
            if i < tune:  # tune step sizes towards 44% acceptance, then freeze them
                step[k] *= np.exp((ok - .44) * min(.3, 5 / np.sqrt(i + 1)))
        if i % 200 == 0:
            eta = total()  # stop rounding error from building up
            ll = loglik(eta)
        if i >= tune and (i - tune) % thin == 0:
            for k in x:
                keep[k].append(x[k])
    out = {}
    for k, v in keep.items():
        v = np.stack(v, axis=1)  # chains x draws x levels
        if k.startswith("log_"):
            k, v = "sigma_" + k[4:], np.exp(v)
        out[k] = v if k.startswith("z_") else v[..., 0]
    return out


def stack(chains: dict) -> dict:
    return {k: v.reshape(-1, *v.shape[2:]) for k, v in chains.items()}
