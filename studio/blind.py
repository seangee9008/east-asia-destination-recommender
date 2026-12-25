"""Blind check of the AI's labels: a person judges a random sample without seeing the AI's answer, then sees how often they agree.

Answers go to data/blind_check.csv. The review file only changes if the person then chooses to use their answers.
Nothing about the AI's side leaves the server until the whole sample is done, so it can't sway the later answers.
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import pandas as pd

import schema
import store

TARGET = 50
COLS = ["clip_id", "person", "ai", "ai_confidence", "ai_reason", "episode", "quote_text", "about", "answered"]
SHOWN = ["clip_id", "quote_text", "title", "channel_or_pub", "publish_date", "clip_link", "destination", "season"]  # no tags or notes: some hint at the answer
ANSWERS = {"1": "worked", "0": "didn't work", "?": "can't tell"}


def path():
    return schema.DATA / "blind_check.csv"


def answers() -> pd.DataFrame:
    return store.read(path()).reindex(columns=COLS).fillna("")


def pool(done: pd.DataFrame) -> pd.DataFrame:
    """AI-labeled clips not checked yet, in a fixed random order, so stopping and coming back changes nothing."""
    df = store.read()
    if "label_by" not in df:
        return df.iloc[:0]
    df = df[store.is_labeled(df) & (df.label_by == "ai_estimate") & ~df.clip_id.isin(done.clip_id)]
    return df.assign(_o=[hashlib.sha1(f"blind {c}".encode()).hexdigest() for c in df.clip_id]).sort_values("_o")


def view() -> dict:
    done = answers()
    left = pool(done)
    target = min(TARGET, len(done) + len(left))
    finished = target > 0 and len(done) >= target
    return {"done": len(done), "target": target, "clip": None if finished or left.empty else left.iloc[0].reindex(SHOWN).fillna("").to_dict(),
            "undo": bool(len(done)) and not finished, "results": results(done) if finished else None, "unused": len(usable(done)) if finished else 0}


def save(body: dict) -> dict:
    clip_id, person = str(body.get("clip_id")), str(body.get("answer"))
    if person not in ANSWERS:
        raise ValueError("Pick worked, didn't work or can't tell.")
    if view()["results"]:
        raise ValueError("The check is finished.")

    def edit(df):
        df = df.reindex(columns=COLS).fillna("")
        left = pool(df)
        hit = left[left.clip_id == clip_id]
        if hit.empty:
            raise ValueError("That clip isn't waiting to be checked.")
        c = hit.iloc[0]
        row = {"clip_id": clip_id, "person": person, "ai": c.viable, "ai_confidence": c.get("label_confidence", ""), "ai_reason": c.get("label_reason", ""),
               "episode": c.episode_or_article_id, "quote_text": c.quote_text, "about": f"{c.destination}, {c.season}", "answered": time.strftime("%Y-%m-%d %H:%M:%S")}
        return pd.concat([df, pd.DataFrame([row])], ignore_index=True), None
    store.change(edit, path())
    return view()


def undo() -> dict:
    if not view()["undo"]:
        raise ValueError("Nothing to undo.")
    store.change(lambda df: (df.iloc[:-1], None), path())
    return view()


# ---- how well they agree -------------------------------------------------------------------------------
def kappa(a, b) -> float | None:
    """Agreement beyond luck: 0 is what guessing with the same habits gives, 1 is perfect. None when everyone gave one answer."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    luck = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return None if luck >= 1 else float(((a == b).mean() - luck) / (1 - luck))


def wilson(k: int, n: int, z=1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def results(done: pd.DataFrame) -> dict:
    sure = done[(done.person != "?") & done.ai.isin(["0", "1"])]
    out = {"checked": len(done), "cant_tell": int((done.person == "?").sum()), "compared": len(sure), "agreed": 0, "differ": []}
    if sure.empty:
        return out
    you, ai, n = sure.person.astype(int).to_numpy(), sure.ai.astype(int).to_numpy(), len(sure)
    same = you == ai
    groups = [np.flatnonzero(sure.episode.to_numpy() == e) for e in sure.episode.unique()]  # clips from one episode go together
    rng, boot = np.random.default_rng(0), []
    for _ in range(2000):
        i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        boot.append(kappa(you[i], ai[i]))
    boot = [b for b in boot if b is not None]
    out.update(agreed=int(same.sum()), range=wilson(int(same.sum()), n), kappa=kappa(you, ai),
               kappa_range=np.percentile(boot, [2.5, 97.5]).tolist() if len(boot) > 1000 else None,
               table=[[int(((you == y) & (ai == a)).sum()) for a in (1, 0)] for y in (1, 0)],
               you_worked=float(you.mean()), ai_worked=float(ai.mean()), always_worked=int(you.sum()),
               confidence=[{"level": c, "agreed": int(same[k].sum()), "of": int(k.sum())} for c in ("high", "medium", "low")
                           if (k := (sure.ai_confidence == c).to_numpy()).any()],
               differ=[{"quote": r.quote_text, "about": r.about, "you": ANSWERS[r.person], "ai": ANSWERS[r.ai], "reason": r.ai_reason} for r in sure[~same].itertuples()])
    return out


def usable(done: pd.DataFrame) -> pd.DataFrame:
    """Checked clips whose label in the review file is still the AI's."""
    df = store.read()
    return done[done.clip_id.isin(df[df.label_by == "ai_estimate"].clip_id)] if "label_by" in df else done.iloc[:0]


def use_mine() -> dict:
    """Put the person's answers in the review file. The AI's stay in blind_check.csv. "Can't tell" clips are dropped, as LABELING.md says."""
    if not view()["results"]:
        raise ValueError("Finish the check first.")
    mine = dict(zip(*[usable(answers())[c] for c in ("clip_id", "person")]))

    def edit(df):
        for i in df.index[df.clip_id.isin(mine) & (df.label_by == "ai_estimate")]:
            tell = mine[df.clip_id[i]] != "?"
            df.loc[i, ["viable", "label_by", "keep"]] = [mine[df.clip_id[i]], "person", "y"] if tell else ["", "", ""]
            for c in {"label_confidence", "label_reason"} & set(df.columns):
                df.loc[i, c] = ""  # they described the AI's answer
        return df, None
    store.change(edit)
    return view()
