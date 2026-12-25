"""Finding the clips that answer a question: by shared words, by meaning, or both.

Meaning uses all-MiniLM-L6-v2 (90 MB, runs on this computer). It turns text into 384 numbers so that similar meanings
land close together. Vectors are saved in data/, so each clip is read by the model once.
If the model isn't downloaded, `Search` uses words alone. See evaluate_search.py for how the methods compare.
"""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache

import numpy as np

import store  # noqa: F401  (puts src/ on the path)
import schema
from features import FRICTION_RX

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLOSE, SHARED = .37, .12  # below these, no clip counts as an answer. CLOSE was set on the dev questions only
STOP = set("a an the is are was were do does did i you me my we it in on at of for to and or about any anyone some what which who how when where why there "
           "clips clip quotes quote people say says said mention mentions mentioned find show tell with that this these those have has had be been from".split())


@lru_cache(maxsize=1)
def model():
    """None when the model hasn't been downloaded. Never downloads anything itself."""
    try:
        from transformers import AutoModel, AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True), AutoModel.from_pretrained(MODEL, local_files_only=True).eval()
    except Exception:
        return None


def embed(texts: list[str]) -> np.ndarray:
    import torch
    tok, net = model()
    out = []
    for i in range(0, len(texts), 32):
        x = tok(texts[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            h = net(**x).last_hidden_state
        mask = x["attention_mask"].unsqueeze(-1)
        v = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def saved_vectors(texts: list[str]) -> np.ndarray:
    """Embeds only text it hasn't seen before."""
    path = schema.DATA / "search_vectors.npz"
    have = {}
    if path.exists():
        try:
            with np.load(path) as z:
                have = dict(zip(z["keys"].tolist(), z["vectors"]))
        except Exception:
            have = {}  # a damaged file is rebuilt
    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    new = {k: t for k, t in zip(keys, texts) if k not in have}
    if new:
        have.update(zip(new, embed(list(new.values()))))
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"search_vectors.{os.getpid()}.part.npz")
        np.savez(part, keys=np.array(list(have)), vectors=np.stack(list(have.values())))
        os.replace(part, path)
    return np.stack([have[k] for k in keys]) if keys else np.zeros((0, 384), np.float32)


def pieces(text: str, size=35) -> list[str]:
    """The whole clip plus overlapping parts, because one clip often covers several topics."""
    w = text.split()
    return [text] + ([" ".join(w[i:i + size]) for i in range(0, max(1, len(w) - size // 2), size // 2 + 1)] if len(w) > size * 1.5 else [])


def tags_of(c) -> list[str]:
    t = c.get("friction_tags") or []
    return [x for x in t.split("|") if x] if isinstance(t, str) else list(t)


class Search:
    def __init__(self, clips: list[dict], meaning=True):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.clips = clips
        text = [re.sub(r"<[^>]+>", "", c["quote_text"]) for c in clips]
        tagged = [f"{t} {' '.join(tags_of(c)).replace('_', ' ')}" for t, c in zip(text, clips)]
        self.words = TfidfVectorizer(stop_words=list(STOP), ngram_range=(1, 2), sublinear_tf=True)
        self.rows = self.words.fit_transform(tagged) if clips else None
        self.vectors = self.owner = None
        if clips and meaning and model():
            split = [pieces(t) for t in text]
            self.owner = np.repeat(np.arange(len(clips)), [len(s) for s in split])
            self.first = np.concatenate([[0], np.cumsum([len(s) for s in split])[:-1]])
            self.vectors = saved_vectors([p for s in split for p in s])

    def by_words(self, q) -> np.ndarray:
        """Shared words, plus a bonus when the question and the clip carry the same problem tag."""
        asked = {t for t, rx in FRICTION_RX.items() if re.search(rx, q, re.I)}
        return (self.rows @ self.words.transform([q]).T).toarray().ravel() + .5 * np.array([bool(asked & set(tags_of(c))) for c in self.clips])

    def by_meaning(self, q, parts=True) -> np.ndarray:
        s = self.vectors @ embed([q])[0]
        return np.maximum.reduceat(s, self.first) if parts else s[self.first]

    def rank(self, q) -> np.ndarray:
        """Both searches vote by position, so neither one's scale matters."""
        place = lambda x: np.argsort(np.argsort(-x, kind="stable"), kind="stable")  # noqa: E731
        w = self.by_words(q)
        return w if self.vectors is None else 1 / (10 + place(w)) + 1 / (10 + place(self.by_meaning(q)))

    def find(self, q, allowed=None, count=3) -> tuple[list[dict], int]:
        """The best clips, and how many are close enough. `allowed` limits it to a place or season."""
        if not self.clips:
            return [], 0
        near = self.by_words(q) > SHARED if self.vectors is None else self.by_meaning(q) >= CLOSE
        order = [i for i in np.argsort(-self.rank(q), kind="stable") if near[i] and (allowed is None or allowed(self.clips[i]))]
        return [self.clips[i] for i in order[:count]], len(order)
