"""Compare a naive base rate, interpretable baselines and fine-tuned DeBERTa.

  python src/train.py --stage full                # baselines only, seconds
  python src/train.py --stage full --transformer  # adds DeBERTa-v3-small; use a GPU or Apple silicon

Writes result tables to DuckDB for app.py, and models to models/.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import enough_data
from schema import MODELS, center_sentiment, connect, table_for

CAT = ["country", "destination", "region_tier", "season", "budget", "style", "source_type"]
ANCHORS = ["climate_temp_high_c", "climate_rain_days", "peak_holiday_flag"]
NUM = ["channel_centered_sentiment", "conviction", "caveat_rate", "specificity_score", "local_or_repeat",
       "sponsored"]
SEED = 7


class Calibrator:
    """Platt scaling (temperature plus bias) on a validation fold. Accepts soft targets."""
    a, b = 1.0, 0.0

    def fit(self, p, y):
        x, y = logit(np.clip(p, 1e-4, 1 - 1e-4)), np.asarray(y, float)

        def loss(t):  # the penalty keeps a tiny validation fold from producing extreme slopes
            z = t[0] * x + t[1]
            return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * ((t[0] - 1) ** 2 + t[1] ** 2)
        self.a, self.b = minimize(loss, [1.0, 0.0], bounds=[(0.05, 5), (-3, 3)]).x
        return self

    def __call__(self, p):
        return expit(self.a * logit(np.clip(p, 1e-4, 1 - 1e-4)) + self.b)


def prepare(con, table, clips, train_idx):
    """Re-center sentiment on THIS fold's training clips."""
    df = clips.copy()
    c = center_sentiment(con, table, clips.clip_id.iloc[train_idx].tolist()).set_index("clip_id").centered
    df["channel_centered_sentiment"] = df.clip_id.map(c)
    return df


def refine_weights(train: pd.DataFrame) -> np.ndarray:
    """Ease off clips that other channels contradict. Floor 0.5, so real dissent is kept.
    Training labels only: applied to held-out rows, this would leak the target."""
    w = train.sample_weight.to_numpy(float).copy()
    for i, r in enumerate(train.itertuples()):
        others = train[(train.destination == r.destination) & (train.season == r.season)
                       & (train.channel_or_pub != r.channel_or_pub)]
        if len(others):
            w[i] *= 1 - 0.5 * abs(r.viable - np.average(others.viable, weights=others.sample_weight))
    return w


class Baseline:
    def __init__(self, kind="logreg", anchors=True):
        self.kind, self.num = kind, NUM + (ANCHORS if anchors else [])

    def fit(self, train, val=None):
        numeric = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                                 ("num", numeric, self.num)])
        clf = (LogisticRegression(C=0.3, max_iter=2000) if self.kind == "logreg" else
               HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.06,
                                              min_samples_leaf=10, random_state=SEED))
        # Soft target y becomes two rows: label 1 with weight w*y and label 0 with weight w*(1-y).
        w, y = refine_weights(train), train.viable.to_numpy(float)
        x = pd.concat([train, train], ignore_index=True)
        labels, weights = np.r_[np.ones(len(train)), np.zeros(len(train))], np.r_[w * y, w * (1 - y)]
        mask = weights > 0
        self.constant = labels[mask][0] if len(set(labels[mask])) == 1 else None
        if self.constant is None:
            self.pipe = make_pipeline(pre, clf)
            step = self.pipe.steps[-1][0]
            self.pipe.fit(x[mask], labels[mask], **{f"{step}__sample_weight": weights[mask]})
        self.cal = Calibrator()
        if val is not None and len(val):
            self.cal.fit(self.raw(val), val.viable)
        return self

    def raw(self, df):
        return np.full(len(df), self.constant) if self.constant is not None else self.pipe.predict_proba(df)[:, 1]

    def predict(self, df):
        return self.cal(self.raw(df))


def prompt(r) -> str:
    def show(v):
        return "unknown" if pd.isna(v) else f"{v:.0f}"
    return (f"Country: {r.country} | Destination: {r.destination} | Region: {r.region_tier} | Season: {r.season} | "
            f"Budget: {r.budget} | Source: {r.source_type} | RepeatVisit: {r.local_or_repeat} | "
            f"Sponsored: {r.sponsored} | Climate: {show(r.climate_temp_high_c)}C, "
            f"{show(r.climate_rain_days)} rain days | Quote: {r.quote_text}")


class Transformer:
    def __init__(self, name="microsoft/deberta-v3-small", epochs=6, lr=2e-5, batch=8):
        self.name, self.epochs, self.lr, self.batch = name, epochs, lr, batch

    def _dataset(self, df, weights):
        import torch
        enc = self.tok([prompt(r) for r in df.itertuples()], truncation=True, max_length=320)
        rows = [{**{k: enc[k][i] for k in ("input_ids", "attention_mask")}, "labels": float(y), "weight": float(w)}
                for i, (y, w) in enumerate(zip(df.viable, weights))]

        class Rows(torch.utils.data.Dataset):
            def __len__(self): return len(rows)
            def __getitem__(self, i): return rows[i]
        return Rows()

    def _collate(self, items):
        import torch
        extra = {k: torch.tensor([i[k] for i in items], dtype=torch.float32) for k in ("labels", "weight")}
        batch = self.tok.pad([{k: i[k] for k in ("input_ids", "attention_mask")} for i in items], return_tensors="pt")
        return {**batch, **extra}

    def fit(self, train, val):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
        set_seed(SEED)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        # float32 on purpose: DeBERTa-v3 is unstable in half precision.
        model = AutoModelForSequenceClassification.from_pretrained(self.name, num_labels=1, dtype=torch.float32)

        class SoftBCE(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **_):
                y, w = inputs.pop("labels"), inputs.pop("weight")
                out = model(**inputs)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out.logits.squeeze(-1), y, reduction="none")
                loss = (loss * w).sum() / w.sum()
                return (loss, out) if return_outputs else loss

            def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
                inputs = self._prepare_inputs(inputs)
                y = inputs["labels"].clone()
                with torch.no_grad():
                    loss, out = self.compute_loss(model, inputs, return_outputs=True)
                return loss, out.logits.detach(), y

        def brier(ev):
            return {"brier": float(np.mean((expit(np.asarray(ev.predictions).reshape(-1)) - ev.label_ids) ** 2))}
        args = TrainingArguments(
            output_dir=str(MODELS / "checkpoints"), num_train_epochs=self.epochs, learning_rate=self.lr,
            per_device_train_batch_size=self.batch, per_device_eval_batch_size=16, weight_decay=0.01,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
            metric_for_best_model="brier", greater_is_better=False, remove_unused_columns=False,
            label_names=["labels"], report_to=[], logging_steps=20, seed=SEED)
        self.trainer = SoftBCE(
            model=model, args=args, data_collator=self._collate, compute_metrics=brier,
            train_dataset=self._dataset(train, refine_weights(train)),
            eval_dataset=self._dataset(val, np.ones(len(val))),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        self.trainer.train()
        self.cal = Calibrator().fit(self.raw(val), val.viable)
        return self

    def raw(self, df):
        out = self.trainer.predict(self._dataset(df, np.ones(len(df)))).predictions
        return expit(np.asarray(out, dtype=float).reshape(-1))

    def predict(self, df):
        return self.cal(self.raw(df))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def bootstrap_ci(y, p, groups, n=1000):
    """Resample whole episodes: clips from one episode are not independent."""
    rng, frame = np.random.default_rng(SEED), pd.DataFrame({"e": (np.asarray(p) - np.asarray(y)) ** 2, "g": list(groups)})
    g = frame.groupby("g").e.agg(["sum", "count"]).to_numpy()
    pick = rng.integers(0, len(g), (n, len(g)))
    return np.percentile(g[pick, 0].sum(1) / g[pick, 1].sum(1), [2.5, 97.5])


def score(name, y, p, groups, **extra):
    y, p = np.asarray(y, float), np.asarray(p, float)
    lo, hi = bootstrap_ci(y, p, groups)
    decisive = np.isin(y, [0.0, 1.0])
    auc = roc_auc_score(y[decisive], p[decisive]) if len(set(y[decisive])) == 2 else None
    return {**extra, "model": name, "n": len(y), "episodes": len(set(groups)), "brier": brier(y, p),
            "brier_lo": lo, "brier_hi": hi, "auc": auc}


def base_rate(train):
    return float(np.average(train.viable, weights=train.sample_weight))


def carve_val(df, idx):
    """Split a training index into fit and validation parts, by episode."""
    g = df.episode_or_article_id.iloc[idx]
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(idx, groups=g))
    return idx[a], idx[b]


def main(args):
    table = table_for(args.stage)
    con = connect()
    clips = con.execute(f"""SELECT c.*, s.split FROM {table} c JOIN splits_{args.stage} s USING (clip_id)
                            ORDER BY publish_date, c.episode_or_article_id, clip_id""").df()
    idx = {s: np.flatnonzero(clips.split == s) for s in ("train", "val", "test")}
    makers = {"LogisticRegression": lambda: Baseline("logreg"),
              "LogisticRegression, no climate/holiday": lambda: Baseline("logreg", anchors=False),
              "Gradient boosting": lambda: Baseline("hgb")}
    if args.transformer:
        makers["DeBERTa-v3-small"] = lambda: Transformer(args.model_name, args.epochs)
    print(f"{len(clips)} clips: " + ", ".join(f"{k} {len(v)}" for k, v in idx.items()))

    # 1. Temporal split
    df = prepare(con, table, clips, idx["train"])
    tr, va, te = (df.iloc[idx[s]] for s in ("train", "val", "test"))
    rate = base_rate(tr)
    preds, val_brier = {"Naive base rate": np.full(len(te), rate)}, {}
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, make in makers.items():
        m = make().fit(tr, va)
        preds[name], val_brier[name] = m.predict(te), brier(va.viable, m.predict(va))
        if isinstance(m, Transformer):
            m.trainer.save_model(str(MODELS / "deberta"))
            m.tok.save_pretrained(str(MODELS / "deberta"))
            joblib.dump(m.cal, MODELS / "deberta_calibrator.joblib")
        else:
            joblib.dump(m, MODELS / (name.lower().replace(" ", "_").replace(",", "").replace("/", "_") + ".joblib"))
    metrics = pd.DataFrame([score(n, te.viable, p, te.episode_or_article_id) for n, p in preds.items()])
    print("\nTemporal test\n" + metrics.round(3).to_string(index=False))

    # 2. Leave one channel out
    loco, biggest = [], clips.groupby(["country", "channel_or_pub"]).size().reset_index(name="n")
    biggest = set(biggest.sort_values("n").groupby("country").channel_or_pub.last())
    for ch in clips.channel_or_pub.unique():
        held = np.flatnonzero(clips.channel_or_pub == ch)
        rest = np.flatnonzero(clips.channel_or_pub != ch)
        if clips.episode_or_article_id.iloc[rest].nunique() < 3:
            continue
        fit, val = carve_val(clips, rest)
        d = prepare(con, table, clips, fit)
        h, meta = d.iloc[held], {"channel": ch, "country": clips.country.iloc[held[0]]}
        loco.append(score("Naive base rate", h.viable, np.full(len(h), base_rate(d.iloc[fit])), h.episode_or_article_id, **meta))
        for name, make in makers.items():
            if name.startswith("DeBERTa") and ch not in biggest:
                continue  # one held-out channel per country keeps this affordable
            loco.append(score(name, h.viable, make().fit(d.iloc[fit], d.iloc[val]).predict(h), h.episode_or_article_id, **meta))
    loco = pd.DataFrame(loco)
    if len(loco):
        print("\nLeave-one-channel-out, mean Brier\n" + loco.groupby("model").brier.mean().round(3).to_string())

    # 3. Learning curve: add whole episodes until each size is reached, on a fixed test set
    curve, rng = [], np.random.default_rng(SEED)
    sizes = [s for s in (50, 100, 200, 300, 400, 600, 800, 1200) if s < len(tr)] + [len(tr)]
    for size in sizes:
        for rep in range(5):
            order = rng.permutation(tr.episode_or_article_id.unique())
            count = tr.groupby("episode_or_article_id").size().loc[order].cumsum()
            keep = set(order[: int((count < size).sum()) + 1])
            pick = idx["train"][tr.episode_or_article_id.isin(keep).to_numpy()]
            d = prepare(con, table, clips, pick)
            m = Baseline("logreg").fit(d.iloc[pick], d.iloc[idx["val"]])
            curve.append({"model": "LogisticRegression", "target_clips": size, "clips": len(pick), "rep": rep,
                          "brier": brier(te.viable, m.predict(d.iloc[idx["test"]]))})
    curve = pd.DataFrame(curve)

    # 4. Calibration bins and error slices, on the temporal test set
    bins, slices = [], []
    channel = te.channel_or_pub
    groups = {"all": np.ones(len(te), bool), "sponsored": te.sponsored == 1, "unsponsored": te.sponsored == 0,
              "major hubs": te.region_tier == "major_hub", "secondary and rural": te.region_tier != "major_hub",
              "podcasts": te.source_type.str.startswith("podcast"), "Trash Taste": channel == "Trash Taste",
              "low detail (banter)": te.specificity_score < 0.2, "high detail": te.specificity_score >= 0.2,
              "upbeat but not viable": (te.net_sentiment > 0.2) & (te.viable < 0.5)}
    for name, p in preds.items():
        b = np.clip((p * 5).astype(int), 0, 4)
        for k in range(5):
            if (b == k).any():
                bins.append({"model": name, "bin": k, "predicted": p[b == k].mean(),
                             "actual": te.viable.to_numpy()[b == k].mean(), "n": int((b == k).sum())})
        for g, mask in groups.items():
            mask = np.asarray(mask)
            if mask.any():
                slices.append({"slice": g, "model": name, "n": int(mask.sum()), "brier": brier(te.viable[mask], p[mask])})
    errors = pd.concat([te[["clip_id"]].assign(model=n, predicted=p, error=np.abs(p - te.viable))
                        for n, p in preds.items() if n != "Naive base rate"])

    # 5. Out-of-fold predictions for the dashboard: no clip is scored by a model that trained on it.
    best = min(val_brier, key=val_brier.get)
    folds = min(args.folds, clips.episode_or_article_id.nunique())
    oof = np.zeros(len(clips))
    for fit, held in GroupKFold(folds).split(clips, groups=clips.episode_or_article_id):
        f, v = carve_val(clips, fit)
        d = prepare(con, table, clips, f)
        oof[held] = makers[best]().fit(d.iloc[f], d.iloc[v]).predict(d.iloc[held])
    predictions = pd.DataFrame({"clip_id": clips.clip_id, "model": best, "p_viable": oof})
    if not enough_data(len(clips), clips.episode_or_article_id.nunique()):
        print("\nNOT ENOUGH DATA: the scores above only show that the code runs.")
    print(f"\nDashboard model (lowest validation Brier): {best}")

    for name, frame in {"model_metrics": metrics, "loco_metrics": loco, "learning_curve": curve,
                        "calibration_bins": pd.DataFrame(bins), "slice_metrics": pd.DataFrame(slices),
                        "test_errors": errors, "predictions": predictions,
                        "run_info": pd.DataFrame([{"stage": args.stage, "model": best, "clips": len(clips)}])}.items():
        if len(frame.columns):
            con.register("frame", frame)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM frame")
            con.unregister("frame")
    con.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["smoke", "japan", "full"], default="full")
    p.add_argument("--transformer", action="store_true")
    p.add_argument("--model-name", default="microsoft/deberta-v3-small")
    p.add_argument("--epochs", type=float, default=6)
    p.add_argument("--folds", type=int, default=5)
    main(p.parse_args())
