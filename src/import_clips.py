"""Add clips prepared by hand to a review file. Existing rows are never changed, and `viable` is never filled in.

  python src/import_clips.py data/imports/trash_taste_clips.csv --since 2023-01-01
"""
import argparse
import re

import pandas as pd

from features import PLACES, REVIEW_COLS, clip_link, missing_sources
import schema
from schema import DATA, STAGES


def add(clips_path, stage: str = "japan", since: str = "2023-01-01") -> int:
    with schema.review_lock():
        return _add(clips_path, stage, since)


def _add(clips_path, stage: str, since: str) -> int:
    new = pd.read_csv(clips_path, dtype=str, keep_default_na=False)
    new = new[new.publish_date >= since].copy()
    unknown = sorted(set(new.destination) - set(PLACES))
    if unknown:
        raise SystemExit(f"Add these to PLACES in features.py first: {unknown}")
    path = DATA / f"review_{stage}.csv"
    old = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=REVIEW_COLS)
    new = new[~new.clip_id.isin(old.clip_id)].copy()
    if new.empty:
        return 0
    new["viable"] = ""
    guess = new.get("start_sec_is_estimate", pd.Series("", index=new.index)) == "yes"
    new["clip_link"] = [clip_link(u, float(s) if s else None) for u, s in zip(new.source_url, new.start_sec)]
    new["transcript_type"] = "uploaded"
    new["destination_basis"] = ["stated" if re.search(rf"\b(?:{PLACES[d][4]})\b", q, re.I) else "inferred" for d, q in zip(new.destination, new.quote_text)]
    new["season_basis"] = ["context" if s else "" for s in new.season]
    new["label_from"] = ""
    if guess.any() and "note" in new:
        new.loc[guess, "note"] = (new.note[guess] + " Time is an estimate.").str.strip()
    if len(bad := missing_sources(new)):
        raise SystemExit(f"{len(bad)} clips have no complete source: {list(bad.clip_id)[:5]}")
    cols = list(old.columns) + [c for c in REVIEW_COLS + list(new.columns) if c not in old.columns]
    cols = list(dict.fromkeys(cols))
    schema.save_review(pd.concat([old, new], ignore_index=True).reindex(columns=cols).fillna(""), path)
    return len(new)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clips")
    p.add_argument("--stage", choices=list(STAGES), default="japan")
    p.add_argument("--since", default="2023-01-01", help="skip episodes published before this date")
    a = p.parse_args()
    print(f"Added {add(a.clips, a.stage, a.since)} clips to data/review_{a.stage}.csv. `viable` is blank for you to fill in.")
