"""Check clips against the audio by ear. No accuracy figure exists until a person has filled in the sheet.

  python src/accuracy.py sheet --stage japan    # 20 random clips -> data/accuracy_check_japan.csv
  python src/accuracy.py score --stage japan    # refuses until every row is filled in
"""
import argparse
import json
import sys

import pandas as pd

from schema import DATA, STAGES

ASK = ["words_match_audio", "place_is_right", "season_is_right"]


def local_audio(stage: str) -> dict:
    out = {}
    for p in (DATA / "raw" / stage).glob("*/*.meta.json"):
        m = json.loads(p.read_text())
        out[m["episode_or_article_id"]] = m.get("audio_path", "")
    return out


def sheet(stage: str, n: int = 20, seed: int = 7) -> None:
    out = DATA / f"accuracy_check_{stage}.csv"
    if out.exists():
        sys.exit(f"{out} already exists and may hold your answers, so it was left alone.")
    df = pd.read_csv(DATA / f"review_{stage}.csv", dtype=str, keep_default_na=False)
    df = df[df.keep.str.strip() != ""]
    pick = df.sample(min(n, len(df)), random_state=seed)
    t = pd.to_numeric(pick.start_sec).fillna(0).astype(int)
    audio = local_audio(stage)
    pd.DataFrame({
        **{c: "" for c in ASK}, "notes": "", "listen_from": [f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" for s in t],
        "link": pick.clip_link, "local_audio": pick.episode_or_article_id.map(lambda e: audio.get(e, "")), "quote_text": pick.quote_text,
        "destination": pick.destination, "destination_basis": pick.destination_basis, "season": pick.season,
        "channel": pick.channel_or_pub, "title": pick.title, "date": pick.publish_date, "transcript_type": pick.transcript_type,
        "clip_id": pick.clip_id}).to_csv(out, index=False)
    print(f"{len(pick)} random clips in {out}. Listen, then put y or n in: {', '.join(ASK)}.")


def score(stage: str) -> None:
    df = pd.read_csv(DATA / f"accuracy_check_{stage}.csv", dtype=str, keep_default_na=False)
    ans = df[ASK].apply(lambda c: c.str.strip().str.lower().str[:1])
    todo = int((~ans.isin(["y", "n"])).any(axis=1).sum())
    if todo:
        sys.exit(f"No accuracy figure yet: {todo} of {len(df)} rows are not filled in with y or n.")
    for c in ASK:
        k, n, z = int((ans[c] == "y").sum()), len(ans), 1.96
        mid, half = (k / n + z * z / (2 * n)) / (1 + z * z / n), z * ((k / n * (1 - k / n) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
        print(f"{c}: {k} of {n} (95% range {mid - half:.0%} to {mid + half:.0%})")
    print("This measures whether clips match what was said, not whether the speaker's opinion is true.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["sheet", "score"])
    p.add_argument("--stage", choices=list(STAGES), default="japan")
    a = p.parse_args()
    (sheet if a.what == "sheet" else score)(a.stage)
