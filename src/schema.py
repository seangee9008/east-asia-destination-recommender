"""Canonical schema, DuckDB storage and the smoke-test gate. Shared by every stage."""
from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VIABILITY_DATA", ROOT / "data"))
MODELS = Path(os.environ.get("VIABILITY_MODELS", ROOT / "models"))
DB = DATA / "viability.duckdb"

MIN_DURATION = 1200
STAGES = {"smoke": "clips_smoke", "japan": "clips_japan", "full": "clips"}  # stage -> table
MIN_CLIPS, MIN_EPISODES = 100, 10  # below either, scores are noise and are not shown
TRANSCRIPTS = ["creator captions", "auto captions", "whisper", "uploaded", "article", "unknown"]
BASES = ["stated", "inferred", "unknown"]
LABELERS = ["person", "ai_estimate"]  # who set `viable`
COUNTRIES = ["Japan", "South Korea", "China"]
SEASONS = ["spring", "summer", "autumn", "winter"]
SOURCE_TYPES = ["youtube_video", "podcast_youtube", "podcast_spotify", "article"]
REGION_TIERS = ["major_hub", "secondary_city", "rural_nature"]
BUDGETS = ["budget", "mid", "splurge"]
STYLES = ["solo", "family", "transit", "slow"]
FRICTION = ["crowds", "heat_humidity", "rain_typhoon", "cold_snow", "air_quality", "transit_gap",
            "booking_wall", "payment_app", "language_signage", "cost_spike", "closure"]

# (name, DuckDB type, nullable)
COLUMNS = [
    ("clip_id", "VARCHAR", False), ("run_stage", "VARCHAR", False), ("country", "VARCHAR", False),
    ("source_type", "VARCHAR", False), ("channel_or_pub", "VARCHAR", False),
    ("episode_or_article_id", "VARCHAR", False), ("title", "VARCHAR", False), ("duration_sec", "INTEGER", True),
    ("publish_date", "DATE", False), ("source_url", "VARCHAR", False), ("start_sec", "INTEGER", True),
    ("quote_text", "VARCHAR", False), ("clip_link", "VARCHAR", False), ("transcript_type", "VARCHAR", False),
    ("destination_basis", "VARCHAR", False),
    ("destination", "VARCHAR", False), ("region_tier", "VARCHAR", False), ("season", "VARCHAR", False),
    ("month", "INTEGER", True), ("budget", "VARCHAR", False), ("style", "VARCHAR", False),
    ("friction_tags", "VARCHAR[]", False),
    ("local_or_repeat", "TINYINT", False), ("sponsored", "TINYINT", False),
    ("specificity_score", "DOUBLE", False),
    ("net_sentiment", "DOUBLE", False), ("conviction", "DOUBLE", False), ("caveat_rate", "DOUBLE", False),
    ("channel_centered_sentiment", "DOUBLE", False),
    ("climate_temp_high_c", "DOUBLE", True), ("climate_rain_days", "DOUBLE", True),
    ("peak_holiday_flag", "TINYINT", True),
    ("viable", "DOUBLE", False), ("sample_weight", "DOUBLE", False), ("label_by", "VARCHAR", False),
]
NAMES = [c[0] for c in COLUMNS]


def table_for(stage: str) -> str:
    return STAGES[stage]


def cell_text(p: float, n: int, split: bool, enough: bool) -> str:
    """One heatmap cell. The disagreement mark is a second line inside the cell, so it cannot run into the next season."""
    return (f"{p:.0%}" if enough else f"n={n}") + ("<br>◆" if split else "")


@contextmanager
def review_lock():
    """Held while a review file is read, changed and saved. The labeling site (studio/store.py) takes the same lock,
    so drafting or importing clips can never overwrite a label being saved."""
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / ".studio.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def save_review(df, path) -> None:
    """Replace the file in one step, so nothing ever sees it half written."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def enough_data(clips: int, episodes: int) -> bool:
    return clips >= MIN_CLIPS and episodes >= MIN_EPISODES


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    DATA.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DB), read_only=read_only)


def create_table(con, table: str) -> None:
    cols = ", ".join(f"{n} {t}{'' if null else ' NOT NULL'}" for n, t, null in COLUMNS)
    con.execute(f"CREATE OR REPLACE TABLE {table} ({cols}, PRIMARY KEY (clip_id))")


def write_clips(con, df: pd.DataFrame, stage: str) -> None:
    """Load into a typed table first, so Parquet inherits the exact declared types."""
    table = table_for(stage)
    con.execute("BEGIN")
    try:
        create_table(con, table)
        con.register("incoming", df[NAMES])
        select = ", ".join(f"CAST({n} AS {t}) AS {n}" for n, t, _ in COLUMNS)
        con.execute(f"INSERT INTO {table} SELECT {select} FROM incoming")
        con.unregister("incoming")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    export_parquet(con, stage)


def export_parquet(con, stage: str) -> None:
    table = table_for(stage)
    con.execute(f"COPY {table} TO '{DATA / (table + '.parquet')}' (FORMAT parquet)")


def make_temporal_splits(con, stage: str, fractions=(0.6, 0.2)) -> None:
    """Oldest -> train, newest -> test. Cuts fall between publish DATES, so an episode, or two
    episodes from the same day, can never straddle a boundary."""
    table = table_for(stage)
    days = con.execute(
        f"SELECT publish_date, count(*) n FROM {table} GROUP BY 1 ORDER BY 1").df()
    if len(days) < 3:
        raise SystemExit(f"{table}: need at least 3 distinct publish dates to split, have {len(days)}")
    share_before = (days.n.cumsum() - days.n / 2) / days.n.sum()
    split = ["train" if s < fractions[0] else "val" if s < sum(fractions) else "test" for s in share_before]
    split[0], split[-1] = "train", "test"
    if "val" not in split:  # tiny smoke sets: give validation the last training day that is not day 0
        i = max((k for k, s in enumerate(split) if s == "train"), default=0)
        split[i if i > 0 else 1] = "val"
    days["split"] = split
    con.register("days", days)
    con.execute(f"""CREATE OR REPLACE TABLE splits_{stage} AS
        SELECT c.clip_id, c.episode_or_article_id, d.split
        FROM {table} c JOIN days d USING (publish_date)""")
    con.unregister("days")


def center_sentiment(con, table: str, train_ids: list[str]) -> pd.DataFrame:
    """net_sentiment minus the channel's mean, using TRAIN clips only.
    A channel with no training clips falls back to the global training mean."""
    con.register("train_ids", pd.DataFrame({"clip_id": pd.Series(train_ids, dtype="str")}))
    out = con.execute(f"""
        WITH tr AS (SELECT * FROM {table} SEMI JOIN train_ids USING (clip_id)),
             ch AS (SELECT channel_or_pub, avg(net_sentiment) m FROM tr GROUP BY 1)
        SELECT c.clip_id,
               c.net_sentiment - coalesce(ch.m, (SELECT avg(net_sentiment) FROM tr)) AS centered
        FROM {table} c LEFT JOIN ch USING (channel_or_pub)""").df()
    con.unregister("train_ids")
    return out


def create_views(con, stage: str) -> None:
    t = table_for(stage)
    s = "" if stage == "full" else f"_{stage}"
    con.execute(f"""CREATE OR REPLACE VIEW v_channel_mood{s} AS
        SELECT country, channel_or_pub, count(*) clips, avg(net_sentiment) mean_sentiment,
               avg(viable) mean_viable FROM {t} GROUP BY ALL""")
    con.execute(f"""CREATE OR REPLACE VIEW v_friction_freq{s} AS
        SELECT country, tag, count(*) clips FROM (SELECT country, unnest(friction_tags) tag FROM {t})
        GROUP BY ALL""")
    # "Credible" = unsponsored. Compare channel averages, so one talkative host is one voice.
    con.execute(f"""CREATE OR REPLACE VIEW v_disagreement{s} AS
        WITH ch AS (SELECT country, destination, season, channel_or_pub, avg(viable) v
                    FROM {t} WHERE sponsored = 0 GROUP BY ALL)
        SELECT country, destination, season, count(*) channels, max(v) - min(v) spread,
               var_pop(v) variance, (count(*) >= 2 AND max(v) - min(v) > 0.35) AS split_opinion
        FROM ch GROUP BY ALL""")


def run_gate(con, stage: str = "smoke") -> list[tuple[str, bool, str]]:
    """The four required assertions, each split up so a failure says what to fix."""
    t, results = table_for(stage), []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), str(detail)))

    def bad(where):
        # `IS NOT TRUE` counts NULLs as failures; a plain comparison would skip them.
        return con.execute(f"SELECT count(*) FROM {t} WHERE ({where}) IS NOT TRUE").fetchone()[0]

    n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
    check("1a table is not empty", n > 0, f"{n} clips")

    want = [(c, ty) for c, ty, _ in COLUMNS]
    got = [(r[0], r[1]) for r in con.execute(f"DESCRIBE {t}").fetchall()]
    check("1b table columns and types", got == want, sorted(set(got) ^ set(want)))
    pq = DATA / f"{t}.parquet"
    got = [(r[0], r[1]) for r in con.execute(f"DESCRIBE SELECT * FROM '{pq}'").fetchall()] if pq.exists() else []
    check("1c parquet columns and types", got == want, sorted(set(got) ^ set(want)))
    nulls = {c: bad(f"{c} IS NOT NULL") for c, _, null in COLUMNS if not null}
    check("1d no nulls in required columns", not any(nulls.values()), {k: v for k, v in nulls.items() if v})
    check("1e clip_id is unique", con.execute(
        f"SELECT count(*) = count(DISTINCT clip_id) FROM {t}").fetchone()[0])

    vocab = {"country": COUNTRIES, "source_type": SOURCE_TYPES, "season": SEASONS, "budget": BUDGETS,
             "region_tier": REGION_TIERS, "style": STYLES, "run_stage": [stage],
             "transcript_type": TRANSCRIPTS, "destination_basis": BASES, "label_by": LABELERS}
    off = {c: bad(f"{c} IN ({','.join(repr(v) for v in vals)})") for c, vals in vocab.items()}
    off["friction_tags"] = bad(f"list_has_all({FRICTION!r}, friction_tags)")
    off["month"] = bad("month IS NULL OR month BETWEEN 1 AND 12")
    # Episode search stays at 2024 on (WINDOW in ingest.py); 2023 is allowed for clips added by hand.
    off["publish_date"] = bad("publish_date BETWEEN DATE '2023-01-01' AND DATE '2026-12-31'")
    off["net_sentiment"] = bad("net_sentiment BETWEEN -1 AND 1")
    off["conviction"] = bad("conviction BETWEEN 0 AND 1")
    check("1f values are in the allowed sets", not any(off.values()), {k: v for k, v in off.items() if v})

    short = con.execute(f"""SELECT count(*) FROM {t} WHERE source_type != 'article'
        AND (duration_sec IS NULL OR start_sec IS NULL OR duration_sec < {MIN_DURATION})""").fetchone()[0]
    shorts = con.execute(f"SELECT count(*) FROM {t} WHERE source_url LIKE '%/shorts/%'").fetchone()[0]
    check("2 long-form only, no Shorts", short + shorts == 0, f"{short} short or untimed, {shorts} Shorts URLs")

    leaks = con.execute(f"""SELECT count(*) FROM (SELECT episode_or_article_id FROM splits_{stage}
        GROUP BY 1 HAVING count(DISTINCT split) > 1)""").fetchone()[0]
    sizes = dict(con.execute(f"SELECT split, count(*) FROM splits_{stage} GROUP BY 1").fetchall())
    missing = con.execute(f"SELECT count(*) FROM {t} ANTI JOIN splits_{stage} USING (clip_id)").fetchone()[0]
    check("3 no episode crosses splits", leaks == 0 and len(sizes) == 3 and missing == 0,
          f"{leaks} leaking, {missing} unassigned, sizes {sizes}")

    v, w = bad("viable BETWEEN 0 AND 1"), bad("sample_weight > 0 AND isfinite(sample_weight)")
    check("4 target and weight bounds", v + w == 0, f"{v} bad targets, {w} bad weights")
    gaps = {c: bad(f"length(trim(CAST({c} AS VARCHAR))) > 0") for c in ("quote_text", "channel_or_pub", "title", "publish_date")}
    gaps["clip_link"] = bad("clip_link LIKE 'http%'")
    gaps["youtube timestamp"] = con.execute(f"""SELECT count(*) FROM {t} WHERE start_sec IS NOT NULL
        AND source_url LIKE '%youtube.com/watch%' AND clip_link NOT LIKE '%t=' || start_sec || 's'""").fetchone()[0]
    check("5 every clip has its source", not any(gaps.values()), {k: v for k, v in gaps.items() if v})
    return results


def print_gate(results) -> bool:
    for name, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail and detail != '[]' and detail != '{}' else ''}")
    return all(ok for _, ok, _ in results)
