"""Reads and writes the review file. Here only a person's click sets `viable`; AI estimates are marked in `label_by`."""
from __future__ import annotations

import fcntl
import os
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import schema  # noqa: E402
from features import PLACES, REVIEW_COLS  # noqa: E402

STAGE = "japan"
EDITABLE = {"season": schema.SEASONS, "destination": [d for d, p in PLACES.items() if p[0] == "Japan"],
            "budget": schema.BUDGETS, "style": schema.STYLES}
_backed_up = False


def review_path():
    return schema.DATA / f"review_{STAGE}.csv"


def evidence_path():
    return schema.DATA / "evidence.csv"


@contextmanager
def locked():
    schema.DATA.mkdir(parents=True, exist_ok=True)
    with open(schema.DATA / ".studio.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def read(path=None) -> pd.DataFrame:
    path = path or review_path()
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame(columns=REVIEW_COLS, dtype=str)


def change(edit, path=None):
    """Read, edit, write in one step. If another program saved the file meanwhile, start again from its version."""
    global _backed_up
    path = path or review_path()
    with locked():
        for _ in range(5):
            stamp = path.stat().st_mtime_ns if path.exists() else None
            df, result = edit(read(path))
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            df.to_csv(tmp, index=False)
            if (path.stat().st_mtime_ns if path.exists() else None) == stamp:
                if stamp and not _backed_up and path == review_path():
                    shutil.copy2(path, path.with_name(f"{path.stem}.backup-{time.strftime('%Y%m%d-%H%M%S')}.csv"))
                    _backed_up = True
                os.replace(tmp, path)
                return result
            tmp.unlink()
    raise RuntimeError("The review file keeps changing. Close it in other apps and try again.")


def append(rows: list[dict], path=None) -> int:
    def edit(df):
        new = pd.DataFrame(rows).astype(object)
        new = new.where(new.notna(), "").astype(str)
        new = new[~new.clip_id.isin(df.clip_id)]
        cols = list(dict.fromkeys([*df.columns, *new.columns]))
        return pd.concat([df, new], ignore_index=True).reindex(columns=cols).fillna(""), len(new)
    return change(edit, path)


def is_labeled(df):
    return (df.keep.str.strip() != "") & (df.viable.str.strip() != "")


def is_waiting(df):
    return (df.keep.str.strip() != "") & (df.viable.str.strip() == "")


def label(clip_id: str, values: dict) -> dict:
    """Save one decision. Returns the row as it was, for undo."""
    drop = bool(values.get("drop"))
    new = {}
    if drop:
        new = {"keep": "", "viable": ""}
    else:
        if str(values.get("viable")) not in ("0", "0.5", "1"):
            raise ValueError("Pick worked, didn't work or sources disagree.")
        new = {"keep": "y", "viable": str(values["viable"])}
        for col, allowed in EDITABLE.items():
            if values.get(col) not in allowed:
                raise ValueError(f"Pick a {col}." if not values.get(col) else f"Unknown {col}: {values[col]}")
            new[col] = values[col]
        tags = values.get("friction_tags") or []
        if set(tags) - set(schema.FRICTION):
            raise ValueError("Unknown problem tag.")
        new["friction_tags"] = "|".join(tags)
        new["sponsored"] = str(int(bool(values.get("sponsored"))))
        new["region_tier"] = PLACES[new["destination"]][1]

    def edit(df):
        hit = df.index[df.clip_id == clip_id]
        if not len(hit):
            raise ValueError("That clip is no longer in the review file.")
        before = df.loc[hit[0]].to_dict()
        if not drop and before.get("month"):  # a month from the clip must still fit the season the person picked
            from features import SEASON_MONTHS
            if int(float(before["month"])) not in SEASON_MONTHS[new["season"]]:
                new["month"] = ""
        if "label_by" in df:  # a person's answer replaces an AI estimate
            new.update(label_by="" if drop else "person")
        for k, v in new.items():
            df.loc[hit[0], k] = v
        return df, before
    return change(edit)


def restore(row: dict) -> None:
    def edit(df):
        hit = df.index[df.clip_id == row["clip_id"]]
        for k, v in row.items():
            df.loc[hit[0], k] = v
        return df, None
    change(edit)
