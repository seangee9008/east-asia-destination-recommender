"""Fact checks for labeled clips: publish what was found when a clip's factual claims were looked up online.

  .venv/bin/python src/clip_checks.py

Reads data/clip_checks_japan.psv, one claim per line, columns split by "|", and writes web/local/checks.json.
A clip can have several claims. Quotes, labels and scores are never touched: a label records how the trip went, not whether a fact still holds.
"""
from __future__ import annotations

import json
import os
import sys

from schema import DATA
from things import SITE, read, unsupported

FIELDS = ["claim", "status", "note", "link", "source", "checked"]


def group(rows: list[dict], known: set[str]) -> tuple[dict[str, list[dict]], list[str]]:
    out, bad, seen = {}, [], set()
    for n, r in enumerate(rows, 2):
        if None in r.values() or None in r:
            bad.append(f"line {n}: wrong number of columns")
            continue
        r = {k: v.strip() for k, v in r.items()}
        key = (r["clip_id"], r["claim"])
        why = ("no labeled clip with that id" if r["clip_id"] not in known else "no claim" if not r["claim"]
               else "checked twice" if key in seen else unsupported(r))
        if why:
            bad.append(f"line {n} ({r['claim']}): {why}")
            continue
        seen.add(key)
        out.setdefault(r["clip_id"], []).append({k: r[k] for k in FIELDS})
    return out, bad


def main() -> None:
    path, clips = DATA / "clip_checks_japan.psv", SITE / "clips.json"
    for p in (path, clips):
        if not p.exists():
            sys.exit(f"{p} not found.")
    out, bad = group(read(path), {c["clip_id"] for c in json.loads(clips.read_text())["clips"]})
    if bad:
        sys.exit("Nothing written. Fix these:\n  " + "\n  ".join(bad))
    tmp = SITE / f"checks.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False))
    os.replace(tmp, SITE / "checks.json")
    print(f"{sum(map(len, out.values()))} claims checked in {len(out)} clips. Reload the map to see them.")


if __name__ == "__main__":
    main()
