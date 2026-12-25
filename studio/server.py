"""The site plus its local features: link drop-in, labeling and chat.

  .venv/bin/python studio/server.py        # then open http://127.0.0.1:8520

Listens on this computer only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "studio"), str(ROOT / "src")]
import blind  # noqa: E402
import chat  # noqa: E402
import fresh  # noqa: E402
import intake  # noqa: E402
import rank  # noqa: E402
import schema  # noqa: E402
import store  # noqa: E402
import trip  # noqa: E402
from features import PLACES  # noqa: E402

MIN_CHANNELS = 3
SHOWN = ["clip_id", "quote_text", "title", "channel_or_pub", "publish_date", "clip_link", "transcript_type", "destination", "destination_basis",
         "season", "season_basis", "month", "budget", "style", "friction_tags", "sponsored", "note", "price_now", "price_checked"]
PUBLIC = ["clip_id", "destination", "season", "budget", "quote_text", "title", "channel_or_pub", "publish_date", "clip_link", "friction_tags", "sponsored", "price_now", "price_checked"]


# ---- jobs: one at a time, in the order they were added ---------------------------------------------
class Jobs:
    def __init__(self):
        self.items, self.ready, self.next = [], threading.Condition(), 1
        threading.Thread(target=self.work, daemon=True).start()

    def add(self, kind, name, run):
        with self.ready:
            if any(j["name"] == name and j["state"] in ("waiting", "running") for j in self.items):
                raise ValueError("That's already in the list.")
            job = {"id": self.next, "kind": kind, "name": name, "state": "waiting", "message": "Waiting its turn", "run": run}
            self.next += 1
            self.items.append(job)
            self.ready.notify()
            return job["id"]

    def work(self):
        while True:
            with self.ready:
                job = next((j for j in self.items if j["state"] == "waiting"), None)
                if not job:
                    self.ready.wait()
                    continue
                job["state"] = "running"
            try:
                job["result"] = job["run"](lambda m: job.update(message=m))
                job.update(state="done", message="")
            except (intake.Refused, ValueError) as err:
                job.update(state="failed", message=str(err))
            except Exception as err:
                traceback.print_exc()
                job.update(state="failed", message=f"Something went wrong: {str(err)[:200]}")

    def view(self):
        return [{k: v for k, v in j.items() if k != "run"} for j in self.items[::-1]][:20]


JOBS, UNDO = Jobs(), []


# ---- what the pages ask for ------------------------------------------------------------------------
def progress() -> dict:
    df = store.read()
    done, wait = df[store.is_labeled(df)], df[store.is_waiting(df)]
    need = {"clips": (len(done), schema.MIN_CLIPS), "episodes": (done.episode_or_article_id.nunique(), schema.MIN_EPISODES),
            "channels": (done.channel_or_pub.nunique(), MIN_CHANNELS)}
    return {"need": {k: {"have": a, "need": b} for k, (a, b) in need.items()}, "waiting": len(wait), "dropped": int((df.keep.str.strip() == "").sum()),
            "labels": {k: int((done.viable.astype(float) == v).sum()) for k, v in (("worked", 1), ("didn't", 0), ("disagree", .5))},
            "seasons": {s: int((done.season == s).sum()) for s in schema.SEASONS},
            "ready": all(a >= b for a, b in need.values()), "undo": len(UNDO), "jobs": [j for j in JOBS.view() if j["kind"] != "trip"]}


def places():
    return [{"destination": d, "country": p[0], "region_tier": p[1]} for d, p in PLACES.items() if p[0] == "Japan"]


def queue() -> dict:
    df = store.read()
    df = df[df.keep.str.strip() != ""].reset_index(drop=True)
    wait, done = store.is_waiting(df), store.is_labeled(df)
    order = rank.next_clips(df.to_dict("records"), list(df.index[done]), list(df.index[wait]), places(), 8) if wait.any() else []
    # The model's own guess is left out on purpose: seeing it would sway the label.
    return {"clips": with_age(df.reindex(columns=SHOWN).fillna("").loc[order].to_dict("records")),
            "options": {**store.EDITABLE, "friction_tags": schema.FRICTION}}


def with_age(clips: list[dict]) -> list[dict]:
    return [{**c, "outdated": fresh.outdated(c["quote_text"], c["publish_date"]) + fresh.price_now(c)} for c in clips]


def evidence() -> dict:
    """Clips that aren't in the scores yet: waiting for a label, or outside the rules."""
    df, extra = store.read(), store.read(store.evidence_path())
    df = df[store.is_waiting(df)].assign(status="waiting for your label")
    extra = extra.assign(status=("shown only: " + extra["why_not"]) if "why_not" in extra else "")
    out = [r for d in (df, extra) for r in d.reindex(columns=[*PUBLIC, "status"]).fillna("").to_dict("records")]
    scored = {c["clip_id"]: old for c in chat.facts().clips if (old := chat.age(c))}
    return {"clips": with_age(out), "outdated": scored}


def save_label(body: dict) -> dict:
    UNDO.append(store.label(str(body.get("clip_id")), body))
    return progress()


def undo() -> dict:
    if not UNDO:
        raise ValueError("Nothing to undo.")
    store.restore(UNDO.pop())
    return progress()


def add_link(body: dict) -> dict:
    url, given = str(body.get("url") or "").strip(), {k: str(body.get(k) or "") for k in ("title", "channel", "date")}
    if not url.startswith(("http://", "https://")):
        raise ValueError("Paste a full link that starts with https://")
    JOBS.add("link", url, lambda say: intake.add(url, given, say))
    return progress()


def update_scores(_body) -> dict:
    p = progress()
    if not p["ready"]:
        raise ValueError("Not enough labels yet.")

    def run(say):
        for message, cmd in (("Building the tables", ["src/features.py", "build", "--stage", store.STAGE]),
                             ("Fitting the model. This takes about 2 minutes.", ["bayes/fit.py", "all", "--source", store.STAGE])):
            while intake.other_transcriber():
                say("Waiting for the transcription that's already running")
                time.sleep(20)
            say(message)
            r = subprocess.run([sys.executable, "-W", "ignore", *cmd], cwd=ROOT, capture_output=True, text=True)
            if r.returncode:
                raise ValueError(((r.stderr.strip() or r.stdout.strip()).splitlines() or ["It failed."])[-1][:300])
        return {"title": "Scores updated"}
    JOBS.add("update", "Update the scores", run)
    return progress()


def trip_job(trip_id):
    return next((j for j in JOBS.view() if j["kind"] == "trip" and j["name"] == trip_id), None)


def show_trip(q) -> dict:
    saved = trip.load(q.get("id", [""])[0])
    return {**trip.build(saved), "job": trip_job(saved["id"])}


def check_trip(body: dict) -> dict:
    trip_id = trip.load(body.get("id"))["id"]
    JOBS.add("trip", trip_id, lambda say: trip.check(trip_id, say))
    return {"job": trip_job(trip_id)}


def stop_trip(body: dict) -> dict:
    job = trip_job(trip.load(body.get("id"))["id"])
    if not job or job["state"] not in ("waiting", "running"):
        raise ValueError("Nothing is running for that trip.")
    return trip.stop(body["id"])


def ask(body: dict) -> dict:
    q = str(body.get("question") or "").strip()
    if not q:
        raise ValueError("Type a question first.")
    if len(q) > 500:
        raise ValueError("Keep it under 500 characters.")
    return chat.answer(q, clean_context(body.get("before")))


def clean_context(b) -> dict | None:
    """The page sends back the last question's reading. Keep only values that could have come from here."""
    if not isinstance(b, dict) or b.get("tool") not in chat.TOOLS:
        return None
    one = lambda k, allowed: b.get(k) if b.get(k) in allowed else None  # noqa: E731
    named = b.get("places") if isinstance(b.get("places"), list) else []
    return {"tool": b["tool"], "places": [p for p in named if p in PLACES], "season": one("season", schema.SEASONS),
            "budget": one("budget", schema.BUDGETS), "country": one("country", schema.COUNTRIES)}


GET = {"/api/trip": show_trip, "/api/trips": lambda _q: trip.saved_trips(), "/api/blind": lambda _q: blind.view(), "/api/status": lambda _q: progress(), "/api/queue": lambda _q: queue(), "/api/evidence": lambda _q: evidence(),
       "/api/live": lambda q: fresh.live(q.get("place", [""])[0])}
POST = {"/api/trip": trip.save, "/api/trip-check": check_trip, "/api/trip-stop": stop_trip, "/api/blind": blind.save, "/api/blind-undo": lambda _b: blind.undo(), "/api/blind-use": lambda _b: blind.use_mine(),
        "/api/add": add_link, "/api/ask": ask, "/api/label": save_label, "/api/undo": lambda _b: undo(), "/api/update": update_scores}


class Handler(SimpleHTTPRequestHandler):
    def allowed(self, writing) -> bool:
        """Other websites open in the same browser must not be able to read or change anything here."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        ok = self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})
        return ok and (not writing or self.headers.get("Content-Type", "").startswith("application/json"))

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def call(self, fn, *args):
        try:
            self.reply(200, fn(*args))
        except ValueError as err:
            self.reply(400, {"error": str(err)})
        except Exception as err:
            traceback.print_exc()
            self.reply(500, {"error": f"Something went wrong: {str(err)[:200]}"})

    def do_GET(self):
        path = self.path.split("?")[0]
        if not self.allowed(False):
            return self.reply(403, {"error": "Not allowed."})
        if path in GET:
            return self.call(GET[path], parse_qs(urlparse(self.path).query))
        if "/." in path:
            return self.reply(404, {"error": "Not found."})
        super().do_GET()

    def do_POST(self):
        path, size = self.path.split("?")[0], int(self.headers.get("Content-Length") or 0)
        if not self.allowed(True) or size > 100_000:
            return self.reply(403, {"error": "Not allowed."})
        if path not in POST:
            return self.reply(404, {"error": "Not found."})
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
            assert isinstance(body, dict)
        except (ValueError, AssertionError):
            return self.reply(400, {"error": "Couldn't read that."})
        self.call(POST[path], body)

    def log_message(self, *a):
        pass


def make(port=8520):
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(ROOT / "web")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8520)
    port = p.parse_args().port
    print(f"Open http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    threading.Thread(target=lambda: chat.facts().find("warm up", []), daemon=True).start()  # loads the search model before the first question
    make(port).serve_forever()
