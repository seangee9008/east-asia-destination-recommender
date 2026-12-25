"""Whisper medium.en for approved episodes that only have audio. Finished transcripts are never redone.

  python src/transcribe.py --stage japan
"""
import argparse
import json
import os
import time

from schema import DATA, STAGES

MODEL = "medium.en"


def load_model(threads: int = 3):
    """CPU only, on a few threads, so a laptop stays cool. Slower than the GPU: roughly the length of the audio or more."""
    from faster_whisper import WhisperModel
    return WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=min(4, max(2, threads)), num_workers=1)


def low_confidence(s: dict) -> bool:
    """Whisper's own warning signs: unsure of the words, probably not speech, or stuck repeating itself."""
    # The no-speech score alone misfires on clear talk, so it only counts when the words are shaky too.
    unsure, silent = s.get("logprob", 0), s.get("no_speech", 0) > 0.6
    return unsure < -0.8 or (silent and unsure < -0.5) or s.get("compression", 1) > 2.4


def transcribe(meta: dict, path, model) -> list[dict]:
    t0 = time.time()
    segs, _ = model.transcribe(meta["audio_path"], vad_filter=True, condition_on_previous_text=False)
    meta["segments"] = [{"start": s.start, "end": s.end, "text": s.text.strip(), "logprob": round(s.avg_logprob, 3),
                         "no_speech": round(s.no_speech_prob, 3), "compression": round(s.compression_ratio, 2)} for s in segs]
    meta["transcript_type"], meta["transcript_model"] = "whisper", MODEL
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    os.replace(tmp, path)
    low = sum(map(low_confidence, meta["segments"]))
    print(f"  {meta['title'][:60]}: {len(segs := meta['segments'])} segments, {low} low confidence, {(time.time() - t0) / 60:.1f} min", flush=True)
    return meta["segments"]


def run(stage: str, threads: int = 3, rest_min: float = 10) -> None:
    """One episode at a time, each saved before a break. Finished episodes are skipped."""
    todo = []
    for path in (DATA / "raw" / stage).glob("*/*.meta.json"):
        meta = json.loads(path.read_text())
        if meta.get("audio_path") and not meta.get("segments"):
            todo.append((meta["duration_sec"] or 0, path, meta))
    if todo:
        print(f"Transcribing {len(todo)} episodes, {sum(t[0] for t in todo) // 60} minutes of audio", flush=True)
        model = load_model(threads)
        for i, (_, path, meta) in enumerate(sorted(todo, key=lambda t: t[0])):
            if i and rest_min:
                print(f"  resting {rest_min:g} min", flush=True)
                time.sleep(rest_min * 60)
            transcribe(meta, path, model)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=list(STAGES), default="japan")
    p.add_argument("--threads", type=int, default=3, help="CPU threads, 2 to 4")
    p.add_argument("--rest", type=float, default=10, help="minutes of rest between episodes")
    a = p.parse_args()
    run(a.stage, a.threads, a.rest)
