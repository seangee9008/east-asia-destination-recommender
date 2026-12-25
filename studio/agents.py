"""An experiment: can a small local language model read questions better than the keyword rules in chat.py?

  .venv/bin/python studio/agents.py            # scores each approach on studio/questions.json

  rules     chat.understand, no model
  reader    the model turns the question into one tool call
  agent     the reader, then a second pass where the model checks its own call and may correct it
  fallback  the rules, with the reader only when the rules found nothing to hold on to
Every call is validated, so a bad reading can pick the wrong list but can never invent a number or a quote.
"""
from __future__ import annotations

import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import chat  # noqa: E402
from evaluate_chat import QUESTIONS, right  # noqa: E402
from features import PLACES  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BUDGETS, COUNTRIES = ["budget", "mid", "splurge"], ["Japan", "South Korea", "China"]
SYSTEM = f"""You turn a travel question into one JSON tool call. Reply with JSON only.
Keys: tool, places, season, budget, country. Leave out keys the question does not give.
tool is one of:
rank_places: which place to go
rank_seasons: when to visit a place, or which season is better
place: is one place good
compare: two or more places against each other
problems: what goes wrong in a place
trust: how reliable the scores are
evidence: find what people said about a topic
none: visas, flights, hotels, food, prices, weather forecasts, packing, or not about travel
places come from: {", ".join(PLACES)}. Map cities to these, for example Sapporo is Hokkaido, Fukuoka is Kyushu.
season is spring, summer, autumn or winter. Turn months into seasons. budget is budget or splurge. country is Japan, South Korea or China."""
SHOTS = [("Where should I go in autumn?", {"tool": "rank_places", "season": "autumn"}),
         ("which month should I do Sapporo", {"tool": "rank_seasons", "places": ["Hokkaido"]}),
         ("Is Tokyo worth it in July?", {"tool": "place", "places": ["Tokyo"], "season": "summer"}),
         ("Kyoto or Osaka in spring?", {"tool": "compare", "places": ["Kyoto", "Osaka"], "season": "spring"}),
         ("what are the downsides of Okinawa", {"tool": "problems", "places": ["Okinawa"]}),
         ("how sure are you about Nagano?", {"tool": "trust", "places": ["Nagano"]}),
         ("any clips about sold out tickets", {"tool": "evidence"}),
         ("Do I need a visa for Japan?", {"tool": "none"}),
         ("I'm broke, where in Korea can I go in summer", {"tool": "rank_places", "season": "summer", "budget": "budget", "country": "South Korea"})]


def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16 if device == "mps" else torch.float32, local_files_only=True).to(device).eval()

    def talk(messages) -> str:
        x = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=80, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        return tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
    return talk


def valid(text: str) -> dict:
    """Keep only values that exist. Anything unreadable becomes a plain search."""
    try:
        d = json.JSONDecoder().raw_decode(text, text.index("{"))[0]  # ignores anything after the first object
        assert isinstance(d, dict)
    except (TypeError, ValueError, AssertionError):
        d = {}
    one = lambda k, ok: d.get(k) if isinstance(d.get(k), str) and d.get(k) in ok else None  # noqa: E731
    named = d.get("places") if isinstance(d.get("places"), list) else [d.get("places")]
    places = list(dict.fromkeys(p for p in named if isinstance(p, str) and p in PLACES))
    tool = one("tool", chat.TOOLS) or "evidence"
    if tool in ("rank_seasons", "place", "compare", "problems") and not places:
        tool = "rank_places" if tool == "place" else "evidence"
    return {"tool": tool, "places": places, "season": one("season", chat.SEASONS), "budget": one("budget", BUDGETS), "country": one("country", COUNTRIES)}


def approaches(talk):
    shots = [m for q, a in SHOTS for m in ({"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a)})]

    @lru_cache(maxsize=None)  # the agent and fallback start from the same first reading
    def reader(q):
        return valid(talk([{"role": "system", "content": SYSTEM}, *shots, {"role": "user", "content": q}]))

    def agent(q):
        first = reader(q)
        call = json.dumps({k: v for k, v in first.items() if v})
        return valid(talk([{"role": "system", "content": SYSTEM}, *shots, {"role": "user", "content": q}, {"role": "assistant", "content": call},
                           {"role": "user", "content": f'Check that call against the question "{q}". Is the tool right, and is every place, season, budget and '
                                                       "country in it? Reply with the corrected JSON only."}]))

    def fallback(q):
        ask = chat.understand(q)
        clear = ask["tool"] in ("none", "trust") or ask["places"] or re.search(chat.EVIDENCE, q, re.I) or (ask["tool"] == "rank_places" and ask["season"])
        return ask if clear else reader(q)
    return {"rules": chat.understand, "reader": reader, "agent": agent, "fallback": fallback}


def main():
    splits = sys.argv[1:] or list(QUESTIONS)
    out = {}
    for name, read in approaches(load()).items():
        for split in splits:
            t, got = time.time(), [(w, read(w["q"])) for w in QUESTIONS[split]]
            ok = [right(w, g) for w, g in got]
            # The worst mistake: answering with scores when it should have declined.
            slips = sum(w["tool"] == "none" and g["tool"] != "none" for w, g in got)
            out.setdefault(name, {})[split] = {"right": sum(ok), "of": len(ok), "should_have_declined": slips, "seconds": round((time.time() - t) / len(ok) + (out["reader"][split]["seconds"] if name == "agent" else 0), 2)}
            print(f"{name:9}{split:5} {sum(ok):2}/{len(ok)}  answered when it should decline: {slips}  {out[name][split]['seconds']}s each", flush=True)
    if set(splits) == set(QUESTIONS):
        (Path(__file__).parent / "agent_results.json").write_text(json.dumps({"model": MODEL, "results": out}, indent=1))


if __name__ == "__main__":
    main()
