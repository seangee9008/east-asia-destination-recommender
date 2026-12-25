# Trip map and model

- **Map** (`index.html`): 3D satellite globe, photos, things to do with fact checks, filters, evidence per place with fact checks, and a route builder with Monte Carlo odds.
- **Trip plan** (`trip.html`): dates, weather, costs, graphs, odds and a printable report, with optional price lookups by Claude Code.
- **Add and label** (`label.html`): add a link, label the most useful clip next, update the scores.
- **Ask** (`ask.html`): questions answered from the clips and scores, with quotes and links.
- **How sure is it?** (`model.html`): model comparison, ranges, MCMC and checks.

```bash
.venv/bin/python studio/server.py
```

Then open http://127.0.0.1:8520. Only your computer can reach it. The map page loads satellite and terrain images from
the internet, so those two services see which area you look at. Everything else is served from this folder. The local server goes online for links you add and live conditions.

## Data

- `photos/`: photos and map positions from Wikipedia and Wikimedia Commons, saved by `src/photos.py` with author and license in `photos.json`.
- `demo/`: made-up clips drawn from a known model by `make_sample.py`, plus the fitted results. Never report these scores.
- `local/`: your real clips and results. Private and git-ignored. When both files are there, the site uses them instead of the demo.

```bash
uv pip install -p .venv/bin/python -r bayes/requirements.txt
.venv/bin/python bayes/fit.py all                   # demo
.venv/bin/python bayes/fit.py all --source japan    # your labeled clips; needs 100 clips and 10 episodes
.venv/bin/python -m pytest -q bayes studio
```

## The model (`bayes/model.py`)

Log-odds that a clip says the trip worked = baseline + sponsor effect + season + country in that season + type of region
+ place + place in that season + budget + channel + episode. Each group of effects has its own learned spread, which
decides how strongly thin evidence is pulled toward the rest.

- Scores are for an unsponsored clip from a typical channel. "All" budgets uses the mix seen in the clips.
- Fitted with PyMC's NUTS and cross-checked with a Metropolis sampler written in numpy.
- Compared on channels held out of training. It predicts from trip details only, not from what the clip says.
- Route distances are straight lines, not travel distance or time.

## The local server (`studio/`)

- **Links** (`intake.py`): YouTube, Shorts, Apple Podcasts episodes, audio files and articles. Spotify can't work. If YouTube shows its bot check, it stops and says so.
- Links outside the project's rules (Shorts, under 20 minutes, published outside 2024 to 2026, not Japan) go to `data/evidence.csv`: shown on the map, never trained on.
- **Labels** (`store.py`): saved to `data/review_japan.csv`, with a backup before the first change of each run. No code fills in `viable`.
- **Order** (`rank.py`): picks the clip expected to shrink the model's uncertainty most. `evaluate_queue.py` tests it: a small gain over random order.
- **Out-of-date guardrails** (`fresh.py`): flags prices, rules, timetables, closures and weather remarks past their shelf life, and shows
  live weather (Open-Meteo, non-commercial use), Japan's official warnings (JMA) and exchange rates (Frankfurter). A source whose own timestamp is old
  counts as failed, and the site says it couldn't check. Only a place's coordinates are sent. Quotes, labels and scores never change.
- **Trip report** (`trip.py`): the plan, the sums, the Claude Code lookups and the checks on them. Needs Claude Code installed and signed in for the lookups only.
- **Blind check** (`blind.py`): a person rejudges 50 random AI labels without seeing them, then gets the agreement and Cohen's kappa.
- **Search** (`search.py`): finds clips by shared words and by meaning, with all-MiniLM-L6-v2 (90 MB, runs locally). Without the model it uses words alone.
  To get it: `.venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt`
- **Chat** (`chat.py`): keyword rules pick a lookup and templates write the answer. No text is generated, so it can't invent a number or a quote.

### Why there is no AI agent

`agents.py` compares ways of reading a question with Qwen2.5-0.5B-Instruct. Correct out of 25:

| | Held-out questions | Hard questions (typos, indirect wording) | Seconds each |
|---|---|---|---|
| Keyword rules | 25 | 5 | 0 |
| Small model | 7 | 5 | 0.5 |
| Small model that checks itself (agent) | 4 | 1 | 1 |
| Rules, then the model when unsure | 25 | 6 | 0 |

The agent lost, so the site doesn't use one. A larger model might do better; that is untested. The same author wrote the questions and the rules,
so expect real questions to land between the two columns. The food, hotel and packing rules were added after this test.

Prefecture lines: Natural Earth (public domain), Japan only, rounded to about 100 m, in `lib/japan-prefectures.json`.

Map images: Sentinel-2 cloudless 2020 by EOX (free for non-commercial use, credit required) and Terrain Tiles on AWS. `app.js` removes impossible
spikes from the terrain data. Keep the credits shown on the map.

`lib/`: MapLibre GL 6.23.1, Bricolage Grotesque, d3 7.9.2, topojson-client 3.1.0, world-atlas 2.0.2 (Natural Earth outlines). Licenses in `lib/LICENSES.txt`.
