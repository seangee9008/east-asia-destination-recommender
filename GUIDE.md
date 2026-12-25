# The whole project, explained

Written 24 December 2026. For exact pipeline commands see [README.md](README.md), for the site see [web/README.md](web/README.md).

## What it is

Travel creators say whether trips worked. This project turns those comments into short clips, you label each one, and a
model estimates the chance that a trip to a given place, in a given season, works out. The site shows the scores, how sure
they are, and the quotes behind them.

**Current state:** the site shows real clips: 103 labels from 14 episodes and 13 channels. **98 of those labels are AI estimates**
(`label_by = ai_estimate` in `data/review_japan.csv`), so the scores show what an AI thinks the clips say until a person checks them.
On these clips the Bayesian model does not clearly beat guessing the average (Brier 0.184 against 0.202, gain range -0.014 to +0.040).

## How the data flows

```
links, podcasts, videos, articles
  -> transcript            src/ingest.py, src/transcribe.py   (or paste a link: studio/intake.py)
  -> 35-second clips       src/features.py                    drops ads, banter and clips with nothing concrete
  -> your label            Add and label page                 1 worked, 0 didn't, 0.5 sources disagree
  -> clean tables + checks src/features.py build, src/schema.py
  -> Bayesian model        bayes/fit.py
  -> map, results, chat    web/ and studio/chat.py
```

## The files

| Folder | What it does |
|---|---|
| `src/` | The pipeline: find episodes, fetch, transcribe, cut into clips, store, train baseline models |
| `bayes/` | The Bayesian model, two samplers, model comparison and simulation checks |
| `studio/` | The local server: add links, label, choose the next clip, chat, and the agent experiment |
| `web/` | The four pages: Map, Add and label, Ask, How sure is it? |
| `tests/`, `bayes/test_bayes.py`, `studio/test_*.py` | 195 tests, all offline |
| `config/sources.yaml` | Approved and rejected sources |
| `app.py` | The earlier Streamlit dashboard |
| `data/` | Private: audio, transcripts, labels. Not in the zip |

The pipeline in `src/`, its tests and `app.py` were built outside this chat. This chat built `bayes/`, `studio/` and `web/`.

## Step 1: the map

- A 3D satellite globe with raised terrain. Each place is a glowing dot colored by its score: full red at 25% or less, full blue at 75% or more.
- The bar on the left opens every feature. The sun or moon at its end switches between dark and light colors.
- Drag to move, right-drag (or two fingers) to tilt and turn. "3D" flattens the view, "Reset" shows all of Japan.
- "Show on map" flies to a suggestion. "Fly the route" visits each stop. Touch the map to stop it.
- Satellite and terrain images come from the internet as you move. Offline you get a plain outline map; everything else still works.
- Filters for season, country and budget. Click a place for its scores by season and its quotes.
- Build a route and it simulates the chance that every stop works, instead of just averaging the stops.
- "Plain average" shows the raw labels next to the model, so you can see what the model changes.

## Step 2: the model

**Idea.** The log-odds that a trip worked are a baseline plus effects for season, country in that season, type of region, place,
place in that season, budget, channel, episode and sponsorship. Each group learns how much its members differ. A place with
two clips borrows from similar places; a place with forty mostly speaks for itself. That is partial pooling.

**MCMC.** The model has no exact solution, so samplers explore it. NUTS (from PyMC) does the real fit. A Metropolis sampler
written from scratch checks it with separate code. Their largest disagreement on any score is 1.2 points.

**Monte Carlo.** Every score is hundreds of simulated answers, not one number. Ranges, route odds and "Kyoto wins 92% of
simulations" are all counts over those simulations.

**Results on sample data**

| Check | Result | Meaning |
|---|---|---|
| Brier score on unseen channels | 0.196, against 0.214 for guessing the average | About 8% less error |
| Gradient boosting | 0.195 | A tie. The Bayesian model is used because it also gives ranges |
| 90% ranges, 100 simulated datasets | Held the truth 88.4% of the time | Close to what they promise |
| NUTS health | Worst R-hat 1.007, lowest ESS 915, 0 divergences | The sampler converged |

These show that the method works when the answers are known. They say nothing about real trips.

## Step 3: links and labeling

- Works with YouTube, Shorts, Apple Podcasts episodes, audio files and articles. Not Spotify.
- Shorts, anything under 20 minutes, outside 2024 to 2026 or not about Japan is shown on the map but never trained on.
- Labels save to `data/review_japan.csv`, with a backup first. The pipeline never fills in `viable`; AI estimates are marked `ai_estimate` in `label_by`.
- The next clip is the one expected to shrink the model's uncertainty most. On 60 made-up datasets, error after 100 labels was 17.3
  points, against 17.7 in random order. Real, but small.

## Things to do

- Pick a place on the map, or ask "What is there to do in Kyoto in spring?".
- Suggestions are in `data/things_to_do_japan.psv`, picked by an AI that read the transcripts. `python src/things.py` checks every quote against its
  transcript word for word, adds the timestamped link, and writes `web/local/things.json`. One bad quote stops the whole update.
- `data/fact_checks_japan.psv` holds what an AI found when it looked up all 111 suggestions on 24 December 2026: confirmed, partly confirmed, outdated or wrong, or
  couldn't verify, each with a note, a link and a date. The same command adds them to the site. Tips, quotes, labels and scores don't change. To redo one, edit its line
  and its `checked` date. The site says when a check is over 6 months old.
- `data/clip_checks_japan.psv` does the same for facts inside the labeled clips, such as prices and travel times. `python src/clip_checks.py` shows them under each
  quote. Opinions aren't checked, and the blind check page leaves these results out so they can't sway you.
- "They did this" means the speaker did it. "They suggest this" means they only recommended it. Neither affects the scores.
- Photos: `python src/photos.py` saves freely licensed ones from Wikimedia Commons in `web/photos/`, with credits. Some show the wider area,
  not the exact spot; open the source line under a suggestion to see what its picture shows. Pins use Wikipedia's coordinates.
- New videos don't add suggestions by themselves. Add lines to the file, then run the command again.

## Step 4: chatbot and agent test

The chatbot matches keywords to a lookup, then fills in a written template with real numbers and quotes. It generates no text.
I compared it with a small language model, Qwen2.5-0.5B-Instruct:

| Correct out of 25 | Held-out questions | Hard questions |
|---|---|---|
| Keyword rules (used) | 25 | 5 |
| Small model | 7 | 5 |
| Agent (the model checks its own answer) | 4 | 1 |
| Rules, then the model when unsure | 25 | 6 |

So there is no agent. A larger model is untested. Extra rules added afterwards bring the hard score to 8, but those rules were
written after seeing the questions, so 8 is not a fair test result.

## Blind check of the AI's labels

On "Add and label", choose "Check the AI's labels". It shows 50 random AI-labeled clips and hides the AI's answer until all 50 are done.
Then it shows how often you agreed, Cohen's kappa (agreement beyond luck) and every clip you differed on. Your answers are kept in
`data/blind_check.csv`. The labels only change if you press "Use my answers in the scores". Code: `studio/blind.py`.

## Search by meaning (the retrieval half of RAG)

The chatbot finds clips with `studio/search.py`. It combines shared words with all-MiniLM-L6-v2, a small language model that places similar
meanings close together, so "was it too busy" finds "shoulder to shoulder". Tested on 23 held-out questions over 128 real clips:

| | A right clip in the top 3 | Average precision |
|---|---|---|
| Words alone (before) | 11 of 23 | 0.255 |
| Meaning alone, clips in parts | 14 of 23 | 0.425 |
| Words and meaning (used) | 13 of 23 | 0.378 |

"Words and meaning" was picked on separate tuning questions before this test. Meaning alone scored a little higher here, but
switching after seeing the test would make the result unfair. Both beat words alone by more than chance.

Weak spot: it declined only 2 of 7 questions that no clip answers, so the chatbot calls its results the closest clips, not answers.
Claude wrote the questions and marked the right clips, and no person has checked them. Rerun with `studio/evaluate_search.py`.

**Reaching the search.** Questions about a topic the scores don't cover (language, trains, food, children, crowds) now go to search. Before, words
like "Japanese" or "places" sent many to a ranking. On 24 held-back questions, 24 are now read correctly, up from 7. Claude wrote the
questions and the rules together, so expect real questions to do worse.

The writing half of RAG is not built: answers are still templates and real quotes.

## Trip plan and report

Build a route on the map and press "Finish my trip", or open "Trip plan". Choose dates, nights, travelers, budget and things to do.

- **Without AI:** weather (a forecast if the stay is within 7 days, otherwise 2015 to 2024 averages), a low-to-high cost, a day-by-day plan, graphs,
  the route odds and a printable page. Hotel, food and local travel costs start as rough guesses and are marked as guesses.
- **"Check with Claude"** (optional) runs Claude Code on this Mac. It looks up ticket prices, opening status, trains, typical hotel prices, how long to stay, and
  places your clips don't mention. It sends your stops, months, budget level and picks to Anthropic, and the finished plan for the summary. It counts toward your Claude plan's limits.

What stops it making things up (`studio/trip.py`):

- Claude gets web search and page reading only: no files, commands, settings or connectors. It can't book or pay.
- The site downloads each page itself. "Confirmed" means the quoted words, with the price, are on that page today. If only the price is there, it says so and
  counts it in the high total only. Otherwise the price is hidden and listed as not included.
- "Official" means the address matches the attraction's website on Wikidata, or is a Japanese government address. Known resellers get a warning.
- Code does all the sums. If Claude's summary contains a number that isn't in the report, the summary is thrown away.
- Not proven: opening status, booking advice, travel minutes and Claude's notes. They are labeled as Claude's. A page can also be out of date.
- Trips are saved in `data/trips/`, which is private. Clips, labels and scores never change.

## Keeping it current

A clip records what someone said on a past date. It can't be updated, so the site shows its age and checks what it can.

| Information | What the site does |
|---|---|
| Weather | Live, with a 7-day forecast, for every place |
| Official weather warnings | Live, Japan only |
| Exchange rates | Latest daily rate |
| Prices, rules, timetables | Flagged after 180 days. No free live source exists, so it links to official pages for Japan and South Korea |
| Closures | Flagged after 90 days |
| Weather in a quote | Flagged after 7 days as past weather, not a forecast |
| Prices you looked up (`price_now` in the review file) | Shown beside the quote, and they expire after 180 days too |

The day limits are judgment calls in `studio/fresh.py`. The flags use keywords, so they will miss some claims and flag some harmless ones.
Every live source must carry a recent timestamp. This matters: Japan's old warning feed still answers, but stopped updating on 28 May 2026.
Nothing here changes a quote, a label or a score.

## What to be careful about

- **The scores are not real yet.** Don't plan a trip or claim findings from them.
- **It predicts what creators say, not what will happen to you.** People post the trips worth talking about.
- **One person labels everything.** Label about 50 clips twice, a week apart, and report how often you agree with yourself.
- **The chatbot often misreads typos and indirect questions.** The questions and rules had the same author, so 25 of 25 is optimistic.
- **Not tested end to end:** a real podcast or YouTube link through the Add page. Two real articles and a podcast lookup worked.
- **YouTube:** downloading breaks its terms and it may block you. Keep `data/` private and share code, not transcripts or audio.

## Run it

```bash
.venv/bin/python studio/server.py        # then open http://127.0.0.1:8520
```

On a new computer, install Python 3.11 and ffmpeg, then from this folder:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt -r bayes/requirements.txt
.venv/bin/python -m pytest -q tests bayes studio
.venv/bin/python studio/server.py
```

## What you do next

1. Let the transcription finish, then run `bash run_japan.sh`. It skips finished work and creates `data/review_japan.csv`.
2. Add at least 4 more episodes. You have 6 approved (5 transcribed so far), and each gives at most 15 clips, so they top out at 90
   clips. You need 10 episodes and 100 clips. Use the Add and label page or `src/discover.py`.
3. Label clips on the Add and label page until all three counters are full.
4. Press "Update the scores". The site switches from sample data to yours.
