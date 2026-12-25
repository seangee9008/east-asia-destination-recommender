# East Asia trip viability

Where to go in Japan, and when, from what travelers said in long videos, podcasts and articles. Runs on your own computer.

- **Site:** a 3D map with photos and things to do, a route builder, a trip report with costs and weather, and a chat that searches the clips by meaning.
- **Model:** a Bayesian model of how likely a trip is to work out, by place and season. It doesn't clearly beat guessing the average yet.
- **Labels:** most were estimated by an AI and a few by a person. They are speakers' opinions, not checked facts.
- **Private data isn't here:** without your own `data/`, the site shows made-up sample data.

Python 3.11: Parquet + DuckDB, scikit-learn, PyMC, MapLibre. Start with [GUIDE.md](GUIDE.md).

## What it looks like

![Map of Japan in autumn, with a glowing dot per place and photo cards on the right](docs/images/map.jpg)

| A place, with things to do on the map | A route, with its odds |
|---|---|
| ![Kyoto in spring: scores by season and pins for suggestions](docs/images/place.jpg) | ![Kyoto, Takayama and Tokyo in winter, with simulated results](docs/images/route.jpg) |
| **The trip report** | **How sure is it?** |
| ![Trip report for Kyoto, Nara and Osaka with a cost range](docs/images/trip.jpg) | ![Model comparison chart](docs/images/model.jpg) |

<img src="docs/images/phone.jpg" width="260" alt="The map on a phone, with the features along the bottom">

Taken on 24 December 2026 with real clips; a fresh copy shows sample data. Photo authors and licenses are in
[photos.json](web/photos/photos.json). Map images: Sentinel-2 cloudless by EOX (contains modified Copernicus Sentinel data 2020).

## Start small: Japan only

```bash
.venv/bin/python src/discover.py    # proposes episodes, downloads nothing
# copy the rows you want to data/approved_episodes.csv with approve = y, then:
bash run_japan.sh                   # fetches only those, transcribes, drafts data/review_japan.csv
.venv/bin/python src/accuracy.py sheet   # 20 random clips to check by ear
# label data/review_japan.csv (see LABELING.md), then:
bash run_japan.sh finish            # builds the tables, runs the gate, trains, opens the dashboard
```

If YouTube asks for a bot check, fetching stops there. Run the same command again a few hours later.

## Find better Japan episodes

`python src/discover.py` searches YouTube by keyword and the Japan podcast feeds, ranks titles and descriptions by how
clearly they are about a trip in Japan, and writes `data/proposed_episodes_<time>.csv`. It downloads no media. It looks
up at most 30 new videos per run and stops if YouTube asks for a bot check.

## Run everything

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # also install ffmpeg
python -m pytest -q                        # offline, synthetic data

python src/ingest.py vet                   # 1. check every source -> data/vet_report.csv
#    edit config/sources.yaml: drop failures, add article publish dates
python src/ingest.py fetch --stage smoke   # 2. smoke scrape, includes one Trash Taste episode
python src/features.py draft --stage smoke #    transcribe, slice -> data/review_smoke.csv
#    label it (LABELING.md)
python src/features.py build --stage smoke #    typed tables + the gate
python src/train.py --stage smoke          #    checks that it runs; the scores mean nothing at this size

python src/ingest.py fetch --stage full    # 3. refuses to start unless the smoke gate passes
#    draft, label and build again with --stage full
python src/train.py --stage full --transformer
streamlit run app.py
```

## Site, labeling and Bayesian model

`.venv/bin/python studio/server.py` opens the map, labeling page and chat at http://127.0.0.1:8520.
See [GUIDE.md](GUIDE.md). The site and the pipeline share one lock on `data/review_japan.csv`.

## Layout

- `studio/`, `web/`, `bayes/`: local server, pages, Bayesian model (see GUIDE.md)
- `config/sources.yaml`: shortlist, quotas, title filters, rejected sources
- `src/schema.py`: the one schema definition, splits, train-only centering, views, gate
- `src/ingest.py`, `src/features.py`, `src/train.py`, `app.py`
- `tests/`: synthetic data generator and checks

## Decisions to know about

- **Splits live in `splits_smoke` / `splits_full`**, because the canonical clip schema has no split column.
- **`channel_centered_sentiment` is recomputed inside every fold.** The stored column matches the temporal split.
  An unseen channel uses the overall training mean.
- **Agreement-based weights are computed on training clips only**, with a floor of 0.5 so dissent survives.
- **Dashboard scores are out-of-fold**, so no clip is scored by a model trained on its own episode.
- **Holiday flags are by month**, and blank when no month is stated. Lunar holidays flag every month they can fall in.
- **A second baseline omits climate and holidays**, to show whether those inputs earn their place.
- Brier ranges resample whole episodes, because clips from one episode are not independent.

- **Transcripts**: creator captions, then auto captions, then Whisper `medium.en`. `transcript_type` records which.
  Low-confidence Whisper segments are dropped and end the clip, so every quote is one continuous stretch.
- **`destination_basis`** is `stated` when the clip names the place, `inferred` when it comes from the previous 90 seconds
  or the title. Check the inferred ones.
- **No scores below 100 clips or 10 episodes.** The dashboard shows clip counts instead.
- **Clips are opinions**, not verified facts. No accuracy figure is given until `accuracy.py score` has a full sheet.

## Limits
- Podcasts insert ads per download, so a podcast time matches the local audio file, not always the online player.
- Creator captions can be edited or translated, so they may differ from the spoken words.

- Publish season is only a proxy for trip season when picking episodes.
- Place matching uses the `PLACES` list in `features.py`. Add places as sources mention them.
- Downloading from YouTube with yt-dlp is against YouTube's terms of service. Keep `data/` private, and share code and
  results rather than transcripts or audio.
