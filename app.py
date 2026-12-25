"""Streamlit dashboard. Reads data/viability.duckdb only; no Whisper or Transformer runs here.

  streamlit run app.py
"""
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from schema import (BUDGETS, COUNTRIES, DB, MIN_CLIPS, MIN_EPISODES, REGION_TIERS, SEASONS, SOURCE_TYPES, cell_text,
                    connect, enough_data, table_for)  # noqa: E402

st.set_page_config(page_title="East Asia trip viability", layout="wide")
DARK = st.context.theme.type == "dark"
INK, MUTED, GRID = ("#efefef", "#9c9c9c", "#303030") if DARK else ("#191919", "#666666", "#e7e7e7")
MID, SURFACE = ("#383838", "#191919") if DARK else ("#efefef", "#ffffff")
SERIES = ["#338ced", "#e76624", "#00a888"] if DARK else ["#257de0", "#f47230", "#00b894"]
RED, BLUE = ("#eb6263", "#338ced") if DARK else ("#ec4647", "#257de0")
LABEL = lambda s: str(s).replace("_", " ")  # noqa: E731

if not DB.exists():
    st.info("No data yet. Run `ingest.py`, `features.py` and `train.py` first (see README).")
    st.stop()


@st.cache_data(ttl=60)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = connect(read_only=True)
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


tables = set(query("SELECT table_name FROM information_schema.tables").table_name)
if "predictions" not in tables:
    st.info("Clips are loaded but no model has run. Run `python src/train.py --stage smoke` (or `full`).")
    st.stop()
info = query("SELECT * FROM run_info").iloc[0]
CLIPS = table_for(info.stage)
size = query(f"SELECT count(*) clips, count(DISTINCT episode_or_article_id) episodes FROM {CLIPS}").iloc[0]
ENOUGH = enough_data(size.clips, size.episodes)
NOT_ENOUGH = (f"Not enough data for model scores: {size.clips} labeled clips from {size.episodes} episodes. "
              f"Scores appear at {MIN_CLIPS} clips and {MIN_EPISODES} episodes.")
if "label_by" in query(f"SELECT * FROM {CLIPS} LIMIT 0"):  # absent in tables built before labels had an author
    ai = query(f"SELECT count(*) n FROM {CLIPS} WHERE label_by = 'ai_estimate'").n[0]
    if ai:
        st.warning(f"Rough estimate: an AI, not a person, judged {ai} of the {size.clips} labeled clips from their text.")


def style(fig, height, **layout):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13), **layout)
    fig.update_xaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font_color=MUTED, automargin=True)
    return fig


# ---- filters -------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    country = st.selectbox("Country", ["All"] + COUNTRIES)
    season = st.multiselect("Season", SEASONS)
    budget = st.multiselect("Budget", BUDGETS)
    tier = st.multiselect("Region type", REGION_TIERS, format_func=LABEL)
    hide_hubs = st.toggle("Hide major hubs")
    source = st.multiselect("Source type", SOURCE_TYPES, format_func=LABEL)
    no_sponsor = st.toggle("Hide sponsored")
    repeat_only = st.toggle("Repeat/local voices only")

where, params = ["TRUE"], []
if country != "All":
    where.append("country = ?")
    params.append(country)
for col, picked in (("season", season), ("budget", budget), ("region_tier", tier), ("source_type", source)):
    if picked:
        where.append(f"{col} IN ({','.join('?' * len(picked))})")
        params += picked
if hide_hubs:
    where.append("region_tier != 'major_hub'")
if no_sponsor:
    where.append("sponsored = 0")
if repeat_only:
    where.append("local_or_repeat = 1")
BASE = f"WITH f AS (SELECT c.*, p.p_viable FROM {CLIPS} c JOIN predictions p USING (clip_id) WHERE {' AND '.join(where)})"
P = tuple(params)

st.title("When does an East Asia trip work?")
st.caption("Clips are travelers' opinions about their own trips, not verified facts.")
if ENOUGH:
    st.caption(f"{info.clips} clips from the {info.stage} run, scored by {info.model}. Each clip is scored by a model "
               "that never saw its episode.")
else:
    st.warning(NOT_ENOUGH)

cells = query(f"""{BASE}, ch AS (
      SELECT country, destination, season, channel_or_pub, avg(viable) v FROM f WHERE sponsored = 0 GROUP BY ALL),
    split AS (SELECT country, destination, season, count(*) >= 2 AND max(v) - min(v) > 0.35 AS split_opinion
              FROM ch GROUP BY ALL)
    SELECT country, destination, season, sum(p_viable * sample_weight) / sum(sample_weight) p, count(*) n,
           count(DISTINCT channel_or_pub) channels, coalesce(any_value(split_opinion), false) split_opinion
    FROM f LEFT JOIN split USING (country, destination, season)
    GROUP BY ALL ORDER BY country, destination""", P)
if cells.empty:
    st.warning("No clips match these filters.")
    st.stop()

# ---- 1. destination x season ---------------------------------------------------------------------
st.subheader("Viability by destination and season" if ENOUGH else "Clips by destination and season")
cells["row"] = cells.destination + ("<br>" + cells.country if cells.country.nunique() > 1 else "")
order = sorted(cells.row.unique(), key=lambda r: (r.split("<br>")[-1], r), reverse=True)
fig = go.Figure(go.Scatter(
    x=cells.season, y=cells.row, mode="markers+text", text=[cell_text(r.p, r.n, r.split_opinion, ENOUGH) for r in cells.itertuples()],
    textfont=dict(color=INK, size=13), customdata=cells[["country", "destination", "season", "n", "channels"]],
    marker=dict(symbol="square", size=38, color=cells.p, cmin=0, cmax=1,
                colorscale=[[0, RED], [0.5, MID], [1, BLUE]],
                colorbar=dict(title="Viable", tickformat=".0%", thickness=10, orientation="h", y=0, yanchor="top")) if ENOUGH else
    dict(symbol="square", size=38, color=MID),
    hovertemplate="%{customdata[1]}, %{x}<br>" + ("%{marker.color:.0%} viable<br>" if ENOUGH else "") +
                  "%{customdata[3]} clips, %{customdata[4]} channels<extra></extra>", showlegend=False))
style(fig, 130 + 52 * len(order), clickmode="event+select")
fig.update_xaxes(categoryorder="array", categoryarray=SEASONS, range=[-0.5, 3.5], showgrid=False, side="top")
fig.update_yaxes(categoryorder="array", categoryarray=order, range=[-0.6, len(order) - 0.4], showgrid=False)
event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key="heatmap", theme=None)
st.caption("Tap a cell for its evidence. ◆ = unsponsored channels disagree by more than 0.35. "
           "Cells with one or two clips are anecdotes: check the clip count.")

points = [p for p in (event.selection.points if event else []) if p.get("customdata")]
clicked = None
if points:
    cd = points[0]["customdata"]
    cd = list(cd.values()) if isinstance(cd, dict) else list(cd)
    clicked = (cd[1], cd[2])

# ---- 5. evidence ---------------------------------------------------------------------------------
st.subheader("Evidence, side by side")
options = [(r.destination, r.season) for r in cells.sort_values("n", ascending=False).itertuples()]
if clicked in options and st.session_state.get("last_click") != clicked:
    st.session_state.cell = clicked
st.session_state.last_click = clicked
if st.session_state.get("cell") not in options:
    st.session_state.cell = options[0]
dest, seas = st.selectbox("Destination and season", options, key="cell", format_func=lambda o: f"{o[0]}, {o[1]}")
ev = query(f"{BASE} SELECT * FROM f WHERE destination = ? AND season = ? ORDER BY sample_weight DESC", P + (dest, seas))


def link(r):
    if pd.isna(r.start_sec):
        return f"[Read the source]({r.source_url})"
    t = int(r.start_sec)
    clock = f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
    if re.search(r"youtube\.com|youtu\.be", r.source_url):
        return f"[Watch at {clock}]({r.source_url}{'&' if '?' in r.source_url else '?'}t={t}s)"
    return f"[Open the episode]({r.source_url}), then go to {clock}"


def card(r):
    with st.container(border=True):
        st.text(r.quote_text if len(r.quote_text) <= 420 else r.quote_text[:420].rsplit(" ", 1)[0] + "…")
        st.caption(" · ".join([r.channel_or_pub, "sponsored" if r.sponsored else "unsponsored",
                               "repeat visit" if r.local_or_repeat else "short trip",
                               "high detail" if r.specificity_score >= 0.2 else "low detail",
                               f"labeled {r.viable:.1f}" + (f", model {r.p_viable:.0%}" if ENOUGH else ""),
                               f"place {r.destination_basis}"]))
        st.markdown(link(r))


left, right = st.columns(2)
for box, title, part in ((left, "It works", ev[ev.viable > 0.5]), (right, "It doesn't", ev[ev.viable < 0.5])):
    with box:
        st.markdown(f"**{title}** ({len(part)})")
        for r in part.head(4).itertuples():
            card(r)
        if part.empty:
            st.caption("No clips on this side.")
mixed = ev[ev.viable == 0.5]
if len(mixed):
    with st.expander(f"Contested ({len(mixed)})"):
        for r in mixed.head(6).itertuples():
            card(r)

# ---- 2. friction ---------------------------------------------------------------------------------
st.subheader("Which frictions go with worse trips")
drop = query(f"""{BASE}, base AS (SELECT country, sum(p_viable) s, count(*) n FROM f GROUP BY 1),
    tagged AS (SELECT country, tag, sum(p_viable) s, count(*) n
               FROM (SELECT country, p_viable, unnest(friction_tags) tag FROM f) GROUP BY ALL)
    SELECT t.country, t.tag, t.n, (b.s - t.s) / (b.n - t.n) - t.s / t.n AS drop
    FROM tagged t JOIN base b USING (country) WHERE t.n >= 3 AND b.n - t.n >= 3 ORDER BY drop""", P)
if not ENOUGH:
    st.info("Not enough data")
elif drop.empty:
    st.caption("Not enough tagged clips under these filters.")
else:
    shown = [c for c in COUNTRIES if c in set(drop.country)]
    for box, c in zip(st.columns(len(shown)), shown):
        d = drop[drop.country == c]
        fig = go.Figure(go.Bar(x=d["drop"] * 100, y=[LABEL(t) for t in d.tag], orientation="h", width=0.55,
                               marker=dict(color=SERIES[0], cornerradius=4), text=[f"{v * 100:+.0f}" for v in d["drop"]],
                               textposition="outside", textfont_color=INK, customdata=d.n,
                               hovertemplate="%{y}: %{x:.0f} points lower<br>%{customdata} clips<extra></extra>"))
        style(fig, 90 + 32 * len(d))
        reach = max(1.0, d["drop"].abs().max() * 100) * 1.35
        fig.update_xaxes(title="Points lower", range=[-reach if d["drop"].min() < 0 else 0, reach])
        with box:
            st.markdown(f"**{c}**")
            st.plotly_chart(fig, key=f"friction_{c}", theme=None)
    st.caption("Points lower than clips without that tag. Association, not cause: tags often appear together. Negative means tagged clips scored higher.")

# ---- 3. hype vs smooth ---------------------------------------------------------------------------
st.subheader("Hype or genuinely smooth?")
pts = query(f"{BASE} SELECT country, destination, season, channel_or_pub, channel_centered_sentiment x, caveat_rate y FROM f", P)
fig = go.Figure()
for i, c in enumerate(COUNTRIES):
    d = pts[pts.country == c]
    if len(d):
        fig.add_trace(go.Scatter(x=d.x, y=d.y, mode="markers", name=c, customdata=d[["destination", "season", "channel_or_pub"]],
                                 marker=dict(size=9, color=SERIES[i], symbol=["circle", "diamond", "square"][i],
                                             line=dict(width=1.5, color=SURFACE)),
                                 hovertemplate="%{customdata[0]}, %{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
fig.add_vline(x=0, line_color=MUTED, line_width=1)
style(fig, 400, legend=dict(orientation="h", y=1.12, x=0), showlegend=True)
fig.update_xaxes(title="Mood compared with that channel's usual")
fig.update_yaxes(title="Caveat words per 100", range=[-0.3, max(1, pts.y.max() * 1.1)])
st.plotly_chart(fig, key="hype", theme=None)
st.caption("Right and high: upbeat but full of warnings. Right and low: upbeat with few warnings.")

# ---- 4. model ------------------------------------------------------------------------------------
st.subheader("Can you trust the model?")
if not ENOUGH:
    st.info("Not enough data")
    st.stop()
m = query("SELECT * FROM model_metrics ORDER BY brier DESC")
bins = query("SELECT * FROM calibration_bins ORDER BY bin")
a, b = st.columns(2)
with a:
    st.markdown("**Brier score on the newest episodes** (lower is better)")
    fig = go.Figure(go.Bar(x=m.brier, y=m.model, orientation="h", width=0.5, marker=dict(color=SERIES[0], cornerradius=4),
                           error_x=dict(type="data", symmetric=False, array=m.brier_hi - m.brier,
                                        arrayminus=m.brier - m.brier_lo, color=MUTED, thickness=1.5),
                           customdata=m[["brier_lo", "brier_hi", "n", "episodes"]],
                           hovertemplate="%{y}: %{x:.3f}<br>95% range %{customdata[0]:.3f} to %{customdata[1]:.3f}"
                                         "<br>%{customdata[2]} clips, %{customdata[3]} episodes<extra></extra>"))
    style(fig, 330)
    st.plotly_chart(fig, key="brier", theme=None)
    st.caption("Lines show 95% ranges from resampling episodes. Overlapping ranges are not a clear win.")
with b:
    st.markdown("**Calibration**")
    models = [x for x in bins.model.unique() if x != "Naive base rate"]
    pick = st.selectbox("Model", models, index=models.index(info.model) if info.model in models else 0)
    d = bins[bins.model == pick]
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dash", width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d.predicted, y=d.actual, mode="lines+markers+text", text=[f"n={n}" for n in d.n],
                             textposition="top center", textfont_color=MUTED, line=dict(color=SERIES[0], width=2), marker_size=9,
                             hovertemplate="predicted %{x:.0%}, actual %{y:.0%}<extra></extra>"))
    style(fig, 270, showlegend=False)
    fig.update_xaxes(title="Predicted", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title="Actual", tickformat=".0%", range=[-0.05, 1.18])
    st.plotly_chart(fig, key="cal", theme=None)

with st.expander("Tables: heatmap, scores, unseen channels, error slices, learning curve"):
    st.dataframe(cells.drop(columns="row"), hide_index=True)
    st.dataframe(m, hide_index=True)
    if "loco_metrics" in tables:
        st.dataframe(query("SELECT model, country, channel, n, brier FROM loco_metrics ORDER BY channel, brier"), hide_index=True)
    st.dataframe(query("SELECT * FROM slice_metrics ORDER BY slice, brier"), hide_index=True)
    st.dataframe(query("SELECT model, target_clips, avg(brier) brier, stddev(brier) sd FROM learning_curve GROUP BY ALL ORDER BY 2"), hide_index=True)
