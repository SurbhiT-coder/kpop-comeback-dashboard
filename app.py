import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="K-Pop Comeback Momentum", layout="wide")


# ---------------------------------------------------------------
# 1. DATA LOAD (cached so the files are read only once)
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    daily = pd.read_csv("reentry_data.csv", parse_dates=["date"])
    stints = pd.read_csv("stints_metrics.csv", parse_dates=["entry_date", "exit_date"])
    fandom = pd.read_csv("fandom_scores.csv")
    return daily, stints, fandom


daily, stints, fandom = load_data()

# Total re-entries per song (used by the re-entry count filter)
reentry_per_song = (
    stints[stints["entry_type"] == "re_entry"].groupby("song_id").size().rename("song_reentries")
)
stints = stints.merge(reentry_per_song, on="song_id", how="left")
stints["song_reentries"] = stints["song_reentries"].fillna(0).astype(int)
daily = daily.merge(reentry_per_song, on="song_id", how="left")
daily["song_reentries"] = daily["song_reentries"].fillna(0).astype(int)

# ---------------------------------------------------------------
# 2. SIDEBAR FILTERS
# ---------------------------------------------------------------
st.sidebar.header("Filters")

# Filter 1: Date range
min_d, max_d = daily["date"].min().date(), daily["date"].max().date()
date_range = st.sidebar.date_input("Date range", [min_d, max_d], min_value=min_d, max_value=max_d)
if len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start, end = pd.to_datetime(min_d), pd.to_datetime(max_d)

# Filter 2: Artist and Song
artists = st.sidebar.multiselect("Artist", sorted(stints["artist_name"].unique()))
song_pool = stints if not artists else stints[stints["artist_name"].isin(artists)]
songs = st.sidebar.multiselect("Song", sorted(song_pool["song_name"].unique()))

# Filter 3: Re-entry count
max_re = int(stints["song_reentries"].max())
min_re = st.sidebar.slider("Minimum re-entries per song", 0, max_re, 0)

# Filter 4: Album type toggle
album_choice = st.sidebar.radio("Album type", ["All", "single", "album"])

# ---------------------------------------------------------------
# 3. APPLY FILTERS
# ---------------------------------------------------------------
f_st = stints[(stints["entry_date"] >= start) & (stints["entry_date"] <= end)]
f_daily = daily[(daily["date"] >= start) & (daily["date"] <= end)]

if artists:
    f_st = f_st[f_st["artist_name"].isin(artists)]
    f_daily = f_daily[f_daily["artist_name"].isin(artists)]
if songs:
    f_st = f_st[f_st["song_name"].isin(songs)]
    f_daily = f_daily[f_daily["song_name"].isin(songs)]

f_st = f_st[f_st["song_reentries"] >= min_re]
f_daily = f_daily[f_daily["song_reentries"] >= min_re]

if album_choice != "All":
    f_st = f_st[f_st["album_type"] == album_choice]
    f_daily = f_daily[f_daily["album_type"] == album_choice]

f_re = f_st[f_st["entry_type"] == "re_entry"]
f_first = f_st[f_st["entry_type"] == "first_entry"]

# ---------------------------------------------------------------
# 4. HEADER + KPI CARDS
# ---------------------------------------------------------------
st.title("K-Pop Comeback Momentum Dashboard")
st.caption("South Korea Top 50 Playlist | Chart re-entry, comeback momentum and fandom intensity analysis")

if f_st.empty:
    st.warning("No data found for these filters. Please relax the filters.")
    st.stop()

n_songs = f_st["song_id"].nunique()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Songs", n_songs)
c2.metric("Re-entry events", len(f_re))
c3.metric("Avg re-entries per song", round(len(f_re) / n_songs, 2))
c4.metric("Median retention (days)", round(f_re["days_in_stint"].median(), 1) if len(f_re) else "-")
c5.metric("Avg momentum score", round(f_re["momentum_score"].mean(), 2) if len(f_re) else "-")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Re-entry Timeline", "Momentum Spikes", "Comeback vs First Entry",
    "Content Attributes", "Fandom Leaderboard",
])

# ---------------------------------------------------------------
# TAB 1: Re-entry timeline visualizer
# ---------------------------------------------------------------
with tab1:
    st.subheader("Re-entry timeline")
    st.write("Select a song to see when it entered the chart, left it and came back. "
             "Red diamond = re-entry.")

    options = sorted(f_daily["song_name"].unique())
    if options:
        # Default to the song with the most re-entries
        top_song = (f_daily.groupby("song_name")["is_reentry"].sum().sort_values(ascending=False).index[0])
        pick = st.selectbox("Select song", options, index=options.index(top_song))
        s = f_daily[f_daily["song_name"] == pick].sort_values("date")
        re_pts = s[s["is_reentry"]]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=s["date"], y=s["position"], mode="lines+markers",
                                 name="Chart position", marker=dict(size=4)))
        fig.add_trace(go.Scatter(x=re_pts["date"], y=re_pts["position"], mode="markers",
                                 name="Re-entry", marker=dict(size=13, color="red", symbol="diamond")))
        fig.update_yaxes(autorange="reversed", title="Position (1 = best)", range=[51, 0])
        fig.update_xaxes(title="Date")
        fig.update_layout(height=420, title=f"{pick}")
        st.plotly_chart(fig)

    st.markdown("**When did re-entries happen?**")
    if len(f_re):
        monthly = f_re.assign(month=f_re["entry_date"].dt.to_period("M").astype(str)) \
                      .groupby("month").size().reset_index(name="re_entries")
        fig2 = px.bar(monthly, x="month", y="re_entries", title="Re-entry events per month",
                      labels={"month": "Month", "re_entries": "Re-entry events"})
        st.plotly_chart(fig2)
        st.caption("December 2024 has the most re-entries of any month. Christmas-themed songs account for only a small part of it, so the peak is not mainly seasonal.")

# ---------------------------------------------------------------
# TAB 2: Momentum spike detection
# ---------------------------------------------------------------
with tab2:
    st.subheader("Momentum spike detection")
    if len(f_re):
        fig = px.histogram(f_re, x="momentum_score", nbins=30,
                           title="Re-entry momentum score distribution",
                           labels={"momentum_score": "Momentum score"})
        st.plotly_chart(fig)
        st.caption("Most comebacks are small; large momentum spikes are rare.")

        top_n = st.slider("Number of top spikes to show", 5, 25, 10)
        top = f_re.sort_values("momentum_score", ascending=False).head(top_n).copy()
        # One bar per re-entry event (label includes the date so repeat comebacks of a song stay separate)
        top["event"] = top["song_name"] + " (" + top["entry_date"].dt.strftime("%d %b %Y") + ")"
        fig = px.bar(top, x="momentum_score", y="event",
                     color="artist_name", orientation="h", title=f"Top {top_n} comeback spikes",
                     labels={"momentum_score": "Momentum score", "event": "Song (re-entry date)", "artist_name": "Artist"})
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig)

        show_top = top[["song_name", "artist_name", "entry_date", "entry_position",
                        "peak_position", "entry_pop", "peak_pop", "days_in_stint",
                        "momentum_score"]].copy()
        show_top["entry_date"] = show_top["entry_date"].dt.date
        st.dataframe(show_top.round(2))
    else:
        st.info("There are no re-entries for the selected filters.")

# ---------------------------------------------------------------
# TAB 3: Comeback vs first entry
# ---------------------------------------------------------------
with tab3:
    st.subheader("Comeback vs first entry")
    cmp = f_st.groupby("entry_type").agg(
        events=("song_id", "count"),
        avg_momentum=("momentum_score", "mean"),
        median_days_retained=("days_in_stint", "median"),
        avg_entry_position=("entry_position", "mean"),
        avg_pop_surge=("pop_surge", "mean"),
    ).round(2).reset_index()
    st.dataframe(cmp)

    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.box(f_st, x="entry_type", y="momentum_score", color="entry_type",
                     title="Momentum score",
                     labels={"entry_type": "Entry type", "momentum_score": "Momentum score"})
        st.plotly_chart(fig)
    with col_b:
        fig = px.box(f_st, x="entry_type", y="days_in_stint", color="entry_type",
                     title="Days retained on chart (log scale)", log_y=True,
                     labels={"entry_type": "Entry type", "days_in_stint": "Days on chart"})
        st.plotly_chart(fig)
    st.caption("First entries debut higher and stay longer. Re-entries typically start near the bottom "
               "of the chart and often last only a few days.")

# ---------------------------------------------------------------
# TAB 4: Content attribute vs momentum
# ---------------------------------------------------------------
with tab4:
    st.subheader("Content attributes vs momentum (re-entries only)")
    if len(f_re):
        col_a, col_b = st.columns(2)
        with col_a:
            fig = px.box(f_re, x="album_type", y="momentum_score", color="album_type",
                         title="Album vs single",
                         labels={"album_type": "Album type", "momentum_score": "Momentum score"})
            st.plotly_chart(fig)
        with col_b:
            fig = px.box(f_re, x="is_explicit", y="momentum_score", color="is_explicit",
                         title="Explicit vs clean",
                         labels={"is_explicit": "Explicit", "momentum_score": "Momentum score"})
            st.plotly_chart(fig)

        col_c, col_d = st.columns(2)
        with col_c:
            fig = px.scatter(f_re, x="duration_min", y="momentum_score", hover_name="song_name",
                             title="Song duration vs momentum", opacity=0.6,
                             labels={"duration_min": "Duration (minutes)", "momentum_score": "Momentum score"})
            st.plotly_chart(fig)
        with col_d:
            fig = px.scatter(f_re, x="total_tracks", y="momentum_score", hover_name="song_name",
                             title="Album size vs momentum", opacity=0.6,
                             labels={"total_tracks": "Tracks in album", "momentum_score": "Momentum score"})
            st.plotly_chart(fig)

        album_m = f_re.loc[f_re["album_type"] == "album", "momentum_score"].mean()
        single_m = f_re.loc[f_re["album_type"] == "single", "momentum_score"].mean()
        if pd.notna(album_m) and pd.notna(single_m) and single_m > 0:
            st.metric("Album Comeback Advantage Index", round(album_m / single_m, 2))
        st.caption("Statistical tests found no significant difference between these groups (p > 0.05).")
    else:
        st.info("There are no re-entries for the selected filters.")

# ---------------------------------------------------------------
# TAB 5: Fandom intensity leaderboard
# ---------------------------------------------------------------
with tab5:
    st.subheader("Fandom intensity leaderboard")
    valid_ids = f_st["song_id"].unique()
    lb = fandom[fandom["song_id"].isin(valid_ids)]
    min_for_lb = st.slider("Minimum re-entries to qualify for the leaderboard", 1, 10, 2)
    lb = lb[lb["reentry_count"] >= min_for_lb].sort_values("fandom_score", ascending=False)

    if len(lb):
        n_show = st.slider("Number of songs to show", 5, 30, 10, key="lb_n")
        show = lb.head(n_show)
        fig = px.bar(show, x="fandom_score", y="song_name",
                     color="artist_name", orientation="h", title="Fandom Intensity Proxy Score",
                     labels={"fandom_score": "Fandom score", "song_name": "Song", "artist_name": "Artist"})
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig)
        st.dataframe(show[["song_name", "artist_name", "reentry_count", "avg_spike_sharpness",
                           "avg_recovery_speed", "fandom_score"]].round(2))

        st.markdown("**Artist level**")
        art = lb.groupby("artist_name").agg(songs=("song_id", "count"),
                                            total_reentries=("reentry_count", "sum"),
                                            avg_fandom_score=("fandom_score", "mean")) \
                .sort_values("total_reentries", ascending=False).head(10).round(2).reset_index()
        st.dataframe(art)
    else:
        st.info("No songs qualify for the leaderboard with these filters. Lower the minimum re-entries.")
