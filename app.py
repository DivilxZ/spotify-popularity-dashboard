import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Spotify Popularity Analysis", layout="wide")


@st.cache_data
def load():
    songs = pd.read_csv("spotify_clean.csv")
    preds = pd.read_csv("predictions.csv")
    metrics = pd.read_csv("model_metrics.csv")
    imp = pd.read_csv("feature_importance.csv")
    return songs, preds, metrics, imp


songs, preds, metrics, imp = load()

st.title("What Makes a Song Popular?")
st.caption(
    "Analysis of ~28K Spotify tracks. Data cleaned and aggregated with "
    "PySpark; popularity model trained with Spark MLlib."
)

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
genres = sorted(songs.playlist_genre.unique())
sel_genres = st.sidebar.multiselect("Genre", genres, default=genres)
y_min = int(songs.release_year.min())
y_max = int(songs.release_year.max())
years = st.sidebar.slider("Release year", y_min, y_max, (1990, y_max))
hide_zero = st.sidebar.checkbox("Hide popularity = 0 tracks", value=False)

f = songs[
    songs.playlist_genre.isin(sel_genres)
    & songs.release_year.between(*years)
]
if hide_zero:
    f = f[f.track_popularity > 0]
if f.empty:
    st.warning("No tracks match these filters.")
    st.stop()

# ---------- KPIs ----------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Tracks", f"{len(f):,}")
k2.metric("Avg popularity", f"{f.track_popularity.mean():.1f}")
k3.metric("Avg energy", f"{f.energy.mean():.2f}")
k4.metric("Avg danceability", f"{f.danceability.mean():.2f}")
k5.metric("Avg length (min)", f"{f.duration_min.mean():.2f}")

features = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_min",
]

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Audio Features", "Top Artists", "Model Results"]
)

# ---------- Tab 1: Overview ----------
with tab1:
    c1, c2 = st.columns(2)
    g = (
        f.groupby("playlist_genre")
        .agg(tracks=("track_id", "count"),
             avg_popularity=("track_popularity", "mean"))
        .reset_index()
    )
    fig = px.bar(g, x="playlist_genre", y="avg_popularity", color="tracks",
                 title="Average Popularity by Genre")
    c1.plotly_chart(fig, width="stretch")

    fig = px.histogram(f, x="track_popularity", nbins=50,
                       title="Popularity Distribution")
    c2.plotly_chart(fig, width="stretch")

    yr = f.groupby("release_year").track_popularity.mean().reset_index()
    fig = px.line(yr, x="release_year", y="track_popularity",
                  title="Average Popularity by Release Year")
    st.plotly_chart(fig, width="stretch")

# ---------- Tab 2: Audio features ----------
with tab2:
    feat = st.selectbox("Audio feature", features)
    c1, c2 = st.columns(2)

    sample = f.sample(min(3000, len(f)), random_state=1)
    fig = px.scatter(sample, x=feat, y="track_popularity",
                     color="playlist_genre", opacity=0.5,
                     title=f"{feat} vs Popularity (sample)")
    c1.plotly_chart(fig, width="stretch")

    corr = f[features + ["track_popularity"]].corr()["track_popularity"]
    corr = corr.drop("track_popularity").sort_values()
    corr_df = corr.reset_index()
    corr_df.columns = ["feature", "correlation"]
    fig = px.bar(corr_df, x="correlation", y="feature", orientation="h",
                 title="Correlation with Popularity")
    c2.plotly_chart(fig, width="stretch")

    profile_cols = ["danceability", "energy", "valence",
                    "acousticness", "speechiness"]
    prof = f.groupby("playlist_genre")[profile_cols].mean().round(3)
    fig = px.imshow(prof, text_auto=True, aspect="auto",
                    title="Average Audio Profile by Genre")
    st.plotly_chart(fig, width="stretch")

# ---------- Tab 3: Top artists ----------
with tab3:
    min_tracks = st.slider("Minimum tracks per artist", 3, 30, 10)
    a = (
        f.groupby("track_artist")
        .agg(tracks=("track_id", "count"),
             avg_popularity=("track_popularity", "mean"))
        .reset_index()
    )
    a = a[a.tracks >= min_tracks].nlargest(15, "avg_popularity")
    if a.empty:
        st.info("No artists meet this threshold with the current filters.")
    else:
        fig = px.bar(a.sort_values("avg_popularity"), x="avg_popularity",
                     y="track_artist", orientation="h", color="tracks",
                     title="Top Artists by Average Popularity")
        st.plotly_chart(fig, width="stretch")

# ---------- Tab 4: Model results ----------
with tab4:
    models_only = metrics[metrics.model != "Baseline (mean)"]
    best = models_only.sort_values("rmse").iloc[0]
    base = metrics.loc[metrics.model == "Baseline (mean)", "rmse"].iloc[0]

    msg = (
        f"Best model: **{best.model}**. "
        f"RMSE {best.rmse:.2f} vs baseline {base:.2f}, "
        f"R2 = {best.r2:.3f}. "
        "Audio features explain only a small share of popularity."
    )
    st.info(msg)

    c1, c2 = st.columns(2)
    c1.dataframe(metrics, width="stretch", hide_index=True)
    fig = px.bar(metrics, x="model", y="rmse",
                 title="RMSE by Model (lower is better)")
    c2.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    fig = px.bar(imp.sort_values("importance"), x="importance", y="feature",
                 orientation="h",
                 title="Feature Importance (Random Forest)")
    c3.plotly_chart(fig, width="stretch")

    p = preds[preds.playlist_genre.isin(sel_genres)]
    p = p.sample(min(2000, len(p)), random_state=1)
    fig = px.scatter(p, x="track_popularity", y="predicted_popularity",
                     color="playlist_genre", opacity=0.5,
                     hover_data=["track_name", "track_artist"],
                     title="Actual vs Predicted Popularity (test set)")
    c4.plotly_chart(fig, width="stretch")
