import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Spotify Popularity Analysis", layout="wide")

@st.cache_data
def load():
    return (pd.read_csv("spotify_clean.csv"), pd.read_csv("predictions.csv"),
            pd.read_csv("model_metrics.csv"), pd.read_csv("feature_importance.csv"))

songs, preds, metrics, imp = load()

st.title("🎵 What Makes a Song Popular?")
st.caption("Analysis of ~28K Spotify tracks. Data cleaned and aggregated with PySpark; "
           "popularity model trained with Spark MLlib.")

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
genres = sorted(songs.playlist_genre.unique())
sel_genres = st.sidebar.multiselect("Genre", genres, default=genres)
y_min, y_max = int(songs.release_year.min()), int(songs.release_year.max())
years = st.sidebar.slider("Release year", y_min, y_max, (1990, y_max))
hide_zero = st.sidebar.checkbox("Hide popularity = 0 tracks", value=False)

f = songs[songs.playlist_genre.isin(sel_genres) & songs.release_year.between(*years)]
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

features = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "duration_min"]

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Audio Features", "Top Artists", "Model Results"])

# ---------- Tab 1: Overview ----------
with tab1:
    c1, c2 = st.columns(2)
    g = f.groupby("playlist_genre").agg(tracks=("track_id", "count"),
                                        avg_popularity=("track_popularity", "mean")).reset_index()
    c1.plotly_chart(px.bar(g, x="playlist_genre", y="avg_popularity", color="tracks",
                           title="Average Popularity by Genre"), use_container_width=True)
    c2.plotly_chart(px.histogram(f, x="track_popularity", nbins=50,
                                 title="Popularity Distribution"), use_container_width=True)
    yr = f.groupby("release_year").track_popularity.mean().reset_index()
    st.plotly_chart(px.line(yr, x="release_year", y="track_popularity",
                            title="Average Popularity by Release Year"), use_container_width=True)

# ---------- Tab 2: Audio features ----------
with tab2:
    feat = st.selectbox("Audio feature", features)
    c1, c2 = st.columns(2)
    sample = f.sample(min(3000, len(f)), random_state=1)
    c1.plotly_chart(px.scatter(sample, x=feat, y="track_popularity", color="playlist_genre",
                               opacity=0.5, title=f"{feat} vs Popularity (sample)"),
                    use_container_width=True)
    corr = f[features + ["track_popularity"]].corr()["track_popularity"].drop("track_popularity")
    c2.plotly_chart(px.bar(corr.sort_values().reset_index(), x="track_popularity", y="index",
                           orientation="h", labels={"track_popularity": "correlation", "index": ""},
                           title="Correlation with Popularity"), use_container_width=True)
    prof = f.groupby("playlist_genre")[["danceability", "energy", "valence",
                                        "acousticness", "speechiness"]].mean().round(3)
    st.plotly_chart(px.imshow(prof, text_auto=True, aspect="auto",
                              title="Average Audio Profile by Genre"), use_container_width=True)

# ---------- Tab 3: Top artists ----------
with tab3:
    min_tracks = st.slider("Minimum tracks per artist", 3, 30, 10)
    a = (f.groupby("track_artist").agg(tracks=("track_id", "count"),
                                       avg_popularity=("track_popularity", "mean"))
          .query("tracks >= @min_tracks").nlargest(15, "avg_popularity").reset_index())
    if a.empty:
        st.info("No artists meet this threshold with the current filters.")
    else:
        st.plotly_chart(px.bar(a.sort_values("avg_popularity"), x="avg_popularity",
                               y="track_artist", orientation="h", color="tracks",
                               title="Top Artists by Average Popularity"),
                        use_container_width=True)

# ---------- Tab 4: Model results ----------
with tab4:
    best = metrics[metrics.model != "Baseline (mean)"].sort_values("rmse").iloc[0]
    base = metrics.loc[metrics.model == "Baseline (mean)", "rmse"].iloc[0]
    st.info(f"Best model: **{best.model}**. RMSE {best.rmse:.2f} vs baseline {base:.2f}, "
            f"R² = {best.r2:.3f}. Audio features explain only a small share of popularity.")
        c1, c2 = st.columns(2)
    c1.dataframe(metrics, use_container_width=True, hide_index=True)
    rmse_title = "RMSE by Model (lower is better)"
    c2.plotly_chart(px.bar(metrics, x="model", y="rmse", title=rmse_title),
                    use_container_width=True)
