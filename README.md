# What Makes a Song Popular? Analyzing Spotify Audio Features with PySpark

Analysis of about 28,000 Spotify tracks: data cleaning and exploratory analysis with PySpark, popularity prediction with Spark MLlib, and an interactive Streamlit dashboard.

**Live dashboard:** https://spotify-popularity-dashboard-2zhzc8fcpyxt9cbxbtfhzr.streamlit.app/

## Team

| Name | Student ID |
|---|---|
| Mahmoud Mohamed Kandeel | 692400455 |
| Ibrahim Mohamed | 692400082 |
| Ereny Wadie | 692400450 |
| Sandy Samer | 692400485 |
| Nouran Ahmed | 692400482 |
| Rowaina Salama | 692400514 |

## Dataset

- **Source:** [30000 Spotify Songs on Kaggle](https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs), uploaded by joebeachcapital, data collected from the Spotify API.
- **License:** [Open Data Commons Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/)
- **Size:** 32,833 rows and 23 columns raw, 28,344 rows after cleaning.

## Project files

| File | Purpose |
|---|---|
| `Spotify_Music_Analysis.ipynb` | Full notebook: cleaning, EDA, and machine learning with PySpark |
| `app.py` | Streamlit dashboard |
| `spotify_clean.csv` | Cleaned dataset produced by the notebook |
| `predictions.csv` | Model predictions on the test set |
| `model_metrics.csv` | Model comparison (RMSE, MAE, R2) |
| `feature_importance.csv` | Random Forest feature importance |
| `requirements.txt` | Dashboard dependencies |

## How to run

### 1. Notebook (Google Colab)

1. Open `Spotify_Music_Analysis.ipynb` in Google Colab.
2. Download the raw dataset from the Kaggle link above and upload `spotify_songs.csv` to `/content`.
3. Run all cells in order. The notebook installs PySpark, cleans the data, runs the analysis, trains the models, and writes the CSV files listed above.

### 2. Dashboard (local)

```
pip install -r requirements.txt
streamlit run app.py
```

Keep the four CSV files in the same folder as `app.py`.

## Method summary

- **Cleaning (PySpark):** fixed 12 corrupted rows, removed 4,476 duplicate tracks, validated value ranges, and extracted the release year.
- **Exploration (PySpark and Plotly):** genre, year, artist, and correlation analysis, including a Spark SQL query for top artists.
- **Modeling (Spark MLlib):** Linear Regression, Random Forest, and Gradient Boosted Trees compared against a mean-prediction baseline. Tracks with popularity 0 were excluded from modeling.
- **Dashboard (Streamlit):** KPIs, genre and year filters, audio feature charts, top artists, and model results.

## Key findings

- Pop is the most popular genre (average 45.9) and EDM the least (30.7).
- Every audio feature correlates weakly with popularity (absolute value below 0.15).
- The best model, Gradient Boosted Trees, reaches RMSE 19.61 and R2 0.126 against a baseline RMSE of 20.98, so it explains about 13% of the variance.

## Limitations

- Each track keeps only one playlist genre after removing duplicates.
- A single train/test split and no hyperparameter tuning.
- Popularity is a snapshot from one point in time.
