# Movie Recommendation System

Pick a movie and get up to 10 movies with similar content.

> My project is a Movie Recommendation System developed to recommend movies based on user interests. I used a content-based filtering approach. The system analyzes movie features such as genres, keywords, overview, cast, and director. I converted these features into numerical vectors using CountVectorizer and calculated similarity using Cosine Similarity. Based on the similarity scores, the system recommends movies similar to the movie selected by the user.

Here, "user interests" means the one movie the user selects. No user history is stored.

**Technologies:** Python, Pandas, NumPy, Scikit-learn (CountVectorizer, cosine similarity), Streamlit, VS Code.

## Features

- Dropdown of all 4,803 movie titles
- Up to 10 similar movies, never including the selected one
- Messages for no selection, unknown movie, missing information and dataset errors

## 1. Dataset

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata), both files included in `dataset/`:

| File | Columns used |
|---|---|
| `tmdb_5000_movies.csv` | id, title, genres, keywords, overview, release_date |
| `tmdb_5000_credits.csv` | movie_id, title, cast, crew |

`id` matches `movie_id`, and both titles are compared to check the match. The title identifies the movie; the release year only separates movies sharing a title. Neither is part of `tags`.

## Folder structure

```
Movie-Recommendation-System/
  dataset/  (the two CSV files)
  app.py
  recommendation.py
  requirements.txt
  README.md
```

## 2. Setup in VS Code on Windows

1. Install Python 3.11 or newer (tick "Add Python to PATH") and VS Code with the Python extension.
2. Extract the ZIP. In VS Code choose **File > Open Folder** and open the folder that contains `app.py`.
3. Open **Terminal > New Terminal** and run:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. Press Ctrl+C to stop.

**Example:** choose "Avatar", click **Recommend Movies**, and read the numbered list.

## 3. Architecture and workflow

```
Two CSVs -> merge on movie ID -> clean and extract features
          -> tags column -> CountVectorizer -> cosine similarity
          -> recommend() -> Streamlit page (app.py)
```

`recommendation.py` holds the data and recommendation logic. `app.py` holds the interface.

1. **Load and merge:** read both CSVs, remove repeated IDs, merge `id` with `movie_id`, and check titles agree.
2. **Clean:** fill missing overviews, lowercase them and remove punctuation.
3. **Extract:** genres, keywords, top three actors and director from JSON text. Spaces are removed inside each name, and all features are joined into `tags`.
4. **Vectorize:** count the 5,000 most frequent words, excluding English stop words.
5. **Compare:** build the similarity matrix once and cache it.
6. **Recommend:** sort one movie's scores, skip itself, return the top 10.

## 4. Interview questions

**What is a recommendation system?** Software that suggests items a person may like.

**What is content-based filtering?** It recommends items whose features resemble an item the user chose. It needs no ratings from other users.

**Why CountVectorizer?** Similarity needs numbers. CountVectorizer turns text into word counts and is easy to explain.

**Why cosine similarity?** It compares the angle between vectors, so a long description is not favoured just for having more words.

**How does the recommendation function work?** It finds the movie's row number, reads that row of the similarity matrix, sorts it with NumPy from highest to lowest, skips the movie itself and zero scores, and returns up to 10 titles.

**What is data preprocessing?** Preparing raw data: merging, filling missing values, removing duplicates, parsing JSON text and building `tags`.

**What challenges did I solve?** JSON stored as text, missing overviews, different movies sharing a title (the year is added), multi-word names, genres and keywords, matching two files, and avoiding repeated heavy calculation.

**How can I improve it?** TF-IDF, giving genres more weight, giving the director more weight, stemming, filtering by rating or language, posters, and later collaborative filtering.

**Why is it useful in the real world?** It helps people discover titles, and can suggest new items that have no ratings yet. The same idea applies to products, articles or courses.

**Limitations:** no personalisation; only word matches (not meaning); only three actors are considered; quality depends on the dataset details; suggestions can be narrow; the dataset is old; the full similarity matrix (about 185 MB here) would not scale to millions of movies. It does not use collaborative filtering, track users or connect to any platform.

## 5. Evaluation

This is not a classifier, so classification "accuracy" does not apply. **No evaluation metric is calculated by this project.** With human judgements of which movies are relevant, you could measure:

- **Precision@K:** relevant movies in the top K / K
- **Recall@K:** relevant movies in the top K / all relevant movies
- **F1@K:** 2 × precision × recall / (precision + recall)

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not recognized | Reinstall Python with "Add to PATH", or use `py -m venv venv` |
| Activation blocked in PowerShell | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again |
| `No module named ...` | Activate `venv`, then run the pip command again |
| `streamlit` not recognized | `python -m streamlit run app.py` |
| Dataset file not found | Check both file names and the `dataset` folder (watch for `.csv.csv`) |
| Port in use | `streamlit run app.py --server.port 8502` |
