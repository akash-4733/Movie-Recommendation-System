"""Content-based movie recommendation using the TMDB 5000 dataset."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET_FOLDER = Path(__file__).parent / "dataset"
MOVIES_FILE = DATASET_FOLDER / "tmdb_5000_movies.csv"
CREDITS_FILE = DATASET_FOLDER / "tmdb_5000_credits.csv"


def check_columns(data, required_columns, file_name):
    """Stop with a clear message if a column is missing."""
    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Column '{column}' is missing in {file_name}")


def load_data():
    """Load both CSV files and merge them on the movie ID."""
    for file_path in [MOVIES_FILE, CREDITS_FILE]:
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

    movies = pd.read_csv(MOVIES_FILE)
    credits = pd.read_csv(CREDITS_FILE)
    check_columns(movies, ["id", "title", "overview", "genres", "keywords",
                           "release_date"], MOVIES_FILE.name)
    check_columns(credits, ["movie_id", "title", "cast", "crew"],
                  CREDITS_FILE.name)

    # Each movie ID should appear only once in each file
    movies = movies.drop_duplicates(subset="id")
    credits = credits.drop_duplicates(subset="movie_id")
    credits = credits.rename(columns={"title": "credits_title"})

    # movies.id and credits.movie_id are the same TMDB number.
    # "left" keeps every movie, even one without credits.
    merged = movies.merge(credits, how="left",
                          left_on="id", right_on="movie_id")

    # Check the match: the titles from both files should agree
    matched = merged.dropna(subset=["credits_title"])
    if (matched["title"] != matched["credits_title"]).any():
        raise ValueError("Merge problem: titles differ for the same movie ID")

    return merged


def read_json_list(text):
    """Turn a JSON string from the CSV into a Python list."""
    if not isinstance(text, str) or text == "":
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []


def clean_name(name):
    # "Science Fiction" -> "sciencefiction", so it counts as ONE feature.
    # The same applies to keywords made of several words.
    return name.replace(" ", "").lower()


def get_names(text):
    """Get all names (used for genres and keywords)."""
    names = []
    for item in read_json_list(text):
        names.append(clean_name(item["name"]))
    return names


def get_top_cast(text):
    """Get the first three actors. The dataset lists them in billing order."""
    names = []
    for person in read_json_list(text)[:3]:
        names.append(clean_name(person["name"]))
    return names


def get_director(text):
    """Find the crew members whose job is Director."""
    names = []
    for person in read_json_list(text):
        if person["job"] == "Director":
            names.append(clean_name(person["name"]))
    return names


def clean_overview(text):
    """Lowercase the overview and replace punctuation with spaces."""
    cleaned = ""
    for character in text.lower():
        if character.isalnum():
            cleaned = cleaned + character
        else:
            cleaned = cleaned + " "
    return cleaned.split()


def create_tags(movies):
    """Build the tags text and note which information each movie lacks."""
    all_tags = []
    all_missing = []
    for _, movie in movies.iterrows():
        features = {
            "genres": get_names(movie["genres"]),
            "keywords": get_names(movie["keywords"]),
            "overview": clean_overview(movie["overview"]),
            "cast": get_top_cast(movie["cast"]),
            "director": get_director(movie["crew"]),
        }
        words = []
        missing = []
        for feature_name, feature_words in features.items():
            if len(feature_words) == 0:
                missing.append(feature_name)
            words = words + feature_words
        all_tags.append(" ".join(words))
        all_missing.append(", ".join(missing))
    return all_tags, all_missing


def preprocess(movies):
    """Handle missing values and create the title and tags columns."""
    # A movie without a title cannot be selected, so remove it
    movies = movies.dropna(subset=["title"]).copy()
    movies["overview"] = movies["overview"].fillna("")

    # Some different movies share a title (for example "Batman").
    # Add the year to those, so the user can tell them apart.
    year = movies["release_date"].fillna("unknown year").str[:4]
    repeated = movies["title"].duplicated(keep=False)
    movies.loc[repeated, "title"] = movies["title"] + " (" + year + ")"

    movies["tags"], movies["missing"] = create_tags(movies)

    # Row numbers must match the rows of the similarity matrix
    return movies[["id", "title", "tags", "missing"]].reset_index(drop=True)


def build_similarity(movies):
    """Convert tags to numbers and compare every movie with every other."""
    # Computers cannot compare raw text mathematically, so we count words.
    # Each movie becomes a vector: one number for each vocabulary word,
    # saying how often that word appears in the movie's tags.
    # stop_words removes common words such as "the" and "and".
    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    vectors = vectorizer.fit_transform(movies["tags"])

    # Cosine similarity compares the direction of two vectors:
    # 0 = no shared words, 1 = same word proportions.
    return cosine_similarity(vectors)


def build_model():
    """Run the complete pipeline once."""
    movies = load_data()
    movies = preprocess(movies)
    similarity = build_similarity(movies)
    return movies, similarity


def recommend(movie_title, movies, similarity, count=10):
    """Return similar titles, or None if the movie is not found."""
    if not movie_title:
        return None

    # Find the movie, ignoring capital letters and extra spaces
    wanted = movie_title.strip().lower()
    matches = movies.index[movies["title"].str.lower() == wanted]
    if len(matches) == 0:
        return None
    movie_index = matches[0]

    scores = similarity[movie_index]
    # NumPy gives row numbers from highest score to lowest
    order = np.argsort(-scores, kind="stable")

    recommendations = []
    for index in order:
        # Skip the selected movie and movies with nothing in common
        if index == movie_index or scores[index] <= 0:
            continue
        recommendations.append(movies.loc[index, "title"])
        if len(recommendations) == count:
            break
    return recommendations
