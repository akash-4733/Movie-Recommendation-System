# Movie Recommendation System

## Project Overview
The Movie Recommendation System is a content-based filtering application developed using Python. It recommends the top 10 similar movies based on the movie selected by the user by analyzing movie features such as genres, keywords, overview, cast, and director.

The system uses text vectorization and similarity measurement techniques to identify movies with similar characteristics.

## Technologies Used
- **Python** – Core programming language.
- **Pandas** – Data loading, cleaning, preprocessing, and manipulation.
- **NumPy** – Numerical operations.
- **Scikit-learn** – Feature extraction and similarity calculation.
- **CountVectorizer** – Converts movie text features into numerical vectors.
- **Cosine Similarity** – Measures similarity between movies.

## Dataset
The project uses the TMDB 5000 Movie Dataset, consisting of two CSV files:

1. `tmdb_5000_movies.csv`
2. `tmdb_5000_credits.csv`

Both datasets are merged using the movie ID to combine movie information and credits.

The following features are used:
- Genres
- Keywords
- Overview
- Top 3 Actors
- Director

## How It Works

1. **Data Loading:** Load both CSV datasets using Pandas.
2. **Data Merging:** Merge the datasets using movie ID.
3. **Data Preprocessing:** Extract and clean genres, keywords, top 3 actors, and director information.
4. **Feature Combination:** Combine the selected movie features into a single `tags` column.
5. **Text Vectorization:** Apply CountVectorizer to convert text features into numerical vectors.
6. **Similarity Calculation:** Use Cosine Similarity to calculate similarity scores between movies.
7. **Recommendation Generation:** Identify and return the top 10 most similar movies, excluding the selected movie.

## Project Structure

```text
Movie-Recommendation-System/
│
├── dataset/
│   ├── tmdb_5000_movies.csv
│   └── tmdb_5000_credits.csv
│
├── app.py
├── recommendation.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Movie-Recommendation-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Movie-Recommendation-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

## Recommendation Algorithm

The project uses **Content-Based Filtering**, which recommends movies based on similarities in their content and features.

- CountVectorizer converts combined movie features into numerical vectors.
- Cosine Similarity calculates the similarity between movie vectors.
- Movies are ranked according to their similarity scores.
- The top 10 similar movies are recommended to the user.

## Future Improvements

- Implement hybrid recommendation techniques.
- Incorporate user ratings and preferences.
- Improve recommendation relevance using additional movie features.
- Develop personalized recommendations based on user interaction history.

## Author

**Akash Ghutukade**