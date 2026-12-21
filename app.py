"""Streamlit interface. Run with: streamlit run app.py"""
import streamlit as st

from recommendation import build_model, recommend

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬")


# Cached: data is loaded and similarity calculated only once
@st.cache_resource(show_spinner="Preparing movie data...")
def load_model():
    return build_model()


st.title("Movie Recommendation System")
st.write("Choose a movie you like to find movies with similar content, "
         "using the TMDB 5000 dataset.")

try:
    movies, similarity = load_model()
except Exception as error:
    st.error(f"Could not load the movie data. {error}")
    st.stop()

selected_movie = st.selectbox(
    "Movie", sorted(movies["title"]), index=None,
    placeholder="Type or choose a movie title")

if st.button("Recommend Movies", type="primary"):
    if selected_movie is None:
        st.warning("Please select a movie first.")
    else:
        try:
            results = recommend(selected_movie, movies, similarity)
            missing = movies.loc[movies["title"] == selected_movie,
                                 "missing"]
            if len(missing) > 0 and missing.iloc[0] != "":
                st.warning(f"This movie has no {missing.iloc[0]} data, so "
                           "results may be less accurate.")

            if results is None:
                st.error("The selected movie was not found.")
            elif len(results) == 0:
                st.info("No recommendations are available for this movie.")
            else:
                st.subheader(f"Movies similar to {selected_movie}")
                for number, title in enumerate(results, start=1):
                    st.write(f"{number}. {title}")
        except Exception as error:
            st.error(f"Could not create recommendations. {error}")
