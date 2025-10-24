import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import kagglehub

# Page Configuration
st.set_page_config(
    page_title="Netflix Recommender 🎬",
    page_icon="🎥",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom Styling
st.markdown(
    """
    <style>
    /* Netflix Red Theme */
    .main {
        background-color: #0e0e0e;
        color: white;
        font-family: 'Helvetica', sans-serif;
    }
    h1, h2, h3, h4 {
        color: #E50914;
        text-align: center;
    }
    .stTextInput > div > div > input {
        background-color: #1a1a1a;
        color: white;
        border: 1px solid #E50914;
        border-radius: 8px;
        padding: 10px;
    }
    .stButton>button {
        background-color: #E50914;
        color: white;
        border-radius: 8px;
        padding: 0.5em 1em;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #f6121d;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Header
st.image(
    "https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg",
    width=200
)
st.title("🎬 Netflix Movie Recommender")
st.markdown("#### Discover new movies and shows similar to your favorites.")
st.divider()

# Load Dataset
with st.spinner("Loading Netflix dataset..."):
    path = kagglehub.dataset_download("shivamb/netflix-shows")
    df = pd.read_csv(path + "/netflix_titles.csv")

# Prepare Data
netflix = df[['title', 'cast', 'listed_in', 'description']].fillna('')
netflix['combined'] = netflix['cast'] + ' ' + netflix['listed_in'] + ' ' + netflix['description']
netflix['title_lower'] = netflix['title'].str.lower()

# TF-IDF Model
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(netflix['combined'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
indices = pd.Series(netflix.index, index=netflix['title_lower']).drop_duplicates()

# Recommendation Function
def get_recommendations(title):
    title = title.lower().strip()
    if title not in indices:
        matches = [t for t in netflix['title'] if title in t.lower()]
        if matches:
            return [f"Did you mean: {matches[0]}?"]
        return ["Title not found."]
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]
    movie_indices = [i[0] for i in sim_scores]
    return netflix['title'].iloc[movie_indices]

# User Input
movie = st.text_input("Enter a movie or show title", placeholder="Try 'Breaking Bad'")

if movie:
    with st.spinner("Finding recommendations..."):
        recs = get_recommendations(movie)

    st.divider()
    st.subheader("🍿 Recommended Titles:")
    for r in recs:
        st.markdown(f"- **{r}**")
else:
    st.info("Enter a movie title above to get started!")

# Footer
st.divider()
st.caption("Built by Shane Kasmarogi 🎥")


