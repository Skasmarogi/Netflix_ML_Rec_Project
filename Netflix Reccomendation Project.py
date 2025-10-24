# Netflix Recommendation System
### Author: Shane Kasmarogi
### Date: 10/25/2025

# 1. Import Libraries
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import kagglehub

# 2. Download and Load Dataset
path = kagglehub.dataset_download("shivamb/netflix-shows")
df = pd.read_csv(path + "/netflix_titles.csv")

# 3. Prepare Data
netflix = df[['title', 'cast', 'listed_in', 'description']].fillna('')
netflix['combined'] = netflix['cast'] + ' ' + netflix['listed_in'] + ' ' + netflix['description']

# 4. TF-IDF and Cosine Similarity
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(netflix['combined'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# 5. Recommendation Function
indices = pd.Series(netflix.index, index=netflix['title']).drop_duplicates()

def get_recommendations(title, cosine_sim=cosine_sim):
    if title not in indices:
        return ["Title not found."]
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]
    movie_indices = [i[0] for i in sim_scores]
    return netflix['title'].iloc[movie_indices]

# 6. Test
print(get_recommendations('Breaking Bad'))
