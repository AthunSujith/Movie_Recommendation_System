# app.py

import pandas as pd
import streamlit as st
from surprise import Dataset, Reader, SVD

# Load data once and cache it
@st.cache_data
def load_data():
    ratings = pd.read_csv("ml-20m/ratings.csv")
    movies = pd.read_csv("ml-20m/movies.csv")
    tags_df = pd.read_csv("ml-20m/genome-tags.csv")
    scores_df = pd.read_csv("ml-20m/genome-scores.csv")
    return ratings, movies, tags_df, scores_df

# Train model (no caching as training can take time)
@st.cache_resource
def train_model(ratings):
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset = data.build_full_trainset()
    model = SVD()
    model.fit(trainset)
    return model

# Hybrid recommendation function
def hybrid_recommend(user_id, tag_query, top_n, alpha, tag_threshold,
                     ratings, movies, tags_df, scores_df, model):
    tag_query = tag_query.lower()
    if tag_query not in tags_df['tag'].str.lower().values:
        return pd.DataFrame()

    matching_tags = tags_df[tags_df['tag'].str.lower() == tag_query]
    tag_scores = pd.DataFrame()
    for _, row in matching_tags.iterrows():
        tag_id = row['tagId']
        relevant = scores_df[scores_df['tagId'] == tag_id]
        tag_scores = pd.concat([tag_scores, relevant])

    tag_scores = tag_scores.groupby('movieId')['relevance'].mean().reset_index()
    tag_scores = tag_scores[tag_scores['relevance'] >= tag_threshold]
    rated_movies = ratings[ratings['userId'] == user_id]['movieId'].tolist()
    candidate_movies = tag_scores[~tag_scores['movieId'].isin(rated_movies)]

    candidate_movies['collab_score'] = candidate_movies['movieId'].apply(
        lambda x: model.predict(user_id, x).est
    )

    candidate_movies['final_score'] = alpha * candidate_movies['collab_score'] + \
                                      (1 - alpha) * candidate_movies['relevance']

    top = candidate_movies.sort_values(by='final_score', ascending=False).head(top_n)
    top = pd.merge(top, movies[['movieId', 'title']], on='movieId')
    return top[['title', 'collab_score', 'relevance', 'final_score']]

# ========== Streamlit UI ==========
st.set_page_config(page_title="Hybrid Movie Recommender", layout="centered")
st.title("🎥 Hybrid Movie Recommendation System")
st.markdown("Combining collaborative filtering (SVD) + content-based tag filtering")

# Load data and model
ratings, movies, tags_df, scores_df = load_data()
model = train_model(ratings)

# Sidebar inputs
st.sidebar.header("🔧 Settings")
user_id = st.sidebar.number_input("User ID", min_value=1, max_value=ratings['userId'].max(), value=1, step=1)
tag_input = st.sidebar.text_input("Movie Tag (e.g., 'space', 'romance')", value="space")
top_n = st.sidebar.slider("Number of Recommendations", min_value=1, max_value=20, value=10)
alpha = st.sidebar.slider("Weight for Collaborative Filtering (α)", 0.0, 1.0, 0.7)
tag_thresh = st.sidebar.slider("Minimum Tag Relevance", 0.0, 1.0, 0.1)

# Run button
if st.sidebar.button("🎯 Get Recommendations"):
    with st.spinner("Generating hybrid recommendations..."):
        results = hybrid_recommend(user_id, tag_input, top_n, alpha, tag_thresh,
                                   ratings, movies, tags_df, scores_df, model)

        if results.empty:
            st.warning(f"No results found for tag '{tag_input}'")
        else:
            st.success("Top Recommendations:")
            st.dataframe(results.reset_index(drop=True), use_container_width=True)
