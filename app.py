import streamlit as st
import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. DATA PREPROCESSING ---
@st.cache_data
def load_and_clean_data():
    # Load dataset (ensure the file is in your folder)
    df = pd.read_csv('tmdb_5000_movies.csv')
    
    # Helper to parse stringified JSON in TMDB dataset
    def convert_genres(obj):
        L = []
        for i in ast.literal_eval(obj):
            L.append(i['name'])
        return " ".join(L)

    # Clean missing values and extract genres
    df['overview'] = df['overview'].fillna('')
    df['genres'] = df['genres'].apply(convert_genres)
    
    # Combine Overview + Genres for better 'Tag' accuracy
    df['tags'] = df['overview'] + " " + df['genres']
    return df[['title', 'tags']]

# --- 2. RECOMMENDATION ENGINE ---
@st.cache_resource
def compute_similarity(df):
    # TF-IDF captures the importance of unique words (e.g., 'spaceship' > 'man')
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df['tags'])
    
    # Cosine Similarity measures the 'angle' between movie vectors
    similarity = cosine_similarity(tfidf_matrix)
    return similarity

# --- 3. STREAMLIT UI ---
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Pro Movie Recommender")
st.markdown("Recommending movies based on **Plot Summary** and **Genres** using a real TMDB dataset.")

try:
    movies_df = load_and_clean_data()
    similarity = compute_similarity(movies_df)

    selected_movie = st.selectbox(
        "Type or select a movie you like:",
        movies_df['title'].values
    )

    if st.button('Get Recommendations'):
        idx = movies_df[movies_df['title'] == selected_movie].index[0]
        distances = sorted(list(enumerate(similarity[idx])), reverse=True, key=lambda x: x[1])
        
        st.subheader(f"Because you liked '{selected_movie}':")
        # Display top 5 recommendations
        cols = st.columns(5)
        for i in range(1, 6):
            with cols[i-1]:
                st.info(movies_df.iloc[distances[i][0]].title)

except FileNotFoundError:
    st.error("Error: 'tmdb_5000_movies.csv' not found! Please place it in the project folder.")