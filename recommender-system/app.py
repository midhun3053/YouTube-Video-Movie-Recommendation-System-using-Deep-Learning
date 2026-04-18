import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from utils.preprocessing import load_data, preprocess_data
import os
import requests
from bs4 import BeautifulSoup

# Ensure clean layout
st.set_page_config(page_title="Cinematch", layout="wide", initial_sidebar_state="collapsed")

import urllib.parse

@st.cache_data(show_spinner=False)
def fetch_poster(tmdb_id):
    try:
        if pd.isna(tmdb_id):
            return ""
        tmdb_url = f"https://www.themoviedb.org/movie/{int(tmdb_id)}"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept-Language': 'en-US,en;q=0.9'
        }
        req = requests.get(tmdb_url, headers=headers, timeout=5)
        if req.status_code == 200:
            soup = BeautifulSoup(req.text, 'html.parser')
            # Extract poster from OpenGraph metadata
            meta_tag = soup.find('meta', property='og:image')
            if meta_tag and 'content' in meta_tag.attrs:
                return meta_tag['content']
            # Fallback: find standard poster image class
            img_tag = soup.find('img', class_='poster')
            if img_tag and 'src' in img_tag.attrs:
                return "https://media.themoviedb.org/t/p/w500" + img_tag['src']
    except Exception as e:
        pass
    return ""

# Custom CSS for Netflix-like UI
st.markdown("""
<style>
    /* Dark Theme Background */
    .stApp {
        background-color: #141414;
        color: white;
    }
    
    /* Netflix Red Header */
    h1 {
        color: #E50914 !important;
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-weight: bold;
        text-align: center;
        margin-bottom: 30px;
    }

    /* Movie Card Styling */
    .movie-card {
        background-color: #181818;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        transition: transform 0.3s;
        box-shadow: 0 4px 8px rgba(0,0,0,0.5);
        margin-bottom: 20px;
    }
    
    .movie-card:hover {
        transform: scale(1.05);
        z-index: 10;
        cursor: pointer;
    }

    /* Poster Placeholder */
    .poster-img {
        border-radius: 4px;
        width: 100%;
        margin-bottom: 10px;
        height: 350px;
        object-fit: cover;
    }

    /* Title Styling */
    .movie-title {
        font-size: 16px;
        font-weight: 600;
        color: #ffffff;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    
    hr {
        border-top: 1px solid #333;
    }
    
    /* Hide Streamlit specific elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("<h1>Cinematch</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:18px; color:#aaa; margin-bottom:40px;'>Top Picks for You. Based on Deep Learning.</p>", unsafe_allow_html=True)

# -----------------
# DATA LOADING
# -----------------
@st.cache_resource
def get_model_and_data():
    try:
        model = load_model("recommender_model.h5", compile=False)
        ratings, movies = load_data()
        links = pd.read_csv('data/links.csv')
        ratings, num_users, num_movies, user_enc, movie_enc = preprocess_data(ratings)
        return model, ratings, movies, links, user_enc, movie_enc
    except Exception as e:
        st.error(f"Failed to load model or data: {e}")
        st.stop()

with st.spinner("Loading Recommendation Engine..."):
    model, ratings, movies, links, user_enc, movie_enc = get_model_and_data()

# -----------------
# UI INTERACTION
# -----------------
col1, col2, col3 = st.columns([1,2,1])

with col2:
    # Get available users
    # Notice: To avoid a massive dropdown of 100k users, we just sample the top ones
    available_users = sorted(ratings['userId'].unique())[:500] 
    
    user_id = st.selectbox(
        "Who is watching?",
        options=available_users,
        index=0
    )


# Recommendation Engine Call
def get_recommendations(target_user, top_n=6):
    user_encoded = user_enc.transform([target_user])[0]
    movie_ids = ratings['movie'].unique()
    
    user_array = np.full(len(movie_ids), user_encoded)
    
    predictions = model.predict([user_array, movie_ids], verbose=0)
    top_indices = predictions.flatten().argsort()[-top_n:][::-1]
    
    recommended_movie_ids = movie_ids[top_indices]
    original_movie_ids = movie_enc.inverse_transform(recommended_movie_ids)
    
    recs = []
    # Iterate in order of highest prediction confidence
    for m_id in original_movie_ids:
        title = movies[movies['movieId'] == m_id]['title'].values[0]
        # Get corresponding TMDB ID
        tmdb_id = links[links['movieId'] == m_id]['tmdbId'].values
        tmdb_id = tmdb_id[0] if len(tmdb_id) > 0 else None
        recs.append((title, tmdb_id))
        
    return recs

if st.button("Browse", use_container_width=True):
    st.markdown("---")
    st.markdown("<h3 style='color: white; margin-bottom: 20px;'>Recommended for You</h3>", unsafe_allow_html=True)
    
    with st.spinner("Generating personalized picks..."):
        recs = get_recommendations(user_id, top_n=6)
        
        # Display as a Grid (2 rows, 3 columns)
        cols = st.columns(3)
        for idx, (title, tmdb_id) in enumerate(recs):
            col_idx = idx % 3
            
            with cols[col_idx]:
                # Fetch actual poster from TMDB using our scraper
                img_url = fetch_poster(tmdb_id)
                if not img_url:
                    clean_title = urllib.parse.quote(title)
                    img_url = f"https://placehold.co/400x600/181818/E50914/png?text={clean_title}&font=Montserrat"
                
                st.markdown(f"""
                <div class='movie-card'>
                    <img src='{img_url}' class='poster-img' alt='Poster'>
                    <div class='movie-title'>{title}</div>
                </div>
                """, unsafe_allow_html=True)

