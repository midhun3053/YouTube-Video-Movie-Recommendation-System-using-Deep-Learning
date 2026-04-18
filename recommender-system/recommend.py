import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from utils.preprocessing import load_data, preprocess_data
import os

# Suppress TensorFlow logs for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

# Load model
model = load_model("recommender_model.h5")

# Load data
ratings, movies = load_data()
ratings, num_users, num_movies, user_enc, movie_enc = preprocess_data(ratings)

def recommend_movies(user_id, top_n=5):
    user_encoded = user_enc.transform([user_id])[0]

    movie_ids = ratings['movie'].unique()
    user_array = np.full(len(movie_ids), user_encoded)

    # Predict ratings for all movies for the user
    predictions = model.predict([user_array, movie_ids], verbose=0)

    # Get top N indices
    top_indices = predictions.flatten().argsort()[-top_n:][::-1]

    # Get recommended movie IDs
    recommended_movie_ids = movie_ids[top_indices]
    original_movie_ids = movie_enc.inverse_transform(recommended_movie_ids)

    # Filter movies by their IDs and get only the titles
    recommended_movies = movies[movies['movieId'].isin(original_movie_ids)]
    
    return recommended_movies['title'].tolist()

# Example
print("Top Recommendations:")
recommendations = recommend_movies(user_id=1)
for i, title in enumerate(recommendations, 1):
    print(f"{i}. {title}")
