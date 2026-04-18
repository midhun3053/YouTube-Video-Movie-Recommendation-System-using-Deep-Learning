from utils.preprocessing import load_data, preprocess_data
from model.model import build_model
from sklearn.model_selection import train_test_split
import numpy as np

# Load data
ratings, movies = load_data()

# Preprocess
ratings, num_users, num_movies, user_enc, movie_enc = preprocess_data(ratings)

# Train-test split
X = ratings[['user', 'movie']]
y = ratings['rating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Build model
model = build_model(num_users, num_movies)

# Train
model.fit(
    [X_train['user'], X_train['movie']],
    y_train,
    epochs=5,
    batch_size=64,
    validation_data=([X_test['user'], X_test['movie']], y_test)
)

# Save model
model.save("recommender_model.h5")

print("✅ Model Trained and Saved!")
