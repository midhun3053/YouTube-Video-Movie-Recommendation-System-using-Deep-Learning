import urllib.request
import zipfile
import os
import json
import shutil

# Download the MovieLens dataset
url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
zip_path = "ml-latest-small.zip"
data_dir = "data"

print("Downloading MovieLens 100K dataset...")
urllib.request.urlretrieve(url, zip_path)

print("Extracting files...")
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(".")

print("Moving files to 'data/' folder...")
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

# Overwrite dummy datasets with real ones
if os.path.exists(os.path.join("ml-latest-small", "movies.csv")):
    shutil.copy(os.path.join("ml-latest-small", "movies.csv"), os.path.join(data_dir, "movies.csv"))
if os.path.exists(os.path.join("ml-latest-small", "ratings.csv")):
    shutil.copy(os.path.join("ml-latest-small", "ratings.csv"), os.path.join(data_dir, "ratings.csv"))

# Build IPynb
print("Building recommendation_system.ipynb...")
notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Movie Recommendation System (Neural Collaborative Filtering)\n",
    "This notebook trains a deep learning model to recommend movies using the MovieLens 100K dataset."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import tensorflow as tf\n",
    "from tensorflow.keras.models import Model\n",
    "from tensorflow.keras.layers import Input, Embedding, Flatten, Dot, Dense\n",
    "from sklearn.preprocessing import LabelEncoder\n",
    "from sklearn.model_selection import train_test_split\n",
    "\n",
    "# Load data\n",
    "ratings = pd.read_csv('data/ratings.csv')\n",
    "movies = pd.read_csv('data/movies.csv')\n",
    "\n",
    "ratings.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Preprocessing\n",
    "user_encoder = LabelEncoder()\n",
    "movie_encoder = LabelEncoder()\n",
    "\n",
    "ratings['user'] = user_encoder.fit_transform(ratings['userId'])\n",
    "ratings['movie'] = movie_encoder.fit_transform(ratings['movieId'])\n",
    "\n",
    "num_users = ratings['user'].nunique()\n",
    "num_movies = ratings['movie'].nunique()\n",
    "print(f'Users: {num_users}, Movies: {num_movies}')\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Train-test split\n",
    "X = ratings[['user', 'movie']]\n",
    "y = ratings['rating']\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Build Model\n",
    "embedding_size = 50\n",
    "user_input = Input(shape=(1,))\n",
    "movie_input = Input(shape=(1,))\n",
    "\n",
    "user_embedding = Embedding(num_users, embedding_size)(user_input)\n",
    "movie_embedding = Embedding(num_movies, embedding_size)(movie_input)\n",
    "\n",
    "user_vec = Flatten()(user_embedding)\n",
    "movie_vec = Flatten()(movie_embedding)\n",
    "\n",
    "dot_product = Dot(axes=1)([user_vec, movie_vec])\n",
    "dense = Dense(128, activation='relu')(dot_product)\n",
    "output = Dense(1)(dense)\n",
    "\n",
    "model = Model(inputs=[user_input, movie_input], outputs=output)\n",
    "model.compile(optimizer='adam', loss='mse', metrics=['mae'])\n",
    "model.summary()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Train Model\n",
    "history = model.fit(\n",
    "    [X_train['user'], X_train['movie']], y_train,\n",
    "    epochs=5,\n",
    "    batch_size=64,\n",
    "    validation_data=([X_test['user'], X_test['movie']], y_test)\n",
    ")\n",
    "model.save('recommender_model.h5')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Recommendation Function\n",
    "def recommend_movies(user_id, top_n=5):\n",
    "    # Note: user_id must be in the training set or it will raise an error\n",
    "    user_encoded = user_encoder.transform([user_id])[0]\n",
    "    movie_ids = ratings['movie'].unique()\n",
    "    user_array = np.full(len(movie_ids), user_encoded)\n",
    "    \n",
    "    predictions = model.predict([user_array, movie_ids], verbose=0)\n",
    "    top_indices = predictions.flatten().argsort()[-top_n:][::-1]\n",
    "    \n",
    "    recommended_movie_ids = movie_ids[top_indices]\n",
    "    original_movie_ids = movie_encoder.inverse_transform(recommended_movie_ids)\n",
    "    \n",
    "    recommended_movies = movies[movies['movieId'].isin(original_movie_ids)]\n",
    "    return recommended_movies['title'].tolist()\n",
    "\n",
    "print('Recommendations for User 1:')\n",
    "for i, title in enumerate(recommend_movies(user_id=1, top_n=5), 1):\n",
    "    print(f'{i}. {title}')"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("recommendation_system.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print("Cleanup temporary zip extract...")
os.remove(zip_path)
shutil.rmtree("ml-latest-small")
print("✅ Real MovieLens 100K Dataset loaded to data/ and recommendation_system.ipynb created!")
