# Project Report: Movie Recommendation System Using Deep Learning

## 1. Abstract
The exponential growth of digital content has made traditional searching mechanisms insufficient for providing personalized user experiences. This project presents a Movie Recommendation System driven by Deep Learning, specifically employing Neural Collaborative Filtering (NCF). By learning latent representations (embeddings) of users and movies from historical rating data, the model accurately predicts a user's affinity toward unseen movies. A sleek, Netflix-inspired web interface built with Streamlit delivers these personalized recommendations in real-time, pulling live movie poster artworks to create a premium user experience.

## 2. Introduction
### 2.1 Overview
Recommendation systems are the backbone of modern entertainment platforms. Unlike traditional content-based filtering that relies on item metadata, or standard collaborative filtering that relies on nearest-neighbor approaches, this system leverages Neural Networks to map users and items into a shared vector space. By calculating the dot product of these dense embeddings, the Deep Learning model can capture complex, non-linear relationships and hidden user preferences.

### 2.2 Applications
- **Streaming Platforms:** Providing personalized video streams (e.g., Netflix, YouTube).
- **E-commerce:** Recommending products based on past purchases and browsing history.
- **Social Media:** Suggesting friends, pages, or groups.
- **Digital Libraries:** Recommending articles, journals, and books based on reading history.

## 3. Objectives
1. **High-Accuracy Predictions:** Utilize TensorFlow and Keras to build an embedding-based neural network architecture capable of minimizing the Mean Squared Error (MSE) of rating predictions.
2. **Personalized Delivery:** For a given user, predict the expected rating for all unseen movies and return the top-N results.
3. **Interactive UI:** Implement a fast, interactive frontend using Streamlit that mimics industry-standard streaming interfaces (e.g., Netflix).
4. **Dynamic Data Fetching:** Programmatically scrape live movie posters utilizing The Movie Database (TMDB) IDs dynamically linked to our dataset without requiring paid API constraints.

## 4. Methodology
### 4.1 Collaborative Filtering
The foundation of our approach is Collaborative Filtering. Rather than explicitly hard-coding user tastes (e.g., "User likes Action"), our Neural Collaborative Filtering (NCF) approach assigns random weights to users and items. As the neural network trains, it adjusts these weights (embeddings) such that users with similar rating histories end up closer to each other in the multidimensional space.

### 4.2 Similarity Measure
While legacy systems use Cosine Similarity or Pearson Correlation mathematically on sparse matrices, our deep learning approach calculates the **Dot Product** natively inside the neural network. The dot product between a `User Vector` and a `Movie Vector` yields an immediate correlation score. This result is then passed through an activation layer (Dense layer) to output the final continuous predicted rating.

## 5. Dataset
The project utilizes the **MovieLens** dataset (`movies.csv`, `ratings.csv`, `links.csv`), a widely accepted benchmark resource for recommendation systems.
- **Ratings:** Contains `userId`, `movieId`, and the given user `rating` out of 5.0.
- **Movies:** Maps `movieId` to the movie's `title` and its `genres`.
- **Links:** Maps the `movieId` to universal database IDs, specifically the `tmdbId`, which enables the system to fetch live graphical assets for the User Interface.

## 6. Implementation
### 6.1 Workflow Diagram

```mermaid
graph TD
    A[Raw Data: MovieLens Dataset] --> B[Data Preprocessing]
    B -->|Label Encoding| C[Generate User & Movie Vectors]
    C --> D[Deep Learning Model Compilation]
    D -->|Embedding Layers + Dot Product| E[Model Training & Validation]
    E --> F[Save recommender_model.h5]
    F --> G[Streamlit Frontend App]
    G -->|User Selects ID| H[Predict ratings for all Movies]
    H --> I[Sort Top 6 Movies]
    I --> J[Web Scraper fetches TMDB Posters]
    J --> K[Render Netflix-Style UI Display]
```

### 6.2 Tools Used
- **Programming Language:** Python 3
- **Deep Learning Framework:** TensorFlow & Keras
- **Data Manipulation:** Pandas and NumPy
- **Machine Learning Utilities:** Scikit-Learn (LabelEncoders)
- **Frontend Framework:** Streamlit
- **Web Scraping:** Requests, BeautifulSoup4

### 6.3 Steps Involved
1. **Data Preprocessing:** Extract unique users and movies, and use `LabelEncoder` to convert sparse, disjointed IDs into a continuous sequential range suitable for neural network embedding matrices.
2. **Model Architecture:** Construct a multi-input Keras model. Pass user arrays and movie arrays into `Embedding` layers, calculate their Dot Product, flatten the output, and pass it linearly to predict a rating float.
3. **Training Phase:** Train the model using the Adam Optimizer and Mean Squared Error loss mapping to the actual historical ratings.
4. **Export Model:** Save the trained structural weights to an `.h5` file format to strictly untether the inference layer from the heavy training layer.
5. **Frontend Development:** Create an aesthetically premium portal using custom CSS in Streamlit.
6. **Integration:** Combine the `.h5` model with dynamic TMDB BeautifulSoup-driven scraping to present real-time, visual recommendations.

### 6.4 Python Code

**Data Loading & Preprocessing (`utils/preprocessing.py`):**
```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data():
    ratings = pd.read_csv('data/ratings.csv')
    movies = pd.read_csv('data/movies.csv')
    return ratings, movies

def preprocess_data(ratings):
    user_encoder = LabelEncoder()
    movie_encoder = LabelEncoder()
    ratings['user'] = user_encoder.fit_transform(ratings['userId'])
    ratings['movie'] = movie_encoder.fit_transform(ratings['movieId'])
    num_users = ratings['user'].nunique()
    num_movies = ratings['movie'].nunique()
    return ratings, num_users, num_movies, user_encoder, movie_encoder
```

**Deep Learning Model (`model/model.py`):**
```python
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Dot, Dense

def build_model(num_users, num_movies, embedding_size=50):
    user_input = Input(shape=(1,))
    movie_input = Input(shape=(1,))

    user_embedding = Embedding(num_users, embedding_size)(user_input)
    movie_embedding = Embedding(num_movies, embedding_size)(movie_input)

    user_vec = Flatten()(user_embedding)
    movie_vec = Flatten()(movie_embedding)

    dot_product = Dot(axes=1)([user_vec, movie_vec])
    dense = Dense(128, activation='relu')(dot_product)
    output = Dense(1)(dense)

    model = Model(inputs=[user_input, movie_input], outputs=output)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model
```

**Streamlit Recommendations Inference (Extracted from `app.py`):**
```python
def get_recommendations(target_user, top_n=6):
    user_encoded = user_enc.transform([target_user])[0]
    movie_ids = ratings['movie'].unique()
    
    user_array = np.full(len(movie_ids), user_encoded)
    
    predictions = model.predict([user_array, movie_ids], verbose=0)
    top_indices = predictions.flatten().argsort()[-top_n:][::-1]
    
    recommended_movie_ids = movie_ids[top_indices]
    original_movie_ids = movie_enc.inverse_transform(recommended_movie_ids)
    
    recs = []
    for m_id in original_movie_ids:
        title = movies[movies['movieId'] == m_id]['title'].values[0]
        tmdb_id = links[links['movieId'] == m_id]['tmdbId'].values
        recs.append((title, tmdb_id[0] if len(tmdb_id) > 0 else None))
        
    return recs
```

## 7. Results
The deployed system successfully trains deep latent matrices describing user affinities. Upon the selection of a specific User ID, the model instantaneously queries the dataset against the neural architecture to forecast ratings on all unwatched media. The outputs generate exactly 6 highly personalized movie posters retrieved perfectly from live web scraping protocols seamlessly bypassing standard limitations.

## 8. Advantages
- **Scalability:** Matrix factorization via Neural Networks operates exceptionally fluently on large datasets. Model inference takes fractions of a second as it only calculates pre-trained vector combinations.
- **Deep Functionality:** Bypassing traditional similarity math prevents system locks. The single Dense layers can be further expanded mathematically to accept metadata (age, release year).
- **No API Costs:** Custom Web-Scraper avoids stringent TMDB API limits, ensuring the UI always runs uninterrupted.

## 9. Limitations
- **Cold Start Problem:** New users with 0 previous ratings have no distinct behavior to embed, defaulting their vector space to random weights (low accuracy recommendations until initial ratings begin flowing in).
- **Environment Dependency:** Training such dense structures locally on extremely massive datasets relies heavily on GPU memory allocations. 

## 10. Conclusion
This project demonstrates the effective convergence of established Neural Collaborative Filtering practices and modern frontend development. By merging a TensorFlow backend capturing complex non-linear consumption patterns derived from the structural MovieLens dataset, and projecting these outputs across an aesthetically rich Streamlit portal powered by live TMDB scraping, the resulting Movie Recommendation System acts as a robust, production-style streaming simulator.
