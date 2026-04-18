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

    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )

    return model
